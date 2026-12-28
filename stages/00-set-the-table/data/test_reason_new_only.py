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
    monkeypatch.setattr(E, "NO_REASONING", {})                                # DROID as before 27 December, for a source that takes new requests alone
    monkeypatch.setitem(E.ASKS, "droid", ("sensors-16", "sensors-15", "sensors-10", "sensors-6"))
    monkeypatch.setitem(M.TARGET_ROWS, "droid", dict(rows=600_000, min_s=4.0, max_s=40.0, by="random"))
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
    with pytest.raises(SystemExit, match="nothing published: no labels that count yet for droid .it takes sensors16 or"):
        publish(root)
    assert now.read_bytes() == was
    assert E.old_request("droid", now) and E.old_request("fractal", now) and E.old_request("so100_v1", now) and E.old_request("so100_v2", now) and E.old_request("hydra", now) is None
    with pytest.raises(SystemExit, match="nothing exported: droid: labels of an older request"):
        M.cmd_export(SimpleNamespace(root=root))


def test_export_goes_on_without_a_source_that_waits(droid, capsys, monkeypatch):
    """Fractal's new labels can go out while so100_v1's are still being made: that source is named, and not in the copy."""
    root, _, now, *_ = droid
    other = root / "derived/reason-v2/hydra/label-off/reasoning.parquet"
    other.parent.mkdir(parents=True)
    other.write_bytes(now.read_bytes())
    M.cmd_export(SimpleNamespace(root=root))
    clean = root / "derived/reason-v2-clean"
    assert "droid: WARNING not in this copy: labels of an older request" in capsys.readouterr().out
    for named in ("droid", "hydra,droid", "hydra,nothing"):                  # one that was asked for by name is no warning
        with pytest.raises(SystemExit, match=f"nothing exported: {named.split(',')[-1]}: "):
            M.cmd_export(SimpleNamespace(root=root, sources=named))
    M.cmd_export(SimpleNamespace(root=root, sources="hydra"))
    assert [p.name for p in (clean / "derived/reason-v2").iterdir()] == ["hydra"] and json.loads(clean.with_name(M.SKIPPED).read_text()) == ["droid"]
    assert not list(clean.rglob("*skipped*"))
    monkeypatch.setattr(E, "NEW_ONLY", ())
    M.cmd_export(SimpleNamespace(root=root))
    assert json.loads(clean.with_name(M.SKIPPED).read_text()) == []


def test_only_new_labels(droid, monkeypatch, capsys):
    """Two new runs: an episode goes by the newer, none by label-off or by the first table, and the first table's bad instruction still counts."""
    monkeypatch.setattr("reason_look.FOUND", {})
    root, more, now, (a, b, c), reply, bad, _ = droid
    with old_code(monkeypatch):
        label(more, monkeypatch, "droid", "sensors6", [reply(x, "six") for x in V.SourceRun(more, "droid", "y", None, {a, b}).chains], f"{a},{b}")
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(x, "nine") for x in V.SourceRun(more, "droid", "z", None, {b, c}).chains], f"{b},{c}")
    publish(root)
    t = pq.read_table(now)
    said = {(r["chain_id"], r["think"].split()[3]) for r in t.to_pylist() if r["is_task"]}
    assert said == {(a, "six"), (b, "nine")}
    assert E.old_request("droid", now) is None and t.schema.metadata[E.ASKED] == b"sensors-16,sensors-6" and t.schema.metadata[M.KEY] == M.JOINED
    first = now.with_name("reasoning-first.parquet")
    assert c.endswith(f"-{bad}") and E.mismatched(now) == {bad: E.mismatched(first)[bad]}                  # a later reply that says "fits" does not bring it back
    again = now.read_bytes()
    publish(root)
    assert now.read_bytes() == again
    now.with_name(E.MISMATCHED).unlink()                                     # the first round's table names it too
    publish(root)
    assert now.read_bytes() == again and list(E.mismatched(now)) == [bad]
    M.cmd_export(SimpleNamespace(root=root))
    out = root / "derived/reason-v2-clean/derived/reason-v2/droid/label-off/reasoning.parquet"
    listed = now.with_name(E.DROPPED)
    assert f"droid: WARNING no {E.DROPPED}" in capsys.readouterr().out and not out.with_name(E.DROPPED).exists()
    listed.write_text(json.dumps(dict(rules=E.DROP_RULES, labels=E.file_hash(now))))                       # nothing in it: said, and handed on for the copy's own table
    M.cmd_export(SimpleNamespace(root=root))
    assert f"droid: WARNING an empty {E.DROPPED}" in capsys.readouterr().out and E.dropped(out) == {} and out.with_name(E.DROPPED).exists()
    listed.write_text("{}")                                                                                 # Fractal's of 26 December
    with pytest.raises(ValueError, match="older code"):
        M.cmd_export(SimpleNamespace(root=root))
    listed.unlink()
    M.cmd_export(SimpleNamespace(root=root))
    assert E.old_request("droid", out) is None and set(pq.read_schema(out).metadata or {}) - {b"ARROW:schema"} == {E.ASKED}


def test_only_a_label_that_stays_out(droid, monkeypatch):
    """Every new label is of an episode that the first round flagged: an empty table, and the episode still listed."""
    monkeypatch.setattr("reason_look.FOUND", {})
    root, more, now, (a, b, c), reply, bad, _ = droid
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(c, "nine")], c)
    publish(root)
    assert len(pq.read_table(now)) == 0 and list(E.mismatched(now)) == [bad] and E.old_request("droid", now) is None


def test_flag_of_a_new_reply_stays(droid, monkeypatch):
    """The same goes for one that a new reply flags, also after a newer run says otherwise."""
    monkeypatch.setattr("reason_look.FOUND", {})
    root, more, now, (a, b, c), reply, bad, _ = droid
    y = reply(a, "six")
    y["episodes"][0]["instruction_matches_video"] = False
    with old_code(monkeypatch):
        label(more, monkeypatch, "droid", "sensors6", [y if x == a else reply(x, "six") for x in V.SourceRun(more, "droid", "y", None, {a, b}).chains], f"{a},{b}")
    publish(root)
    both = {bad, int(a.rsplit("-", 1)[1])}
    assert set(E.mismatched(now)) == both and set(pq.read_table(now)["chain_id"].to_pylist()) == {b}
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(a, "nine")], a)
    publish(root)
    assert set(E.mismatched(now)) == both and set(pq.read_table(now)["chain_id"].to_pylist()) == {b}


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


def test_restore_after_a_stop():
    """A chain that a stop cut off starts anew with the next number: its first request is no longer than the one before."""
    y = lambda sub, raw, tr, size: dict(type="reply", raw=raw, usage=dict(prompt_tokens=size), reply=dict(plan=["grasp the cube"], task_steps=[dict(id="e1f80", subtask=sub, memory=dict(done=[False]))]), **{"try": tr})
    put = lambda *tried: len(rr.restore(dict(raw=tried[-1]["raw"], reply=copy.deepcopy(tried[-1]["reply"])), list(tried), ["e1f80"], lambda y: []))
    a, plan = y("wait", "r0", 0, 900), "grasp the cube"
    assert put(a, y(plan, "r1", 1, 1500)) == 1 and put(a, y(plan, "r1", 1, 900)) == 0
    assert put(a, y(plan, "r1", 1, 900), y(plan, "r2", 2, 1500)) == 0 and put(a, y("wait", "r1", 1, 900), y(plan, "r2", 2, 1500)) == 1


def test_restored_in_part_is_left_out():
    """The step had a fault that the run had moved to `fixes`: its think stays the repair's, so the step goes to the drop list."""
    y = lambda sub, raw, tr, **k: dict(type="reply", raw=raw, reply=dict(plan=["grasp the cube"], task_steps=[dict(id="e1f80", subtask=sub, think=raw, memory=dict(done=[False]))]), **{"try": tr}, **k)
    for faults, left in (({}, None), (dict(fixes=["e1f80 think: 'x': the jaws are open"]), ["e1f80"]), (dict(errors=["e1f80 think: 'x': a digit"]), ["e1f80"])):
        tried = [y("wait", "r0", 0, **faults), y("grasp the cube", "r1", 1)]
        rep = dict(raw="r1", reply=copy.deepcopy(tried[1]["reply"]))
        assert len(rr.restore(rep, tried, ["e1f80"], lambda y: [])) == 1 and rep["left_out"] == (left or [])
        assert rep["reply"]["task_steps"][0]["think"] == ("r1" if left else "r0")


def test_which_runs_count_for_which_source(tmp_path, monkeypatch):
    """The same list for publish (by run) and for the loader and the export (by the table's mark)."""
    want = dict(fractal=(), so100_v1=("sensors15",), so100_v2=(), so100_x=("sensors16",), droid=(), so100_v3=(), yam_abc=(), yam_molmoact=())
    monkeypatch.setattr(E, "NO_REASONING", {})
    assert set(E.ASKS) == set(E.NEW_ONLY) and {s: M.runs_of(s) for s in want} == want
    p = tmp_path / "reasoning.parquet"
    for s in ("fractal", "so100_v1", "so100_v2", "droid", "so100_v3", "yam_abc", "yam_molmoact"):
        for asked in ("sensors-16", "sensors-15", "sensors-10", "sensors-6", "sensors-15,sensors-16", "sensors-16,sensors-6", "sensors-17", ""):
            pq.write_table(pa.table({"a": [1]}).replace_schema_metadata({E.ASKED: asked.encode()}), p)
            ok = bool(asked) and set(asked.split(",")) <= {Q.ASKED_BY.get(r, Q.RULE) for r in want[s]}
            assert (E.old_request(s, p) is None) == ok, (s, asked)
    assert "older request (sensors-16, sensors-6), and none count" in (pq.write_table(pa.table({"a": [1]}).replace_schema_metadata({E.ASKED: b"sensors-16,sensors-6"}), p), E.old_request("fractal", p))[1]


def test_a_refused_run_gives_no_label_but_its_finds(droid, monkeypatch, capsys):
    """Fractal's case: an episode that only the older run has gives nothing, and one whose instruction that run found to be another task's leaves the mix."""
    monkeypatch.setattr("reason_look.FOUND", {})
    monkeypatch.setitem(E.ASKS, "droid", ("sensors-16",))
    root, more, now, (a, b, c), reply, bad, _ = droid
    with old_code(monkeypatch):
        label(more, monkeypatch, "droid", "sensors6", [reply(x, "six") for x in V.SourceRun(more, "droid", "y", None, {a, b}).chains], f"{a},{b}")
    with pytest.raises(SystemExit, match="no labels that count yet for droid .it takes sensors16."):
        publish(root)
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(b, "nine")], b)
    old = more / "derived/reason-v2/droid/label-sensors6/attempts.jsonl"
    with old.open("a") as f:
        f.write(json.dumps(dict(chain_id=a, type="look", step="verdict", reply=dict(verdict="other"))) + "\n")
    publish(root)
    t = pq.read_table(now)
    assert set(t["chain_id"].to_pylist()) == {b} and t.schema.metadata[E.ASKED] == b"sensors-16" and E.old_request("droid", now) is None
    assert set(E.mismatched(now)) == {bad, int(a.rsplit("-", 1)[1])} and "droid: 1 episodes from the run sensors16" in capsys.readouterr().out


def test_a_failed_newer_reply(droid, monkeypatch):
    """The valid labels of the older run count, also in the replies that the numbers and the drop list go by."""
    root, more, now, (a, *_), reply, *_ = droid
    with old_code(monkeypatch):
        label(more, monkeypatch, "droid", "sensors6", [reply(a, "six")], a)
    monkeypatch.setattr(V, "tries_for", lambda *x: 1)
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], ["no"], a)
    rows, replies, _ = M.new_rows(more, "droid")
    assert {r["chain_id"] for r in rows} == {a} and not replies[a]["errors"] and replies[a]["ask"] == "sensors-6"


def test_a_name_with_another_rules_replies(droid, monkeypatch):
    """Replies by an older rule in the folder of the newest run (labelled before the rule went on, say): publish does not take them as its own."""
    root, more, now, (a, *_), reply, *_ = droid
    with monkeypatch.context() as p:
        p.setattr(Q, "RULE", "sensors-12")
        label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(a, "twelve")], a)
    with pytest.raises(SystemExit, match=f"1 replies of the run {M.NEW_RUNS[0]} are to requests by the rule sensors-12, not {Q.RULE}"):
        M.new_rows(more, "droid")


def test_a_run_of_an_older_rule(droid, monkeypatch):
    """It is built, never gone on with, also where no request was answered yet; one of sensors-9, whose repairs put back wrong steps, not even built."""
    root, more, now, (a, b, _), reply, *_ = droid
    with monkeypatch.context() as p:
        p.setattr(Q, "RULE", "sensors-9")
        label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(a, "nine")], a)
    with pytest.raises(SystemExit, match="new run name"):
        V.SourceRun(more, "droid", M.NEW_RUNS[0], None, {a})
    with pytest.raises(SystemExit, match="sensors-9"):
        publish(root)
    with old_code(monkeypatch):
        V.SourceRun(more, "droid", "early", None, {a})                       # the additions alone
    with pytest.raises(SystemExit, match="made by the rule sensors-6"):
        V.SourceRun(more, "droid", "early", None, {a})


def test_hints_of_an_old_rule_are_not_published(droid, monkeypatch):
    root, more, now, (a, *_), reply, *_ = droid
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(a, "nine")], a)
    at, was = more / "derived/reason-v2/droid/chains.json", now.read_bytes()
    at.write_text(json.dumps(dict(json.loads(at.read_text()), move_rule="old")))
    monkeypatch.setattr(M, "new_rows", lambda *x: pytest.fail("read before the check"))
    with pytest.raises(SystemExit, match="hints of an old rule"):
        publish(root)
    assert now.read_bytes() == was


def test_refused_before_anything_is_written(droid, monkeypatch):
    """The second source has old replies in a new folder: the first is not published either."""
    root, more, now, (a, *_), reply, *_ = droid
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(a, "nine")], a)
    real, was = M.new_rows, now.read_bytes()
    (more / "derived/reason-v2/fractal/label-sensors16").mkdir(parents=True)
    (more / "derived/reason-v2/fractal/label-sensors16/replies.jsonl").write_text("")
    monkeypatch.setattr(M.RM, "need_rule", lambda *x: None)
    monkeypatch.setitem(E.ASKS, "fractal", ("sensors-16",))

    def rows(base, s):
        if s == "fractal":
            raise SystemExit("fractal: old replies")
        return real(base, s)
    monkeypatch.setattr(M, "new_rows", rows)
    with pytest.raises(SystemExit, match="old replies"):
        M.cmd_publish(SimpleNamespace(root=root, sources="droid,fractal"))
    assert now.read_bytes() == was


def test_plan_takes_the_first_round_again(droid, monkeypatch, capsys):
    """Its episodes come after those of the plan that is there, whose chains, keyframes and labels stay; a second plan adds nothing."""
    root, more, now, (a, *_), reply, _, run = droid
    d, ep = more / "derived/reason-v2/droid", int(a.rsplit("-", 1)[1])
    texts = {r["episode_index"]: list(r["instructions"]) for r in pq.read_table(d / "keyframes.parquet").to_pylist()}
    serves = {"train": [e for e in sorted(texts)], "val": []}
    first = sorted(texts)[-2:]                                               # labelled in the first round alone
    t = pq.read_table(now)
    pq.write_table(t.filter(pa.array([e in first for e in t["episode_index"].to_pylist()])), now)
    monkeypatch.setattr(M, "loader_episodes", lambda s, split, r: ([dict(episode=e, rows=10, seconds=100.0 if e == long else 10.0, instructions=texts[e], group="g") for e in serves[split]], set()))
    long, plans = None, more / "plans/droid.json"
    plan = lambda: (M.cmd_plan(SimpleNamespace(root=root, sources="droid", seed=0)), V.cmd_chains(args(more, plan=str(plans))))
    go = lambda: [x["episode"] for x in json.loads(plans.read_text())["episodes"]]
    clean, was = now.read_bytes(), pq.read_table(now).to_pylist()
    flag = lambda e: pq.write_table(pa.Table.from_pylist([dict(r, instruction_matches_video=r["episode_index"] != e) for r in was]), now)
    flag(first[0])
    plan()
    assert sorted(go()) == sorted(set(texts) - {first[0]})                   # an instruction that did not fit: not asked about again
    now.write_bytes(clean)
    plan()
    assert sorted(go()) == sorted(texts)                                     # no plan yet: all of them, also those of the first round
    old = [e for e in go() if e not in first]
    old = [ep, *[e for e in old if e != ep]]
    plans.write_text(json.dumps(dict(source="droid", select=M.TARGET_ROWS["droid"], gripper_low_open=["x"], info={}, episodes=[dict(episode=e, instructions=texts[e]) for e in old])))
    V.cmd_chains(args(more, plan=str(plans)))
    with old_code(monkeypatch):
        label(more, monkeypatch, "droid", "sensors6", [reply(a, "six")], a)
    was = pq.read_table(d / "keyframes.parquet").to_pylist()
    flag(first[1])
    plan()
    assert go() == old
    now.write_bytes(clean)
    serves["train"], texts[99] = [*serves["train"], 99], ["x"]               # an episode without any label: the target was reached without it
    long = first[0]                                                          # too long now: not taken
    plan()
    assert go() == [*old, first[1]] and json.loads(plans.read_text())["gripper_low_open"] == ["x"]
    long = None
    plan()
    assert go() == [*old, first[1], first[0]]
    rows, info = pq.read_table(d / "keyframes.parquet").to_pylist(), json.loads((d / "chains.json").read_text())
    assert rows[:len(was)] == was and list(dict.fromkeys(r["episode_index"] for r in rows)) == go() and [r["order"] for r in rows] == sorted(r["order"] for r in rows)
    assert info["chains"] == len(go()) == len(pq.read_table(d / "chains.parquet")) and info["keyframes"] == len(rows) and len(info["grown_from"]) == 2
    assert {r["chain_id"] for r in M.new_rows(more, "droid")[0]} == {a}      # labels made before the chains were added
    now_ = (d / "keyframes.parquet").read_bytes()
    plan()
    assert (d / "keyframes.parquet").read_bytes() == now_ and "no chain to add" in capsys.readouterr().out
    x = json.loads(plans.read_text())
    plans.write_text(json.dumps(dict(x, episodes=x["episodes"][::-1])))
    with pytest.raises(SystemExit, match="does not begin with"):
        V.cmd_chains(args(more, plan=str(plans)))
    at = d / "chains.json"                                                   # new hints: these are not the keyframes that a run was asked with
    at.write_text(json.dumps(dict(info, move_rule="old")))
    M.RM.rehint(V, "droid", more)
    assert "grown_from" not in json.loads(at.read_text())
    with pytest.raises(SystemExit, match="other keyframes"):
        M.new_rows(more, "droid")


def test_plan_of_other_sources_leaves_labelled_ones_out(droid, monkeypatch):
    root, more, now, *_ = droid
    have = sorted(set(pq.read_table(now)["episode_index"].to_pylist()))
    monkeypatch.setattr(M, "loader_episodes", lambda s, split, r: ([dict(episode=e, rows=10, seconds=10.0, instructions=["x"], group="g") for e in (*have, 77)] if split == "train" else [], set()))
    monkeypatch.setattr(M, "first_labels", lambda s, r: now)
    monkeypatch.setattr(E, "NEW_ONLY", ("droid", "fractal"))
    monkeypatch.setitem(M.TARGET_ROWS, "so100_v2", dict(rows=170_000, min_s=3.0, max_s=60.0, by="set"))
    M.cmd_plan(SimpleNamespace(root=root, sources="so100_v2", seed=0))
    assert [x["episode"] for x in json.loads((more / "plans/so100_v2.json").read_text())["episodes"]] == [77]


def test_flag_of_a_new_chess_row(tmp_path, monkeypatch):
    """Only a plain request asks about chess. Its row leaves the table; what it says of the instruction does not."""
    from test_reason_look import so100
    so100(tmp_path)
    more = M.more_root(tmp_path)
    more.mkdir(parents=True)
    (more / "datasets").symlink_to(tmp_path / "datasets")
    V.cmd_chains(args(more, source="so100_x"))
    kf = V.out_root(more) / "so100_x/keyframes.parquet"
    pq.write_table(pa.Table.from_pylist([dict(r, instruction="move white pawn to d4") if r["episode_index"] == 0 else r for r in pq.read_table(kf).to_pylist()]), kf)
    run = V.SourceRun(more, "so100_x", "x", None, None, ask="plain")
    ids, off = sorted(run.chains)[:2], V.out_root(more) / "so100_x/label-off"
    off.mkdir()
    (off / "attempts.jsonl").write_text("")
    lines = [dict(chain_id=c, round=0, raw="{}", reply=plain_reply(run.expects[c]), errors=[], fixes=[], model="m", mode="off") for c in ids]
    lines[0]["reply"]["episodes"][0]["instruction_matches_video"] = False
    (off / "replies.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    M.cmd_publish(SimpleNamespace(root=tmp_path, sources="so100_x"))
    now = V.out_root(tmp_path) / "so100_x/label-off/reasoning.parquet"
    assert ids[0] == "so100_x-0" and set(pq.read_table(now)["chain_id"].to_pylist()) == {ids[1]} and E.mismatched(now) == {0: "move white pawn to d4"}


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
    pq.write_table(pa.Table.from_pylist([dict(r, episode_index=e, instruction=i, instruction_matches_video=e != 4) for e, i in ((1, "move white pawn to d4"), (4, "move black rook to a1"), (2, "put the block in the bowl"), (3, "put the block in the bowl")) for r in rows]), now)
    monkeypatch.setattr(V.lk, "FOUND", {"so100_x-2": "put the block 2 in the bowl", "so100_x-77": "wave"})
    M.cmd_publish(SimpleNamespace(root=tmp_path, sources="so100_x"))
    said = capsys.readouterr().out
    assert set(pq.read_table(now)["episode_index"].to_pylist()) == {0, 3} and "so100_x-77" in said and "so100_x-2 carries" not in said
    assert E.mismatched(now) == {2: "put the block 2 in the bowl", 4: "move black rook to a1", 77: "wave"}      # its rows are gone, and its actions and video stay out


def test_finds_of_runs_that_do_not_count(droid, monkeypatch, capsys):
    """Fractal gives no reasoning, and its runs have flags in their replies and no looks: what they found still leaves the mix, also where the table there has rows that say it fits."""
    monkeypatch.setattr("reason_look.FOUND", {})
    monkeypatch.setitem(E.ASKS, "droid", ())
    root, more, now, (a, b, c), reply, bad, _ = droid
    d = more / "derived/reason-v2/droid"
    e = lambda x: int(x.rsplit("-", 1)[1])
    line = lambda x, fits, errors=(): json.dumps(dict(chain_id=x, type="reply", errors=list(errors), reply=dict(episodes=[dict(episode=1, instruction_matches_video=fits, task_done_at_end=True)]))) + "\n"
    for run, text in (("sensors6", line(a, False) + line(b, False, ["a digit"])), ("d27-x", line(b, True)), ("sensors9", line(a, True))):
        (d / f"label-{run}").mkdir()
        (d / f"label-{run}" / "attempts.jsonl").write_text(text)
    assert M.finds(more, "droid") == {a} and M.finds(more, "droid", ("sensors6",)) == set()                    # a reply with errors says nothing; once found it stays
    pq.write_table(pa.concat_tables([pq.read_table(now), pq.read_table(now).slice(0, 1).set_column(pq.read_schema(now).get_field_index("episode_index"), "episode_index", pa.array([e(a)], pq.read_schema(now).field("episode_index").type)).set_column(
        pq.read_schema(now).get_field_index("instruction_matches_video"), "instruction_matches_video", pa.array([True]))]), now)
    was = E.mismatched(now)
    go = lambda **k: M.cmd_finds(SimpleNamespace(**{**dict(root=root, sources="droid", write=False), **k}))
    go()
    assert "droid: 1 episodes" in (said := capsys.readouterr().out) and "1 of them not left out yet (nothing written)" in said and E.mismatched(now) == was and e(a) not in was
    now.with_name(E.MISMATCHED).write_text(json.dumps({"77": "older"}))
    go(write=True)
    assert set(E.mismatched(now)) == {*was, 77, e(a)} and "77" in json.loads(now.with_name(E.MISMATCHED).read_text())
    go(write=True)
    assert "0 of them not left out yet" in capsys.readouterr().out
    monkeypatch.setattr(E, "NEW_ONLY", ())                                    # a table that counts goes by its own rows, as before
    assert e(a) not in E.mismatched(now)
    with pytest.raises(SystemExit, match="a table that gives reasoning"):
        go()
    with pytest.raises(SystemExit, match="no table"):
        go(sources="hydra")


def test_old_finds_do_not_ring_the_alarm(droid, monkeypatch):
    monkeypatch.setattr("reason_look.FOUND", {})
    root, more, now, (a, b, c), reply, bad, _ = droid
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(b, "nine")], b)
    old = more / "derived/reason-v2/droid/label-old"
    old.mkdir()
    look = lambda x, v: json.dumps(dict(chain_id=x, type="look", step="verdict", reply=dict(verdict=v))) + "\n"
    (old / "attempts.jsonl").write_text(look(a, "other") + "".join(look(f"droid-{9000 + i}", "other" if i < 9 else "same") for i in range(100)))
    publish(root)
    assert int(a.rsplit("-", 1)[1]) in E.mismatched(now)


def test_export_of_named_sources_alone(droid, monkeypatch, capsys):
    """so100_v1 goes out, and Fractal, which gives no reasoning, keeps its public table: it is not in the copy, and `retire` is told of it. Without a name it would be an empty table."""
    root, _, now, *_ = droid
    for s in ("hydra", "fractal", "fmb"):
        p = root / "derived/reason-v2" / s / "label-off/reasoning.parquet"
        p.parent.mkdir(parents=True)
        p.write_bytes(now.read_bytes())
    monkeypatch.setitem(E.NO_REASONING, "fractal", "left out")
    clean = root / "derived/reason-v2-clean"
    there = lambda: sorted(p.name for p in (clean / "derived/reason-v2").iterdir())
    M.cmd_export(SimpleNamespace(root=root, sources="hydra"))
    assert there() == ["hydra"] and json.loads(clean.with_name(M.SKIPPED).read_text()) == ["droid", "fmb", "fractal"]
    M.cmd_export(SimpleNamespace(root=root, sources=""))
    assert there() == ["fmb", "fractal", "hydra"] and not len(pq.read_table(clean / "derived/reason-v2/fractal/label-off/reasoning.parquet"))


def test_a_hub_publish_of_one_source_leaves_the_others(droid, monkeypatch):
    """The whole of reason_modal.publish_remote against a made-up hub: every file outside the named source's folder keeps its bytes, also of a source that gives no reasoning, of one with a refused
    drop list, and of one that is not on the volume at all."""
    import ast
    import os
    import sys
    from pathlib import Path

    import huggingface_hub

    import hf_backup as H
    monkeypatch.setattr("reason_look.FOUND", {})
    root, more, now, (a, b, c), reply, bad, _ = droid
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(b, "nine")], b)
    for s in ("fractal", "yam_abc", "hydra", "fmb"):
        p = root / "derived/reason-v2" / s / "label-off/reasoning.parquet"
        p.parent.mkdir(parents=True)
        p.write_bytes(now.read_bytes())
    monkeypatch.setitem(E.NO_REASONING, "fractal", "left out")
    (root / "derived/reason-v2/fmb/label-off" / E.DROPPED).write_text("{}")                                        # by older code: an export of all stops there
    S = {x.name: x for x in H.SETS}
    at = "derived/reason-v2/{}/label-off/reasoning.parquet"
    hub = {S["reasoning-v2"].repo: {**{at.format(s): f"old {s}".encode() for s in ("droid", "fractal", "yam_abc", "hydra", "fmb", "so100_v3", "gone")}, "derived/reason-v2/fractal/label-off/mismatched.json": b"{}",
                                    "derived/reason-v2/gone/raw.jsonl": b"x", "derived/reason-v2/droid/label-off/raw.jsonl": b"x", "README.md": b"card"},
           S["reasoning-public"].repo: {"data/0.parquet": b"bridge"}, S["reasoning-v2-runs"].repo: {}}
    hub[S["reasoning-v2-runs"].repo].update({"derived/reason-v2/gone/raw.jsonl": b"x", **{f: b"raw" for f in hub[S["reasoning-v2"].repo]}})
    was = {r: dict(f) for r, f in hub.items()}
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **k: SimpleNamespace(list_repo_files=lambda r, **k: list(hub[r]), delete_files=lambda r, old, **k: [hub[r].pop(f) for f in old]))
    monkeypatch.setattr(H, "token", lambda: None)
    sent = []

    def sync(cmd, env, **k):
        s = S[cmd[cmd.index("--sets") + 1]]
        files = H.local_files(s, Path(env["OPI_DATA"]))
        sent.append((s.name, "--rehash" in cmd, sorted(files)))
        hub[s.repo].update({f: (Path(env["OPI_DATA"]) / s.base / f).read_bytes() for f in files})
        return SimpleNamespace(stdout="in sync", stderr="", returncode=0)

    def run(script, command, *args):
        o = dict(zip(args[::2], args[1::2]))
        {"publish": M.cmd_publish, "export": M.cmd_export}[command](SimpleNamespace(root=root, sources=o["--sources"]))
    tree = ast.parse((Path(M.__file__).parent / "reason_modal.py").read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("publish_remote", "retire")]
    for n in body:
        n.decorator_list = []
    scope = dict(json=json, os=os, sys=sys, Path=Path, ROOT=str(root), REPO="/r", BRIDGE_RAW="", run=run, view=lambda: None, vol=SimpleNamespace(commit=lambda: None), subprocess=SimpleNamespace(run=sync))
    exec(ast.unparse(ast.Module(body, [])), scope)
    monkeypatch.setenv("OPI_PRIVATE_PATTERNS_TEXT", "x")
    scope["publish_remote"]("droid", True)
    public, before = hub[S["reasoning-v2"].repo], was[S["reasoning-v2"].repo]
    others = lambda files: {f: x for f, x in files.items() if "/droid/" not in f}
    assert others(public) == others(before) and len(others(before)) == 9 and hub[S["reasoning-public"].repo] == {"data/0.parquet": b"bridge"}
    assert public[at.format("droid")] != b"old droid" and "derived/reason-v2/droid/label-off/raw.jsonl" not in public                    # its own table is new, its own raw file gone
    assert [(n, h) for n, h, _ in sent] == [("reasoning-v2-runs", True), ("reasoning-v2", True)] and all("/droid/" in f for f in sent[1][2])


def test_publish_where_the_runs_have_no_stores_beside_them(droid, monkeypatch, tmp_path):
    """As on the volume: reason-v2-more holds the labels alone, and the run was asked in a root of links (so100_v1, 28 December: "made from other keyframes or another packing")."""
    monkeypatch.setattr("reason_look.FOUND", {})
    root, more, now, (a, b, c), reply, bad, _ = droid
    label(more, monkeypatch, "droid", M.NEW_RUNS[0], [reply(b, "nine")], b)
    (more / "datasets").unlink()
    with pytest.raises(SystemExit, match="made from other keyframes or another packing"):
        M.new_rows(more, "droid")
    publish(root)
    assert set(pq.read_table(now)["chain_id"].to_pylist()) == {b} and E.old_request("droid", now) is None and not (more / "datasets").exists()
    keys = more / "derived/reason-v2/droid/keyframes.parquet"
    pq.write_table(pq.read_table(keys).slice(0, 20), keys)                        # another set of keyframes is refused as before
    with pytest.raises(SystemExit, match="made from other keyframes or another packing"):
        publish(root)
