"""What reason_modal.py passes on and how often it goes over a run, without importing the app (it needs Modal and the labeller's key)."""
import ast
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import reason_ask as Q
import reason_ends as E
import reason_more as M


@pytest.fixture
def app(tmp_path):
    """Its functions without their decorators; the commands that they start are collected in `ran`, and `states` holds the status after each label pass."""
    names, ran, states = {"finished", "label_remote", "label", "publish_remote", "publish"}, [], []
    tree = ast.parse((Path(__file__).parent / "reason_modal.py").read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names or isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in ("LONG", "NEW_ONLY", "OLD_RUNS", "SWITCHES", "ON")]
    for n in body:
        if isinstance(n, ast.FunctionDef):
            n.decorator_list = []

    def run(script, *args, **env):
        ran.append([script, *args])
        if args[0] == "label":
            d = tmp_path / "derived/reason-v2"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"status-{args[args.index('--status-name') + 1]}.json").write_text(json.dumps(dict(dict(stopped=None, chains_left=0), **(states.pop(0) if states else {}))))
        if args[0] == "sheet":
            at = tmp_path / "derived/reason-v2" / args[args.index("--out") + 1]
            at.mkdir(exist_ok=True)
            (at / "contact_sheet.jpg").write_bytes(b"jpg")
    scope = dict(json=json, os=os, time=time, Path=Path, run=run, view=lambda: str(tmp_path), vol=SimpleNamespace(commit=lambda: None), SOURCES="droid,so100_v1", ROOT="/r")
    exec(ast.unparse(ast.Module(body, [])), scope)
    return scope, ran, states


def test_passes_over_a_run(app):
    scope, ran, states = app
    assert scope["LONG"] == ("off", M.NEW_RUNS[0])
    go = lambda name, **k: scope["label_remote"]("droid", name, 0, 8, 4, 0, name, **k)
    for name in scope["LONG"]:                                               # what had no reply goes again, and at the end the failed ones once
        ran.clear()
        states[:] = [dict(chains_left=500), dict(chains_left=3), {}]
        go(name)
        assert ["--retry-failed" in x for x in ran] == [False, False, True], name
    ran.clear()
    states[:] = [dict(chains_left=500)]
    go("d27-pilot")
    assert len(ran) == 1


def test_long_runs_are_detached(app):
    scope, *_ = app
    calls = []
    scope["NEW_ONLY"] = "so100_v2"                       # as if its labels of the newest run counted
    scope["label_remote"] = SimpleNamespace(spawn=lambda *a: calls.append("spawn") or SimpleNamespace(object_id="x"), remote=lambda *a: calls.append("remote") or ("{}", b""))
    for name in ("off", "sensors16", "d27-pilot"):
        scope["label"](run=name, sources="so100_v2")
    scope["label"](run="sensors16", sources="so100_v2", max_chains=5)
    assert calls == ["spawn", "spawn", "remote", "remote"]


def test_sources_of_the_new_run(app):
    """`publish` takes it for no source now (so100_v2 is out too), so nothing is labelled under its name; where it takes one, only that one; and no call goes to a source that was not named."""
    scope, *_ = app
    got = []
    scope["label_remote"] = SimpleNamespace(spawn=lambda *a: got.append(a[0]) or SimpleNamespace(object_id="x"), remote=lambda *a: got.append(a[0]) or ("{}", b""))
    assert [s for s in scope["NEW_ONLY"].split(",") if s] == [s for s in E.NEW_ONLY if s not in E.NO_REASONING and M.NEW_RUNS[0] in M.runs_of(s)] == []
    with pytest.raises(SystemExit, match="for no source alone, not for so100_v2"):
        scope["label"](run="sensors16", sources="so100_v2")
    scope["NEW_ONLY"] = "so100_v2"
    with pytest.raises(SystemExit, match="name the --sources"):
        scope["label"](run="sensors16")
    with pytest.raises(SystemExit, match="name the --sources"):
        scope["label"](run="off")
    calls = []
    scope["publish_remote"] = SimpleNamespace(remote=lambda *a: calls.append(a))
    for k in (dict(cleaner="x"), dict(hub=False), dict(hub=False, sets="bridge")):
        with pytest.raises(SystemExit, match="nothing published: name the --sources"):
            scope["publish"](**k)
    scope["publish"](sources="so100_v1", hub=False)
    assert calls == [("so100_v1", False, "v2", False)]
    for k in (dict(run="sensors16", sources="so100_v2"), dict(run="d27", sources="yam_abc")):
        scope["label"](**k)
    assert got == ["so100_v2", "yam_abc"]
    for k in ({}, dict(max_chains=3)):
        for other in ("hydra", "droid", "fractal", "so100_v1"):
            with pytest.raises(SystemExit, match=f"not for {other}"):
                scope["label"](run="sensors16", sources=f"so100_v2,{other}", **k)
    assert len(got) == 2


def test_old_runs_are_not_gone_on_with(app):
    scope, *_ = app
    scope["label_remote"] = None
    assert set(scope["OLD_RUNS"]) == set(Q.ASKED_BY) and set(M.NEW_RUNS) == {scope["LONG"][1], *Q.ASKED_BY}
    for run in scope["OLD_RUNS"]:
        for k in ({}, dict(sources="fractal"), dict(max_chains=3)):
            with pytest.raises(SystemExit, match="goes by an older rule"):
                scope["label"](run=run, **k)


def test_no_pictures_no_file(app, tmp_path, capsys):
    scope, *_ = app
    at, jpg = tmp_path / "p.jpg", b""
    at.write_bytes(b"old")
    scope["label_remote"] = SimpleNamespace(remote=lambda *a: ("{}", jpg))
    scope["label"](run="p", sources="so100_v2", sheet=str(at))
    assert at.read_bytes() == b"old" and "is left as it is" in capsys.readouterr().out
    jpg = b"new"
    scope["label"](run="p", sources="so100_v2", sheet=str(at))
    assert at.read_bytes() == b"new"


def test_allow_many_everywhere(app):
    scope, ran, states = app
    go = lambda **k: scope["label_remote"]("so100_v2", "p", 0, 8, 4, 3, "p", **k)
    go()
    assert [x[1] for x in ran] == ["label", "build", "sheet"] and not any("--allow-many" in x for x in ran)
    ran.clear()
    go(allow_many=True)
    assert [x[1] for x in ran if "--allow-many" in x] == ["label", "build"]
    ran.clear()
    states[:] = [dict(stopped="so100_v2: 9 of 100 episodes ...: look at their frames, then add --allow-many")]
    st, sheet = go()                                                        # no build, which would refuse, and so no fresh start of the whole call
    assert [x[1] for x in ran] == ["label"] and "allow-many" in json.loads(st)["stopped"] and sheet == b""
    ran.clear()
    scope["publish_remote"]("so100_v2", False)
    scope["publish_remote"]("so100_v2", False, allow_many=True)
    assert ["--allow-many" in x for x in ran] == [False, True]
    got = []
    scope["label_remote"] = SimpleNamespace(remote=lambda *a: got.append(a) or ("{}", b""))
    scope["label"](run="p", sources="so100_v2", no_cloth=True, allow_many=True)
    assert got[0][-3:] == ("sensors", True, True)


def test_a_skipped_source_keeps_its_public_files(tmp_path, monkeypatch):
    """The export leaves out a source whose new labels are not published yet; its cleaned table in the public set is not a raw one to delete."""
    import huggingface_hub
    import hf_backup as H
    src = ast.parse((Path(__file__).parent / "reason_modal.py").read_text())
    scope = dict(Path=Path)
    exec(ast.unparse(ast.Module([n for n in src.body if isinstance(n, ast.FunctionDef) and n.name == "retire"], [])), scope)
    files, gone = [f"derived/reason-v2/{s}/label-off/reasoning.parquet" for s in ("so100_v1", "hydra", "gone")], []
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **k: SimpleNamespace(list_repo_files=lambda *a, **k: files, delete_files=lambda repo, old, **k: gone.extend(old)))
    monkeypatch.setattr(H, "token", lambda: None)
    p = tmp_path / files[1]
    p.parent.mkdir(parents=True)
    p.write_bytes(b"")
    scope["retire"](str(tmp_path), "reasoning-v2", "reasoning-v2-runs", "derived/", only=("hydra", "gone"))
    assert gone == [files[2]]
    gone.clear()
    scope["retire"](str(tmp_path), "reasoning-v2", "reasoning-v2-runs", "derived/")
    assert gone == [files[0], files[2]]


def test_publish_names_what_it_skipped(app, tmp_path, monkeypatch):
    """The sources go on to the export, and those that it skipped to `retire`, which would delete their public tables, and into the last line."""
    scope, ran, _ = app
    got = []
    clean = tmp_path / "derived/reason-v2-clean"
    clean.parent.mkdir(parents=True)
    Path(f"{clean}-skipped.json").write_text('["so100_v2"]')
    monkeypatch.setenv("OPI_PRIVATE_PATTERNS_TEXT", "x")
    scope.update(ROOT=str(tmp_path), REPO="/r", sys=sys, subprocess=SimpleNamespace(run=lambda *a, **k: SimpleNamespace(stdout="in sync", stderr="", returncode=0)), retire=lambda *a, **k: got.append((a, k)) or "done")
    said = scope["publish_remote"]("so100_v1", True, "v2")
    assert [x[1] for x in ran] == ["publish", "export"] and all(x[x.index("--sources") + 1] == "so100_v1" for x in ran)
    assert got[0][1] == dict(only=("so100_v1",)) and said == "done; left as they are in the public set: so100_v2"


def test_empty_touches_the_named_sources(tmp_path, monkeypatch):
    """Fractal's and DROID's public tables are replaced by empty ones: four files change, nothing is deleted, and all others keep their bytes; a source that gives reasoning is refused, and without --write nothing goes out."""
    import hashlib

    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    import hf_backup as H
    monkeypatch.setattr("reason_look.FOUND", {})
    monkeypatch.setattr(H, "token", lambda: None)
    for s in ("fractal", "droid", "hydra"):
        d = tmp_path / "derived/reason-v2" / s / "label-off"
        d.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist([dict(episode_index=e, frame=0, instruction=f"task {e}", instruction_matches_video=e != 1) for e in range(3)]), d / "reasoning.parquet")
        (d.parent / "chains.json").write_text("new")
    S = {x.name: x for x in H.SETS}["reasoning-v2"]
    hub = {f"derived/reason-v2/{s}/{f}": f"old {s}".encode() for s in ("fractal", "droid", "yam_abc", "so100_v3", "so100_v1") for f in ("label-off/reasoning.parquet", "label-off/mismatched.json", "chains.json", "keyframes.parquet")}
    before = dict(hub)
    tree = lambda *a, **k: [SimpleNamespace(path=f, blob_id=hashlib.sha1(x).hexdigest()) for f, x in hub.items()]
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **k: SimpleNamespace(list_repo_tree=tree))

    def sync(cmd, env, **k):
        hub.update({f: (Path(env["OPI_DATA"]) / S.base / f).read_bytes() for f in H.local_files(S, Path(env["OPI_DATA"]))})
        return SimpleNamespace(stdout="reasoning-v2 OK", stderr="", returncode=0)
    body = [n for n in ast.parse((Path(__file__).parent / "reason_modal.py").read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "empty_remote"]
    body[0].decorator_list = []
    scope = dict(os=os, sys=sys, Path=Path, ROOT=str(tmp_path), REPO="/r", view=lambda: None, subprocess=SimpleNamespace(run=sync),
                 run=lambda script, command, *a: M.cmd_export(SimpleNamespace(root=tmp_path, sources=a[a.index("--sources") + 1])))
    exec(ast.unparse(ast.Module(body, [])), scope)
    monkeypatch.setenv("OPI_PRIVATE_PATTERNS_TEXT", "x")
    assert "nothing sent" in scope["empty_remote"]("fractal,droid", False) and hub == before
    with pytest.raises(RuntimeError, match="gives reasoning"):
        scope["empty_remote"]("fractal,so100_v1", True)
    said = scope["empty_remote"]("fractal,droid", True)
    at = "derived/reason-v2/fractal/label-off/"
    two = {f"derived/reason-v2/{s}/label-off/{f}" for s in ("fractal", "droid") for f in ("reasoning.parquet", "mismatched.json")}
    assert {f for f in hub if hub[f] != before.get(f)} == two and set(hub) == set(before) and "16 files as before" in said
    (tmp_path / "t.parquet").write_bytes(hub[at + "reasoning.parquet"])
    assert len(pq.read_table(tmp_path / "t.parquet")) == 0 and json.loads(hub[at + "mismatched.json"]) == {"1": "task 1"}
    again = scope["empty_remote"]("fractal,droid", True)                      # after a lost connection, say
    assert "changed nothing" in again and "Already as they should be" in again and len(hub) == len(before)
    card = H.card(S)                                                          # what it says of the tables is what this leaves there
    assert "We no longer train on their reasoning. The `droid` and `fractal` tables are now empty (the 26 December versions remain in this repo's history); `yam_abc`, `yam_molmoact`, `so100_v2` and `so100_v3` are left as they were on 26 December." in card
    assert all(hub[f] == before[f] for f in before if any(f"/{s}/" in f for s in ("yam_abc", "so100_v3")))
