"""reason_cloth.py: which tasks are about cloth, and that --no-cloth keeps them out of label, build and the drop list, also in a later pass."""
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
    for x in ("pack the container", "place and organize the paper towels onto the shelf", "fold the cardboard box", "place the top block", "change the plates", "stack the hats",
              "hang the mug on the rack", "fold the glasses", "", None):
        assert not C.task(x), x
def store(root, cloth=1):
    """yam_x with this many cloth chains, from yam_x-0 on, and some that are not."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(test_reason_ask, "make_store", lambda *a: make_store(*a, n_eps=max(6, cloth)))
        d = test_reason_ask.yam_store(root, True)
    eps = pq.read_table(d / "meta/episodes.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([dict(x, instruction="fold the shirt", instructions=["fold the shirt"]) if x["episode"] < cloth else x for x in eps]), d / "meta/episodes.parquet")
    V.cmd_chains(args(root, source="yam_x"))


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


def test_no_cloth_label(tmp_path, monkeypatch):
    """label --no-cloth asks nothing of the cloth chain. The run's folder keeps the choice for a later pass and for build, and the chain's old replies neither come back nor count."""
    store(tmp_path)
    good = lambda: (e := V.SourceRun(tmp_path, "yam_x", "x", None).expects["yam_x-0"]) and dict(arm_obs=[dict(id=i, left="near the block", right="near the bowl") for i in e["task_ids"]], **no_motion(fake_reply(e["task_ids"], e["motion_ids"])))
    label(tmp_path, monkeypatch, "a", [good()])
    assert V.build_rows(tmp_path, "yam_x", "a")[0]
    label(tmp_path, monkeypatch, "f", [dict(plan=[])] * 4)                                        # one that failed: it must not count, and so not stop a run
    assert V.SourceRun(tmp_path, "yam_x", "f", None).failed == {"yam_x-0"}
    for name in ("a", "f"):
        for kw in (dict(no_cloth=True), {}):
            sent, run = label(tmp_path, monkeypatch, name, [], **kw)
            assert sent == [] and run.chains == [] and not run.done and not run.failed and V.build_rows(tmp_path, "yam_x", name)[0] == []
        assert json.loads((tmp_path / f"derived/reason-v2/status-{name}.json").read_text())["chains_failed"] == 0
    assert set(V.SourceRun(tmp_path, "yam_x", "a", None).chains) == {f"yam_x-{k}" for k in (1, 2, 4, 5)} and "yam_x-0" in V.SourceRun(tmp_path, "yam_x", "other", None).chains


def no_motion(y):
    for s in y["motion_steps"]:
        s["motion"] = "The {left gripper} is above the {block}. Goal: reach it. Move forward."
    return y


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
        return [dict(source=s, episode=e, frame=f, column="think", kind="shut, said open", jaws="shut", sentence="T", task=True) for e, f in [(e, 8 * k) for e in (0, 1) for k in range(6)] + [(2, 8)]]
    monkeypatch.setattr(R, "check", check)
    go = lambda *more: (monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "--sources", "yam_x", *more]), R.main())
    listed = lambda: {k: v for k, v in json.loads((d / E.DROPPED).read_text()).items() if k not in ("rules", "labels")}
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
    assert s.count('["--no-cloth"] if no_cloth else []') == 2 and "(s, write, allow_many, no_cloth)" in s
