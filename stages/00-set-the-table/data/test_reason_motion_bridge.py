"""Tests of reason_motion_bridge.py: Bridge's "Stop." only where the robot stops. No network, no GPU; the command is in test_reason_v2.py."""
from __future__ import annotations

import ast
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reason_ends as ends  # noqa: E402
import reason_motion_bridge as B  # noqa: E402

TEXTS = {3: "Pick up the can.", 4: "close the drawer"}
STILL, DOWN = ["stop", "stop"], ["down slightly", "down slightly"]


def test_repair():
    r = B.repair
    # false: a slow approach, the jaws, a motion later in the chunk
    assert r("The open gripper is above the can. Goal: approach the can. Stop.", DOWN) == "The open gripper is above the can. Goal: approach the can. Move down slightly."
    assert r("The held cube is over the tower. Goal: release. Stop.", ["open gripper", "stop"]) == "The held cube is over the tower. Goal: release. Open gripper, then hold still."
    assert r("The gripper is beside the can. Goal: close around it. Stop.", ["stop", "close gripper"]) == "The gripper is beside the can. Goal: close around it. Hold still, then close gripper."
    assert r("Goal: lower it. Stop.", ["stop", "stop", "down"]) == "Goal: lower it. Hold still, then move down."
    # a goal that is only to rest becomes the subtask; one about an object stays
    assert r("The cloth is flat. Goal: stop. Stop.", ["up", "up"], "retreat from the cloth") == "The cloth is flat. Goal: retreat from the cloth. Move up."
    assert r("The can stands. Goal: stay clear of it. Stop.", ["up", "up"], "retreat") == "The can stands. Goal: stay clear of it. Move up."
    # Bridge's other words for it
    for x in ("Stop motion.", "Stop moving.", "Stop all motion.", "No motion.", "No motion needed.", "No further movement required."):
        assert r(f"It is over the pot. Goal: lower it. {x}", DOWN) == "It is over the pot. Goal: lower it. Move down slightly.", x
        assert B.rests(f"Goal: a. {x}")
    assert r("The gripper is open. Stop.", DOWN) == "The gripper is open. Move down slightly."                       # no goal
    # true, or not a rest: untouched
    for x, m in (("Goal: grasp it. Stop.", STILL), ("Goal: grasp it. Stop.", ["end"]), ("Goal: close fingers. Stop.", STILL), ("Goal: lower it. Move down.", STILL),
                 ("Goal: lower it. Move left.", DOWN), ("Goal: lower it. Move down, then stop.", ["down", "stop"]), ("Goal: hold the cup. Move up.", DOWN), ("", DOWN), (None, DOWN)):
        assert r(x, m) == x
    for x in ("Goal: a. Stop.", "Goal: a. Stop motion.", "Goal: stop. Stop."):
        for m in (DOWN, ["stop", "close gripper"], ["open gripper", "end"], STILL):
            assert r(r(x, m, "sub"), m, "sub") == r(x, m, "sub")


def test_a_later_jaw_motion_stays():
    r = B.repair
    old, new = "Goal: grasp it. Stop, then close gripper.", "Goal: grasp it. Move down slightly, then close gripper."
    assert r(old, DOWN, None, ["close gripper"]) == new == r(new, DOWN, None, ["close gripper"])
    assert r(old, DOWN) == "Goal: grasp it. Move down slightly."                                  # the jaws do not move
    assert r(old, DOWN, None, ["open gripper"]) == "Goal: grasp it. Move down slightly."          # the other way
    assert r("Goal: grasp it. Stop.", DOWN, None, ["close gripper"]) == "Goal: grasp it. Move down slightly."       # the text did not say it
    assert r(old, ["down", "close gripper"], None, ["close gripper"]) == "Goal: grasp it. Move down, then close gripper."


def make(tmp_path):
    """Two episodes of 25 frames in a frame store, and their labels, every motion text a rest. Episode 3: slow down, still, jaws, up. 4: still."""
    n = 25
    S, A = np.zeros((2, n, 8)), np.zeros((2, n, 7))
    S[:, :, 7] = A[:, :, 6] = 1
    z = S[0, :, 2]
    z[:9] = -0.0035 * np.arange(9)                              # 3.5 mm a frame: 7 mm in 0.4 s, under ECoT's and the old limits
    z[9:17] = z[8]
    z[17:] = z[8] + 0.02 * np.arange(1, n - 16)
    A[0, 13:, 6] = 0
    S[0, 15:, 7] = 0.3
    d = tmp_path / "datasets" / "bridge_jpeg" / "data"
    d.mkdir(parents=True)
    vec = lambda X: pa.array(X.reshape(-1, X.shape[-1]).tolist(), pa.list_(pa.float32()))
    perm = np.random.default_rng(0).permutation(2 * n)
    pq.write_table(pa.table({"episode_index": pa.array(np.repeat([3, 4], n)), "frame_index": pa.array(np.tile(np.arange(n), 2)), "observation.state": vec(S), "action": vec(A)}).take(
        pa.array(perm)), d / "chunk-000.parquet")
    meta = tmp_path / "datasets" / "bridge_jpeg" / "meta"
    meta.mkdir()
    pq.write_table(pa.table({"episode_index": [3, 4], "instruction": ["pick up the can", "Close the drawer"]}), meta / "episode_table.parquet")
    rows = [dict(episode_index=e, frame=f, motion="The gripper is open. Goal: approach the can. Stop.", motion_raw="raw", latest_subtask="approach the can", think=f"t{e}-{f}", instruction=TEXTS[e])
            for e in (3, 4) for f in (*range(0, n - 1, 4), n - 1)]
    path = tmp_path / "derived" / "reason" / "label-off" / "reasoning.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata({b"a": b"b"}), path)
    return path, tmp_path / "datasets" / "bridge_jpeg"


def test_table(tmp_path):
    path, store = make(tmp_path)
    before = pq.read_table(path)
    dry = B.repair_table(path, store, dry=True)
    assert pq.read_table(path).equals(before) and not B.marked(path) and dry["texts changed"] == 6
    count = B.repair_table(path, store)
    after = pq.read_table(path)
    got = {(r["episode_index"], r["frame"]): r["motion"].split("Goal: approach the can. ")[1] for r in after.to_pylist()}
    assert [got[3, f] for f in (0, 4, 8, 12, 16, 20, 24)] == ["Move down slightly.", "Move down slightly.", "Hold still, then close gripper.", "Close gripper.",
                                                              "Move up.", "Move up.", "Stop."]          # nothing is left to move on the last frame
    assert all(v == "Stop." for (e, _), v in got.items() if e == 4)                          # it does rest
    # nothing else changes, the first version is kept, and a second run does nothing
    assert after.schema.equals(before.schema) and after.schema.metadata[b"a"] == b"b" and B.marked(path)
    assert all(after[c].equals(before[c]) for c in before.column_names if c != "motion")
    assert pq.read_table(path.with_name(B.BEFORE)).equals(before)
    assert count["\"Stop.\" before"] == 14 and count["\"Stop.\" before, while the robot moves"] == 6 and count["\"Stop.\" after, while the robot moves"] == 0
    os.utime(path, (1e9, 1e9))
    was = path.stat()
    again = B.repair_table(path, store)
    assert (path.stat().st_mtime_ns, path.stat().st_ino) == (was.st_mtime_ns, was.st_ino)          # not written again: the mix cache keeps its name
    assert again["texts changed"] == 0 and pq.read_table(path).equals(after) and pq.read_table(path.with_name(B.BEFORE)).equals(before)


def test_it_refuses_another_store(tmp_path):
    path, store = make(tmp_path)
    t = pq.read_table(path)
    for rows in ([dict(t.to_pylist()[0], episode_index=5)], [dict(t.to_pylist()[0], frame=25)]):
        pq.write_table(pa.Table.from_pylist(t.to_pylist() + rows), path)
        h = ends.file_hash(path)
        with pytest.raises(SystemExit):
            B.repair_table(path, store)
        assert ends.file_hash(path) == h and not path.with_name(B.BEFORE).exists()


def test_count_only_false_stops():
    rows = [dict(episode_index=0, frame=f, motion="Goal: a. Stop.", latest_subtask="b") for f in (0, 4, 8)]
    c = collections.Counter()
    assert B.repair_rows(rows, {0: {0: (DOWN, []), 4: (STILL, []), 8: (["end"], [])}}, c) == ["Goal: a. Move down slightly.", "Goal: a. Stop.", "Goal: a. Stop."]
    assert c["texts changed"] == 1 and c["\"Stop.\" after"] == 2 and c["\"Stop.\" after, while the robot moves"] == 0


def test_a_last_keyframe_before_the_end_is_judged(tmp_path):
    """Episode 3 goes up until its last frame, 24: a last keyframe on frame 22 is not the end, one on 24 is. Episode 4 rests."""
    path, store = make(tmp_path)
    rows = [r for r in pq.read_table(path).to_pylist() if r["frame"] < 20]
    more = [dict(rows[0], episode_index=e, frame=f, instruction=TEXTS[e]) for e, f in ((3, 22), (4, 22))]
    pq.write_table(pa.Table.from_pylist(rows + more), path)
    assert B.repair_table(path, store)["\"Stop.\" after, while the robot moves"] == 0
    got = {(r["episode_index"], r["frame"]): r["motion"].split("Goal: approach the can. ")[1] for r in pq.read_table(path).to_pylist()}
    assert got[3, 22] == "Move up." and got[4, 22] == "Stop."


def test_it_refuses_swapped_episodes(tmp_path):
    """Two episodes of the same length under each other's number: every frame exists, but the instructions are wrong."""
    path, store = make(tmp_path)
    rows = [dict(r, episode_index={3: 4, 4: 3}[r["episode_index"]]) for r in pq.read_table(path).to_pylist()]
    pq.write_table(pa.Table.from_pylist(rows), path)
    h = ends.file_hash(path)
    for dry in (True, False):
        with pytest.raises(SystemExit, match="2 of 2 episodes have another instruction"):
            B.repair_table(path, store, dry)
    assert ends.file_hash(path) == h and not path.with_name(B.BEFORE).exists()
    # up to 1%: those are left as they are, the others are put right
    table = store / "meta" / "episode_table.parquet"
    pq.write_table(pa.table({"episode_index": list(range(200)), "instruction": [f"task {e}" for e in range(200)]}), table)
    many = lambda swap: [dict(episode_index=e, instruction=f"Task {swap.get(e, e)}") for e in range(200)]
    assert B.strangers(many({}), store) == set() and B.strangers(many({0: 22, 22: 0}), store) == {0, 22}
    with pytest.raises(SystemExit):
        B.strangers(many({0: 22, 22: 0, 5: 6}), store)
    assert B.repair_rows([dict(episode_index=0, frame=0, motion="Goal: a. Stop.")], {}, collections.Counter()) == ["Goal: a. Stop."]


def test_it_refuses_while_a_run_is_going(tmp_path):
    path, store = make(tmp_path)
    label, page = path.with_name("status.json"), tmp_path / "page"
    train = page / "runs" / "v2" / "status.json"
    train.parent.mkdir(parents=True)
    cmd = [sys.executable, B.__file__, "--root", str(tmp_path), "--run-page", str(page)]
    h, old = ends.file_hash(path), time.time() - 2 * B.M.LIVE_S
    for p, live, over in ((label, dict(final=False), dict(final=True)), (train, dict(status="training"), dict(status="done")), (train, dict(status="evaluating"), dict(status="failed"))):
        p.write_text(json.dumps(live))
        assert len(B.at_work(tmp_path, path, [page])) == 1
        got = subprocess.run(cmd, capture_output=True, text=True)
        assert got.returncode and "nothing written" in got.stderr and str(p) in got.stderr and ends.file_hash(path) == h
        assert subprocess.run([*cmd, "--dry-run"], capture_output=True).returncode == 0                  # counting is always allowed
        os.utime(p, (old, old))                                                                       # its last word is old: it was cut off
        assert B.at_work(tmp_path, path, [page]) == []
        p.write_text(json.dumps(over))
        assert B.at_work(tmp_path, path, [page]) == []
    # a process that was given this file, by any name of it
    link = tmp_path / "link.parquet"
    link.symlink_to(path)
    at = lambda *a: B.reads(["python", "train.py", *a], str(tmp_path), path)
    assert at("--reasoning-parquet", str(link)) and at("--reasoning-parquet=link.parquet") and not at("--reasoning-parquet", "other.parquet") and not at()
    assert B.reads(["python", "x/p13_label.py", "--mode", "off"], "/", path)
    if sys.platform == "linux":
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--reasoning-parquet", str(link)])
        try:
            time.sleep(0.5)
            assert [x for x in B.at_work(tmp_path, path) if f"process {p.pid} " in x]
        finally:
            p.kill()
    assert subprocess.run(cmd, capture_output=True, text=True).returncode == 0 and ends.file_hash(path) != h


def test_modal_apps_at_work():
    """reason_modal.busy, without importing the app (it needs Modal and the labeller's key)."""
    tree = ast.parse(Path(B.__file__).with_name("reason_modal.py").read_text())
    scope = {}
    exec(ast.unparse(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "busy")), scope)
    a = lambda i, name, state="ephemeral", tasks="1": dict(app_id=i, description=name, state=state, tasks=tasks)
    apps = [a("1", "open-pi-v2-reason"), a("2", "open-pi-v2-launch"), a("3", "open-pi-v2-gates", "stopped", "0"), a("4", "open-pi-evals", "deployed", "0"), a("5", "else")]
    assert scope["busy"](apps, "1") == ["open-pi-v2-launch (2)"]
