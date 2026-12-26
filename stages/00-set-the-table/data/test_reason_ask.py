"""reason_ask.py and the requests with the sensors' additions, on the tiny store of test_reason_v2.py (no network)."""
import copy
import json
import shutil
import sys

import pyarrow.parquet as pq
import pytest

import reason_ask as Q
import reason_sensors as R
import reason_v2 as V
from test_reason_v2 import args, fake_reply, make_store


def words(messages):
    return "\n".join(c["text"] for c in messages[1]["content"] if c["type"] == "text")


def pictures(messages):
    return sum(c["type"] == "image_url" for c in messages[1]["content"])


def with_wrist(store):
    """A wrist sidecar that is the main view again, for episode 0 alone."""
    import pyarrow as pa
    (store / "wrist").mkdir()
    shutil.copy(store / "frames/shard-0000.tar", store / "wrist/shard-0000.tar")
    t = pq.read_table(store / "data/shard-0000.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([dict(episode=r["episode"], row=r["row"], wrist_offset=r["jpeg_offset"] if r["episode"] == 0 else -1,
                                              wrist_size=r["jpeg_size"] if r["episode"] == 0 else 0) for r in t]), store / "wrist/shard-0000.parquet")


def test_droid_request(tmp_path):
    make_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    before = (tmp_path / "derived/reason-v2/droid/keyframes.parquet").read_bytes()
    plain, run = (V.SourceRun(tmp_path, "droid", n, None, ask=a) for n, a in (("p", "plain"), ("s", "sensors")))
    msg = lambda r, c="droid-0": V.build_messages(c, r.by_chain[c], r.frames, r.system, r.wrist)
    a, b = words(msg(plain)), words(msg(run))
    assert "timeline" not in a and "lifted" not in a and pictures(msg(plain)) == pictures(msg(run))
    # told to close at row 12, seen at 13; the arm rises from row 15 on
    assert "Gripper timeline (sensors): the jaws begin to close after e1f12, shut from e1f16 to e1f30 (stopped on something, probably holding it)." in b
    rows = {r["frame"]: r for r in run.by_chain["droid-0"]}
    assert {f for f, r in rows.items() if r["not_lifted"]} == {16} and f"- arm: {V.NOT_LIFTED}" in b
    assert (plain.temperature, run.temperature) == (0.7, 0.25) and V.body_for([], 0.25)["temperature"] == 0.25 and V.body_for([])["temperature"] == 0.7
    assert plain.system == V.system_prompt("franka_droid") and "never that it holds" not in plain.system and "never that it holds" in run.system and "arm_obs" not in run.system
    assert (tmp_path / "derived/reason-v2/droid/keyframes.parquet").read_bytes() == before
    # a restart reads the same from the run's folder
    kept = pq.read_table(run.dir / Q.FILE)
    again = V.SourceRun(tmp_path, "droid", "s", None)
    assert words(msg(again)) == b and pq.read_table(run.dir / Q.FILE).equals(kept)


def test_so100_request_and_build(tmp_path):
    """The hint in the request is the hint in the labels; replies to the plain request keep the old one."""
    with_wrist(make_store(tmp_path, "so100_x", "so100"))
    V.cmd_chains(args(tmp_path, source="so100_x"))
    run = V.SourceRun(tmp_path, "so100_x", "s", None)
    msg = lambda c: V.build_messages(c, run.by_chain[c], run.frames, run.system, run.wrist)
    n, tasks = len(run.by_chain["so100_x-0"]), sum(r["is_task"] for r in run.by_chain["so100_x-0"])
    assert pictures(msg("so100_x-0")) == n + tasks and pictures(msg("so100_x-1")) == n and "wrist view" in words(msg("so100_x-0"))
    assert "timeline" not in words(msg("so100_x-0")) and run.temperature == 0.7
    old = {r["frame"]: r["gripper"] for r in pq.read_table(tmp_path / "derived/reason-v2/so100_x/keyframes.parquet").to_pylist() if r["episode_index"] == 0}
    new = {r["frame"]: r["gripper"] for r in run.by_chain["so100_x-0"]}
    assert old[20] == "closed" and new[20] == "closed" + V.PART_WAY
    for ask in ({"ask": Q.RULE}, {}):
        with open(run.dir / "attempts.jsonl", "w") as f:
            e = run.expects["so100_x-0"]
            f.write(json.dumps(dict(chain_id="so100_x-0", type="reply", raw="{}", reply=fake_reply(e["task_ids"], e["motion_ids"]), errors=[], seconds=1.0, finish_reason="stop", **ask) | {"try": 0}) + "\n")
        V.write_replies(run.dir, V.read_jsonl(run.dir / "attempts.jsonl"))
        rows, _ = V.build_rows(tmp_path, "so100_x", "s")
        assert {r["frame"]: r["gripper"] for r in rows} == (new if ask else old)


@pytest.mark.parametrize("robot", ["franka_droid", "google_fractal", "so100", "so101", "yam_bimanual", "franka_fmb"])
def test_prompts(robot):
    ask, plain = V.ask_for(robot), V.system_prompt(robot)
    text = V.system_prompt(robot, ask)
    assert V.ask_for(robot, "plain") is None and V.PUSH_RULE in text and V.PUSH_RULE not in plain and V.WORDS_RULE in text
    assert (V.TIMELINE_RULE in text, "wrist" in text, V.BETWEEN_RULE in text) == tuple(bool(ask.get(k)) for k in ("timeline", "wrist", "between"))
    numbers = [int(x.split(".")[0]) for x in text.split("\n\nTASK STEPS")[0].split("RULES FOR ALL TEXT\n")[1].split("\n")]
    assert numbers == list(range(1, len(numbers) + 1))
    assert ("arm_obs" in text) == (robot == "yam_bimanual") and "arm_obs" not in json.dumps(V.rf.REPLY_SCHEMA)


def two_arm_reply():
    y = V.two_arm_example()
    return dict(arm_obs=[dict(id=s["id"], left="open and idle", right=x) for s, x in zip(y["task_steps"], V.EXAMPLE_OBS)], **y)


def test_arm_obs():
    y = two_arm_reply()
    e = dict(task_ids=[s["id"] for s in y["task_steps"]], motion_ids=[m["id"] for m in y["motion_steps"]], episodes=1, names=[], plan_range=[1, 5], ordered=True, parts=2,
             grippers=["left gripper", "right gripper"], open_arms={"e1f08": {"right": "open"}}, plain="pick up the marker", obs=True)
    assert V.check(copy.deepcopy(y), e) == ([], [])                       # the prompt's own example
    for change, want in ((lambda o: o.pop(), "exactly these ids"), (lambda o: o[1].update(right="holds the marker"), "e1f08 arm_obs right: the right gripper's hint"),
                         (lambda o: o[0].update(left="above 2 cups"), "no digits"), (lambda o: o[0].pop("left"), "1-12 words")):
        bad = copy.deepcopy(y)
        change(bad["arm_obs"])
        assert any(want in x for x in V.check(bad, e)[1]), want
    bad = {k: v for k, v in copy.deepcopy(y).items() if k != "arm_obs"}
    assert any(x.startswith("arm_obs") for x in V.check(bad, e)[1]) and V.check(bad, dict(e, obs=False))[1] == []


def test_words_no_label_may_have():
    for x in ("Must放回 it.", "The move hint says close.", "As in the last keyframe.", "Seen in frame 12.", "The sensor shows it.", "The prompt says so."):
        assert V.odd_words("The {cup} stands there. " + x) == x
    assert V.odd_words("A photo frame stands there. It\u2019s promptly done \u2013 fine.") is None and V.odd_words(None) is None
    assert V.odd_words("Pick up the sensor.", "put the motion sensors in the box") is None and V.odd_words("Pick up 放 the sensor.", "放 sensor")
    y = copy.deepcopy(V.EXAMPLE)
    e = dict(task_ids=[t["id"] for t in y["task_steps"]], motion_ids=[m["id"] for m in y["motion_steps"]], episodes=1, names=[], plan_range=[1, 5], ordered=True, parts=2)
    y["task_steps"][1]["memory"]["objects"][0]["state"] = "即将 held"
    y["motion_steps"][0]["motion"] += " The hint says so."
    assert V.check(copy.deepcopy(y), e)[1] == []                         # the plain request, as before
    assert [x.split(":")[0] for x in V.check(y, dict(e, plain="x"))[1]] == ["e1f08 memory objects state", "e1f00 motion"]


def test_lines():
    ids = [(4 * k, f"e1f{4 * k:02d}") for k in range(8)]
    import numpy as np
    S, A = np.zeros((32, 7)), np.zeros((32, 7))
    S[:, 6], A[:, 6] = [1] * 8 + [.4] * 8 + [1] * 5 + [0] * 2 + [1] * 9, [1] * 7 + [0] * 8 + [1] * 5 + [0] * 2 + [1] * 10
    line = Q.arm_line(R.ArmJaws(V, S, A), ids)
    assert line == "closes on something from e1f08 to e1f12; fully (empty or on something thin) only between e1f20 and e1f24; not closed at any other keyframe"
    assert Q.arm_line(R.ArmJaws(V, np.r_[S[:4]], np.r_[A[:4]]), ids) == "never closes" and Q.swings(S[:, 6])[0] == (7, 8, -1)
