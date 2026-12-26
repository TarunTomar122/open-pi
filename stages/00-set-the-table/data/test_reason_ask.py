"""reason_ask.py and the requests with the sensors' additions, on the tiny store of test_reason_v2.py (no network)."""
import copy
import json
import shutil

import numpy as np
import pyarrow as pa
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
        if not ask:
            with pytest.raises(SystemExit, match="new run name"):        # two kinds of request in one run
                V.SourceRun(tmp_path, "so100_x", "s", None)
        rows, _ = V.build_rows(tmp_path, "so100_x", "s")
        assert {r["frame"]: r["gripper"] for r in rows} == (new if ask else old)


def test_another_store_is_refused(tmp_path):
    """The additions belong to the keyframes, the store and the rule they were made with; and SO-100 and YAM need wrist pictures."""
    d = make_store(tmp_path, "so100_x", "so100")
    V.cmd_chains(args(tmp_path, source="so100_x"))
    run = lambda name="s": V.SourceRun(tmp_path, "so100_x", name, None)
    with pytest.raises(SystemExit, match="no task keyframe has a wrist picture"):
        run("none")
    with_wrist(d)
    r = run()
    e = r.expects["so100_x-0"]
    line = dict(chain_id="so100_x-0", type="reply", raw="{}", reply=fake_reply(e["task_ids"], e["motion_ids"]), errors=[], ask=Q.RULE) | {"try": 0}
    V.write_replies(r.dir, [line])
    assert run().chains and V.build_rows(tmp_path, "so100_x", "s")[0]
    V.write_replies(r.dir, [dict(line, ask="sensors-1")])
    with pytest.raises(SystemExit, match="sensors-1"):
        V.build_rows(tmp_path, "so100_x", "s")
    V.write_replies(r.dir, [line])
    json.dump(dict(gripper_state="none", keys={}), open(d / "meta/stats.json", "w"))
    for go in (run, lambda: V.build_rows(tmp_path, "so100_x", "s")):
        with pytest.raises(SystemExit, match="new run name"):
            go()
    assert run("s2").chains


def yam_store(root, pair):
    """A YAM store in the robot's units (jaws in metres, 0.01 shut and 0.09 open). The left arm closes on a thing at row 8 and opens at 20, the
    right one stays open until it shuts on nothing at 24. pair: wrist_left/ (dark) and wrist_right/ (light), or one stitched wrist/."""
    import io
    import tarfile
    from PIL import Image
    d = make_store(root, "yam_x", "yam_bimanual")
    t = pq.read_table(d / "data/shard-0000.parquet").to_pylist()
    for r in t:
        k = r["row"]
        left, lcmd = (.4 if 9 <= k < 21 else 1.0), (0.0 if 8 <= k < 20 else 1.0)
        right, rcmd = (0.0 if k >= 25 else 1.0), (0.0 if k >= 24 else 1.0)
        S, A = [0.5 * k, 20, 30, 0, 0, 0, left, 0, 20, 30, 0, 0, 0, right], [0.5 * k, 20, 30, 0, 0, 0, lcmd, 0, 20, 30, 0, 0, 0, rcmd]
        r["state"], r["action"] = ([x if i % 7 < 6 else .01 + .08 * x for i, x in enumerate(M)] for M in (S, A))
    pq.write_table(pa.Table.from_pylist(t), d / "data/shard-0000.parquet")
    q = dict(p01=([0.0] * 6 + [.01]) * 2, p99=([1.0] * 6 + [.09]) * 2)
    json.dump(dict(gripper_state="minmax", gripper_action="minmax", keys={"yam_x": dict(state=q, action=q)}), open(d / "meta/stats.json", "w"))
    for name, shade in (("wrist_left", 30), ("wrist_right", 220)) if pair else (("wrist", 30),):
        (d / name).mkdir()
        rows = []
        with tarfile.open(d / name / "shard-0000.tar", "w", format=tarfile.USTAR_FORMAT) as tar:
            for r in t:
                b = io.BytesIO()
                im = Image.new("RGB", (256, 256), (shade,) * 3)
                if name == "wrist":
                    im.paste((220,) * 3, (128, 0, 256, 256))
                im.save(b, "JPEG", quality=95, subsampling=0)
                ti = tarfile.TarInfo(f"{r['episode']}/{r['row']}.jpg")
                ti.size = len(b.getvalue())
                tar.addfile(ti, io.BytesIO(b.getvalue()))
                dead = name == "wrist_right" and r["episode"] == 1
                rows.append(dict(episode=r["episode"], row=r["row"], wrist_offset=-1 if dead else tar.offset - (ti.size + 511) // 512 * 512, wrist_size=0 if dead else ti.size))
        pq.write_table(pa.Table.from_pylist(rows), d / name / "shard-0000.parquet")
    return d


@pytest.mark.parametrize("pair", [True, False])
def test_yam_request(tmp_path, pair, capsys):
    """Each arm's jaws and wrist view stay with their side, and the jaws are read in the robot's own units."""
    import base64
    import collections
    import io
    from PIL import Image
    yam_store(tmp_path, pair)
    V.cmd_chains(args(tmp_path, source="yam_x"))
    run = V.SourceRun(tmp_path, "yam_x", "s", None)
    out = capsys.readouterr().out
    assert "(100%) have a wrist picture" in out and ("from the pair" in out) == pair
    line = min(run.by_chain["yam_x-0"], key=lambda r: r["frame"])["timeline"]
    left, right = line.split(" right gripper ")
    assert left.startswith("left gripper closes on something from e1f") and "fully" not in left and right.startswith("closes fully") and "on something from" not in right.replace("on something thin", "")
    def shades(c):
        m = V.build_messages(c, run.by_chain[c], run.frames, run.system, run.wrist)[1]["content"]
        got = {x["text"].split(", ")[1][:11]: m[k + 1] for k, x in enumerate(m) if x["type"] == "text" and " wrist (the" in x["text"] and x["text"].startswith("e1f00")}
        im = {k: np.asarray(Image.open(io.BytesIO(base64.b64decode(v["image_url"]["url"].split(",")[1]))).convert("L"), float) for k, v in got.items()}
        assert all(a.shape == (256, 256) for a in im.values())
        return {k.strip(): float(round(a.mean(), -1)) for k, a in im.items()}
    assert shades("yam_x-0") == {"Left wrist": 30, "Right wrist": 220}                       # the old picture is cut in two
    assert not pair or shades("yam_x-1") == {"Left wrist": 30}                              # its right camera is dead
    # the check of the labels
    row = lambda f, think: dict(episode_index=0, frame=f, image_shard=0, image_offset=0, image_size=1, is_task=True, instruction="x", subtask="s", think=think, memory_out="", motion="")
    p = tmp_path / "t.parquet"
    memory = "<memory>\nMoved.\n<plan>\n[ ] x\n</plan>\nblock: held by the right gripper\nbowl: placed on the table\n</memory>"
    pq.write_table(pa.Table.from_pylist([row(4, "The {left gripper} holds the {block}."), dict(row(12, "x"), memory_out=memory), row(14, "The {left gripper} holds the {block}."), row(16, "The {right gripper} holds the {block}.")]), p)
    got = R.check(V, "yam_x", tmp_path, p, collections.Counter())
    assert [(x["frame"], x["kind"], x["jaws"]) for x in got] == [(4, "held, jaws open", "left: open"), (12, "held, jaws open", "right: open"), (16, "held, jaws open", "right: open")]


def test_real_units(tmp_path):
    """Jaws in degrees with a stats.json (SO-100): the hints and the check read them scaled; the words of every phrasing are allowed."""
    import collections
    d = make_store(tmp_path, "so100_x", "so100")
    V.cmd_chains(args(tmp_path, source="so100_x"))
    want = pq.read_table(tmp_path / "derived/reason-v2/so100_x/keyframes.parquet").to_pylist()
    t = pq.read_table(d / "data/shard-0000.parquet").to_pylist()
    for r in t:
        r["state"][6], r["action"][6] = (5 + 40 * r[k][6] for k in ("state", "action"))
    pq.write_table(pa.Table.from_pylist(t), d / "data/shard-0000.parquet")
    q = dict(p01=[0.0] * 6 + [5.0], p99=[1.0] * 6 + [45.0])
    json.dump(dict(gripper_state="minmax", gripper_action="minmax", keys={"so100_x": dict(state=q, action=q)}), open(d / "meta/stats.json", "w"))
    with_wrist(d)
    V.cmd_chains(args(tmp_path, source="so100_x"))
    assert [r["gripper"] for r in pq.read_table(tmp_path / "derived/reason-v2/so100_x/keyframes.parquet").to_pylist()] == [r["gripper"] for r in want]
    run = V.SourceRun(tmp_path, "so100_x", "s", None)
    assert {r["frame"]: r["gripper"] for r in run.by_chain["so100_x-0"]}[20] == "closed" + V.PART_WAY
    row = lambda f, think: dict(episode_index=0, frame=f, image_shard=0, image_offset=0, image_size=1, is_task=True, instruction="x", subtask="s", think=think, memory_out="", motion="")
    p, eps = tmp_path / "t.parquet", pq.read_table(d / "meta/episodes.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([dict(e, instructions=[*e["instructions"], "take the sensor"]) for e in eps]), d / "meta/episodes.parquet")
    pq.write_table(pa.Table.from_pylist([row(20, "The open gripper is empty."), row(24, "The sensor lies there."), row(28, "The timeline says so.")]), p)
    assert [(x["frame"], x["kind"]) for x in R.check(V, "so100_x", tmp_path, p, collections.Counter())] == [(28, R.ODD), (20, "empty, jaws hold")]


def test_wide_box():
    """DROID jaws stopped at 0.88 by a box have closed; where a closing cannot be read there is no timeline."""
    S, ids = np.zeros((30, 7)), [(4 * k, f"e1f{4 * k:02d}") for k in range(8)]
    line = lambda stop: Q.one_arm_line(R.Jaws(V, S, np.array([1.0] * 10 + [stop] * 10 + [1.0] * 10), np.array([1.0] * 10 + [0.0] * 10 + [1.0] * 10), 1.0, "franka_droid"), True, ids, 5.0)
    assert "shut from e1f12 to e1f" in line(.88) and "probably holding" in line(.88) and line(.95) is None
    dip = Q.one_arm_line(R.Jaws(V, S, np.array([1.0] * 10 + [.8, .5] + [1.0] * 18), np.array([1.0] * 10 + [0.0] * 2 + [1.0] * 18), 1.0, "franka_droid"), True, ids, 5.0)
    assert "only part of the way, for a moment)" in dip and "empty" not in dip
    ramp = [1.0] * 10 + [.8, .5]
    late = Q.one_arm_line(R.Jaws(V, S[:12], np.array(ramp), np.array([1.0] * 10 + [0.0] * 2), 1.0, "franka_droid"), True, ids[:3], 5.0)       # the episode ends as they close
    slow = Q.one_arm_line(R.Jaws(V, S, np.array([1.0] * 10 + list(np.linspace(.9, .4, 12)) + [1.0] * 8), np.array([1.0] * 10 + [0.6 - 0.2] * 12 + [1.0] * 8), 1.0, "franka_droid"), True, ids, 5.0)
    assert "(only part of the way)" in late and "for a moment" not in (slow or "")
    assert Q.one_arm_line(R.Jaws(V, S, np.ones(30), np.ones(30), 1.0, "franka_droid"), True, ids, 5.0) == "the jaws never close in this episode."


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
    fine = copy.deepcopy(y)
    fine["arm_obs"][1]["right"] = "open beside the marker held by the left gripper"
    assert V.check(fine, e)[1] == []
    fine["arm_obs"][1]["right"] = "open while the left gripper is holding the marker"
    assert V.check(fine, e)[1] == []
    fine["arm_obs"][1]["right"] = "open while the left gripper holds the marker"
    assert V.check(fine, e)[1] == []
    bad = {k: v for k, v in copy.deepcopy(y).items() if k != "arm_obs"}
    assert any(x.startswith("arm_obs") for x in V.check(bad, e)[1]) and V.check(bad, dict(e, obs=False))[1] == []


def test_no_filler_before_the_last_cycle():
    part, move, rest = "closed" + V.PART_WAY, "left arm: stop; right arm: left then up", "left arm: stop; right arm: stop"
    row = lambda k, a, b, m=move: dict(step_id=f"e1f{8 * k:02d}", frame=8 * k, is_task=k % 2 == 0, gripper=f"left: {a} | right: {b}", moves=[m])
    rows = [row(0, "open", "open"), row(1, "open", "closed"), row(2, "open", "open", rest), row(3, "open", V.PARTLY), row(4, "open", part, "left arm: stop; right arm: close gripper"), row(5, "open", "open")]
    assert V.before_last_close(rows) == {"e1f00": ["right"], "e1f16": []} and V.before_last_close(rows[:1]) == {}
    parked = [*rows, row(6, "open", "closed", rest), row(7, "open", "closed", "end")]                     # shut at rest: nothing is taken
    assert V.before_last_close(parked) == V.before_last_close(rows)
    assert list(V.before_last_close([*rows, row(6, "open", "closed"), row(7, "open", "closed", "end")])) == ["e1f00", "e1f16", "e1f32"]      # thin things read as shut too
    bad = lambda i, x, plain="put the tops on the hanger": bool(V.filler_errors(dict(task_steps=[dict(id=i, subtask=x)]), dict(unfinished={"e1f00": ["right"], "e1f16": []}, plain=plain)))
    assert bad("e1f00", "check the box") and not bad("e1f48", "check the box") and not bad("e1f00", "pick up the check card") and not bad("e1f00", "check scale reading", "weigh it and check the scale")
    assert not bad("e1f00", "adjust grip on the tank top") and bad("e1f16", "adjust the white cable") and bad("e1f00", "adjust") and bad("e1f00", "adjust the left gripper")
    assert V.filler_errors(dict(task_steps=[dict(id="a", subtask="wait")]), {}) == []
    weigh = "weigh fifty grams on the scale"
    assert not bad("e1f00", "check scale reading", weigh) and bad("e1f00", "check the lamp", weigh) and bad("e1f00", "check the box", "put the tops in the box")
    assert bad("e1f00", "check the cloth", "fold the checkered cloth") and bad("e1f00", "wait", "give it to the waiter")


def test_words_no_label_may_have():
    for x in ("Must放回 it.", "The move hint says close.", "By the timeline it is shut.", "The hints say open.", "Hints say open.", "Per hint, close gripper.", "As in the last keyframe.", "Seen in frame 12.", "The sensor shows it.", "The hints suggest a grasp.", "Hints suggest it.", "According to hints it is shut.", "Close, following the move hint.", "The prompt says so."):
        assert V.odd_words("The {cup} stands there. " + x) == x
    assert V.odd_words("A photo frame stands there. It\u2019s promptly done \u2013 fine. A hint of red shows. The hint of red is gone. It has a hint of shine.") is None and V.odd_words(None) is None
    assert V.odd_words("Pick up the sensor.", "put the motion sensors in the box") is None and V.odd_words("Pick up 放 the sensor.", "放 sensor")
    y = copy.deepcopy(V.EXAMPLE)
    e = dict(task_ids=[t["id"] for t in y["task_steps"]], motion_ids=[m["id"] for m in y["motion_steps"]], episodes=1, names=[], plan_range=[1, 5], ordered=True, parts=2)
    y["task_steps"][1]["memory"]["objects"][0]["state"] = "即将 held"
    y["motion_steps"][0]["motion"] += " The hint says so."
    assert V.check(copy.deepcopy(y), e)[1] == []                         # the plain request, as before
    assert [x.split(":")[0] for x in V.check(y, dict(e, plain="x"))[1]] == ["e1f08 memory objects state", "e1f00 motion"]


def test_lines():
    ids = [(4 * k, f"e1f{4 * k:02d}") for k in range(8)]
    S, A = np.zeros((32, 7)), np.zeros((32, 7))
    S[:, 6], A[:, 6] = [1] * 8 + [.4] * 8 + [1] * 5 + [0] * 2 + [1] * 9, [1] * 7 + [0] * 8 + [1] * 5 + [0] * 2 + [1] * 10
    line = Q.arm_line(R.ArmJaws(V, S, A), ids)
    assert line == "closes on something from e1f08 to e1f12; fully (empty or on something thin) only between e1f20 and e1f24; not closed at any other keyframe"
    assert Q.arm_line(R.ArmJaws(V, np.r_[S[:4]], np.r_[A[:4]]), ids) == "never closes" and Q.swings(S[:, 6])[0] == (7, 8, -1)


def test_digits_of_the_instruction():
    """"Move the white pawn to d4": the labels may write d4, and no other digit; the plain request stays as it was."""
    krs = lambda **kw: [dict(step_id="e1f00", frame=0, is_task=True, gripper="open", instruction="Move white pawn to D4", instructions=["put the pawn on d4"], moves=["end"], length=1, rate=5.0, shard=0,
                             image_offset=0, image_size=1, **kw)]
    assert V.expect_for(krs(), {})["digits"] == ["d4"] and "digits" not in V.expect_for(krs())
    y = copy.deepcopy(V.EXAMPLE)
    e = dict(task_ids=[s["id"] for s in y["task_steps"]], motion_ids=[m["id"] for m in y["motion_steps"]], episodes=1, names=[], plan_range=[1, 5], ordered=True, parts=2)
    y["task_steps"][1]["memory"]["event"] = "Near D4."
    y["motion_steps"][0]["motion"] = "The open {gripper} is above d4. Goal: reach it. Move down."
    assert V.check(copy.deepcopy(y), dict(e, digits=["d4"]))[1] == [] and len(V.check(copy.deepcopy(y), e)[1]) == 2
    y["task_steps"][1]["memory"]["event"] = "Near d5, 4 left."
    assert len(V.check(y, dict(e, digits=["d4"]))[1]) == 1

    own = lambda *t: V.own_digits([dict(instruction=t[0], instructions=list(t[1:]))])
    assert own("Put 4 blocks by the 7UP can", "move 4 cm to d4, 10cm up", "stack 2.5 times, item 3") == ["4 blocks", "7up", "d4"]
    ok = lambda x: not V.rf.digit(x, ["4 blocks", "7up"])
    assert ok("The 4 blocks and the 7up.") and ok("One of the 4 blocks, 4 block") and ok("no number")
    for x in ("Moved 4 cm, frame 4.", "At frame 4 blocks lie there.", "Moved 4.", "14 blocks", "4 cups", "1.4 blocks", "4"):
        assert not ok(x), x
    y["task_steps"][1]["memory"]["event"] = "Near the bowl."
    y["motion_steps"][0]["motion"] = "The open {gripper} is above 4 {%s}. Goal: reach it. Move down." % y["objects"][0]
    pair = "4 " + y["objects"][0].split()[0]
    assert V.check(copy.deepcopy(y), dict(e, digits=[pair]))[1] == [] and len(V.check(copy.deepcopy(y), dict(e, digits=[]))[1]) == 1

    class Pics:
        def jpeg(self, *a):
            return b"x"
    line = "Digits: these words"
    assert line in words(V.build_messages("c", krs(timeline=None), Pics(), "s")) and line not in words(V.build_messages("c", krs(), Pics(), "s"))


def reply_for(e):
    """fake_reply, with no word about jaws that are shut."""
    y = fake_reply(e["task_ids"], e["motion_ids"])
    for m in y["motion_steps"]:
        if e["jaws"].get(m["id"]) != "open":
            m["motion"] = "The {gripper} is above the {block}. Goal: reach it. Move forward."
    return y


def test_a_long_sentence_gets_another_turn(tmp_path, monkeypatch):
    """label: a chain whose only fault is a long sentence gets a third reply, any other fault two."""
    make_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    e = V.SourceRun(tmp_path, "droid", "x", None).expects["droid-0"]
    good = reply_for(e)
    wordy, wrong = copy.deepcopy(good), copy.deepcopy(good)
    wordy["motion_steps"][0]["motion"] = "The open {gripper} is " + "very " * 60 + "near the {block}. Goal: reach it. Move forward."
    wrong["motion_steps"][0]["motion"] = "The open {gripper} is near the {plate}. Goal: reach it. Move forward."

    def go(name, replies):
        left = list(replies)

        class Fake:
            def chat(self, body):
                return 200, dict(choices=[dict(message=dict(content=json.dumps(left.pop(0))), finish_reason="stop")], usage={}), 0.1
        monkeypatch.setattr(V, "Endpoint", Fake)
        a = args(tmp_path, run=name, ids="droid-0", retry_failed=False, hours=1.0, status_name=name, give_up_hours=1.0, ask="sensors", backend="elm", workers=1, min_workers=1)
        V.cmd_label(a)
        return len(replies) - len(left), V.SourceRun(tmp_path, "droid", name, None, {"droid-0"})
    n, run = go("a", [wordy, wordy, good, good])
    assert n == 3 and run.done == {"droid-0"}
    n, run = go("b", [wordy, wrong, good])
    assert n == 2 and run.failed == {"droid-0"}
    event, digit = copy.deepcopy(good), copy.deepcopy(good)
    event["task_steps"][1]["memory"]["event"], digit["task_steps"][1]["memory"]["event"] = "very " * 60 + "near.", "very " * 60 + "near 4."
    n, run = go("e", [event, event, good, good])
    assert n == 3 and run.done == {"droid-0"}
    n, run = go("d", [digit, digit, good])                              # a digit is no matter of length
    assert n == 2 and run.failed == {"droid-0"}
    n, run = go("c", [wordy] * 5)
    assert n == 3 and run.failed == {"droid-0"}


def test_against_the_jaws():
    """The drop list's kinds "shut, said open" and "held, jaws open", in every text of a reply, by the arm it names; no other request has them."""
    y = copy.deepcopy(V.EXAMPLE)
    a, b = (s["id"] for s in y["task_steps"][:2])
    m = y["motion_steps"]
    for s in y["task_steps"]:
        s["think"], s["memory"]["event"], s["memory"]["objects"] = "Go on.", "Nothing yet.", []
    for s in m:
        s["motion"] = "Goal: reach it. Move down."
    got = lambda jaws: [x.split(": ")[0] for x in V.jaw_errors(y, dict(jaws=jaws))]
    assert got({a: "held", b: "open"}) == [] and V.jaw_errors(y, {}) == []
    y["task_steps"][0]["think"] = "The open {gripper} is above the {cup}. Grasp it now."
    y["task_steps"][1]["memory"]["objects"] = [dict(name="cup", state="held by the {gripper}")]
    y["task_steps"][1]["subtask"] = "open the gripper"
    assert got({a: "held", b: "open"}) == [f"{a} think", f"{b} memory objects"] and got({a: "open", b: "held"}) == [] and got({}) == []
    assert "shut on something here" in V.jaw_errors(y, dict(jaws={a: "held"}))[0] and "open, with nothing in it here" in V.jaw_errors(y, dict(jaws={b: "open"}))[0]
    y["task_steps"][0]["think"] = "The open {right gripper} surrounds the {cup}."
    y["task_steps"][1]["memory"]["objects"][0]["state"] = "held by the {left gripper}"
    two = lambda l, r: f"left: {l} | right: {r}"
    assert got({a: two("open", "held"), b: two("open", "held")}) == [f"{a} think", f"{b} memory objects"]
    assert got({a: two("held", "open"), b: two("held", "open")}) == [] == got({a: two("open", Q.NOT_SURE), b: two(Q.NOT_SURE, "open")})


def test_one_repair_turn_for_the_jaws(tmp_path, monkeypatch):
    """label: what goes against the jaws goes back once, with the reading. The chain is never lost by it."""
    make_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    e = V.SourceRun(tmp_path, "droid", "x", None).expects["droid-0"]
    shut = [i for i, j in e["jaws"].items() if j in ("held", "shut", "empty") and i in e["task_ids"]]
    assert shut and set(e["jaws"].values()) & {"open"}
    good = reply_for(e)
    said, wrong = copy.deepcopy(good), copy.deepcopy(good)
    next(s for s in said["task_steps"] if s["id"] == shut[0])["think"] = "The open {gripper} is above the {block}."
    wrong["motion_steps"][0]["motion"] = "The open {gripper} is near the {plate}. Goal: reach it. Move forward."

    def go(name, replies):
        left, sent = list(replies), []

        class Fake:
            def chat(self, body):
                sent.append(json.dumps(body["messages"][-1]["content"]))
                return 200, dict(choices=[dict(message=dict(content=json.dumps(left.pop(0))), finish_reason="stop")], usage={}), 0.1
        monkeypatch.setattr(V, "Endpoint", Fake)
        V.cmd_label(args(tmp_path, run=name, ids="droid-0", retry_failed=False, hours=1.0, status_name=name, give_up_hours=1.0, ask="sensors", backend="elm", workers=1, min_workers=1))
        run = V.SourceRun(tmp_path, "droid", name, None, {"droid-0"})
        return sent, run, V.best_replies(run.attempts).get("droid-0")
    for name, replies, n, best in (("a", [said, good, good], 2, 1), ("b", [said, said, good], 2, 1), ("c", [said, wrong, good], 2, 0), ("d", [wrong, said, good, good], 3, 2), ("f", [good], 1, 0)):
        sent, run, a = go(name, replies)
        assert (len(sent), run.done, a["try"], a["errors"]) == (n, {"droid-0"}, best, []), name
        assert any(V.JAWS in x for x in sent) == (name != "f"), name
    assert go("g", [wrong, wrong, good])[1].failed == {"droid-0"}
