# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "orjson==3.13.0", "pytest==8.4.2"]
# ///
"""Tests for the public export of the reasoning dataset (reason_public.py).

They build a tiny fake data root: three chains (one of two episodes with a planted steering phrase,
one single validation episode, one chain whose reply failed), the detector points (one of them only
in an incremental fill part), the steering file and the episode table. No network, no models.

Run from the repo root:
  uv run stages/00-set-the-table/data/test_reason_public.py
"""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_backup  # noqa: E402
import reason_public as rp  # noqa: E402
from common import Paths  # noqa: E402

PLANTED = "Grasp the blue spoon in the basket."          # a steering label, copied by the "labeller"
ALLOWED = "Put the spoon on the towel"                    # a steering label that is also a Bridge instruction
SHORT = "Open the drawer"                                 # three words: below --min-words
SECRET = "/home/secret/run.log"                           # only in the failed chain's raw reply

# episode -> (chain, position, chain_len, length, split, traj_idx, instruction, frames)
EPISODES = {
    10: ("c000010", 0, 2, 9, "train", 100, "pick up the blue spoon", [0, 4, 8]),
    11: ("c000010", 1, 2, 5, "train", 101, "put the spoon on the towel", [0, 4]),
    20: ("c000020", 0, 1, 5, "val", 200, "open the drawer", [0, 4]),
    30: ("c000030", 0, 1, 5, "train", 300, "wipe the table", [0, 4]),
}
TASK = {10: [0, 8], 11: [0, 4], 20: [0, 4], 30: [0, 4]}
STEER = {"100": {"1": "Reach for the blue spoon", "2": PLANTED}, "101": {"1": ALLOWED},
         "200": {"1": SHORT}, "300": {"1": "Wipe the table with the cloth"},
         "999": {"1": "never used by any exported episode at all"}}


def mem(event, done, objects):
    return dict(event=event, done=done, objects=[dict(name=n, state=s) for n, s in objects])


REPLIES = [
    dict(chain_id="c000010", round=1, type="reply", model="Qwen/Qwen3.5-397B-A17B-FP8", mode="off",
         raw="{\"chain_task\": \"...\"} written on node-7 by someone", errors=[], reply=dict(
             chain_task="Take the blue spoon out of the basket and put it on the towel.",
             plan=["pick the blue spoon out of the basket", "put the spoon on the towel"],
             objects=["blue spoon", "basket", "towel"],
             episodes=[dict(episode=1, instruction_matches_video=True, task_done_at_end=True),
                       dict(episode=2, instruction_matches_video=True, task_done_at_end=False)],
             task_steps=[
                 dict(id="e1f00", effort="high", think="The {gripper} is open. Grasp the {blue spoon} in the {basket} next.",
                      subtask="reach for the spoon", memory=mem("", [False, False], [("blue spoon", "in the basket")])),
                 dict(id="e1f08", effort="low", think="The {blue spoon} is held.", subtask="lift the spoon",
                      memory=mem("Tried to grasp the blue spoon in the basket", [True, False], [("blue spoon", "held")])),
                 dict(id="e2f00", effort="high", think="The {towel} is free.", subtask="put the spoon on the towel",
                      memory=mem("Lifted the spoon", [True, False], [("blue spoon", "held")])),
                 dict(id="e2f04", effort="low", think="The spoon is down.", subtask="release the spoon",
                      memory=mem("Placed the spoon", [True, True], [("blue spoon", "on the towel")])),
             ],
             motion_steps=[
                 dict(id="e1f00", motion="Close the {gripper} on the {blue spoon}; the {towel} waits."),
                 dict(id="e1f04", motion="Lift the {blue spoon} up."),
                 dict(id="e1f08", motion="Move left toward the {towel}."),
                 dict(id="e2f00", motion="Lower the {blue spoon} onto the {towel}."),
                 dict(id="e2f04", motion="Open the {gripper} and move up."),
             ])),
    dict(chain_id="c000020", round=0, type="reply", model="Qwen/Qwen3.5-397B-A17B-FP8", mode="off", raw="{}",
         errors=[], reply=dict(
             chain_task="Open the drawer.", plan=["open the drawer"], objects=["drawer"],
             episodes=[dict(episode=1, instruction_matches_video=True, task_done_at_end=True)],
             task_steps=[
                 dict(id="e1f00", effort="high", think="Open the drawer slowly; the {drawer} is shut.",
                      subtask="open the drawer", memory=mem("", [False], [("drawer", "closed")])),
                 dict(id="e1f04", effort="low", think="The drawer is open.", subtask="done",
                      memory=mem("Opened the drawer", [True], [("drawer", "open")])),
             ],
             motion_steps=[dict(id="e1f00", motion="Pull the {drawer} toward the robot."),
                           dict(id="e1f04", motion="Move back.")])),
    dict(chain_id="c000030", round=1, type="http_error", model="Qwen/Qwen3.5-397B-A17B-FP8", mode="off",
         raw=SECRET, errors=["http 500"], reply=None),
]


def make_root(tmp: Path, replies=REPLIES) -> Paths:
    paths = Paths(tmp)
    out = tmp / "derived" / "reason"
    run = out / "label-off"
    run.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([dict(chain_id=c, position=p, episode_index=e, chain_len=n)
                                         for e, (c, p, n, *_) in EPISODES.items()]), out / "chains.parquet")
    kf = []
    for e, (c, p, n, L, split, traj, instr, frames) in EPISODES.items():
        for j in frames:
            kf.append(dict(chain_id=c, position=p, chain_len=n, episode_index=e, frame=j, length=L,
                           step_id=f"e{p + 1}f{j:02d}", is_task=j in TASK[e], is_motion=True,
                           image_tar="datasets/bridge_jpeg/frames/chunk-000.tar", image_offset=1000 * e + j,
                           image_size=900, instruction=instr, ecot_plan="secret ecot plan",
                           ecot_subtask="ecot subtask hint", ecot_move="move hint", ecot_primitive="move up",
                           ecot_primitives_ahead=["move up", "move left"],
                           steer_subtask=STEER[str(traj)].get(str(j + 1), "").lower().rstrip("."),
                           gripper=[500, 500], gripper_path=[], gripper_open=True, gripper_command_open=True,
                           ecot_boxes="[]", episode_names=[]))
    pq.write_table(pa.Table.from_pylist(kf), out / "keyframes.parquet")
    point = lambda e, f, n, p, s: dict(chain_id="x", episode_index=e, frame=f, name=n, point=p, source=s)
    pq.write_table(pa.Table.from_pylist([point(10, 0, "blue spoon", [412, 388], "ecot_verified"),
                                         point(10, 0, "basket", [301, 402], "owlv2")]), out / "detect_hints.parquet")
    (out / "detect_fill").mkdir()
    pq.write_table(pa.Table.from_pylist([point(10, 0, "towel", [700, 600], "owlv2")]),
                   out / "detect_fill" / "part-0000.parquet")
    with open(run / "replies.jsonl", "w") as f:
        for r in replies:
            f.write(json.dumps(r) + "\n")
    (run / "expect.json").write_text(json.dumps({c: {} for c in ("c000010", "c000020", "c000030")}))
    (run / "status.json").write_text(json.dumps(dict(host="node-7", user="someone", eta_hours=3)))
    paths.raw_steering.mkdir(parents=True)
    (paths.raw_steering / "step_to_subtask_dict.json").write_text(json.dumps(STEER))
    paths.store_meta.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([dict(episode_index=e, split=v[4], traj_idx=v[5]) for e, v in EPISODES.items()]),
                   paths.store_meta / "episode_table.parquet")
    return paths


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.delenv("OPI_LEAK_PATTERNS", raising=False)
    return make_root(tmp_path)


def read_export(dst: Path):
    files = sorted((dst / "data").glob("*.parquet"))
    return files, pa.concat_tables([pq.read_table(f) for f in files]).to_pylist()


def all_text(rows) -> str:
    return json.dumps(rows, default=str).lower()


def test_redact(root):
    dst = root.root / "derived" / "reason_public"
    stats = rp.build_export(root, "off", dst, min_words=4)   # the fixtures use short steering phrases
    files, rows = read_export(dst)

    # Only the public columns, and only the chains with a valid reply.
    assert pq.read_schema(files[0]).names == rp.COLUMNS.names
    for col in rp.DROPPED + ["raw", "errors", "ecot_plan", "ecot_move", "ecot_boxes", "length"]:
        assert col not in rp.COLUMNS.names
    assert {r["chain_id"] for r in rows} == {"c000010", "c000020"}
    assert [f.name for f in files] == ["train-00000-of-00001.parquet", "validation-00000-of-00001.parquet"]
    assert {r["split"] for r in rows if r["chain_id"] == "c000020"} == {"validation"}
    text = all_text(rows) + (dst / "stats.json").read_text().lower() + (dst / "README.md").read_text().lower()
    for gone in (SECRET, "node-7", "someone", "ecot subtask hint", "secret ecot plan", "reach for the blue spoon",
                 "tried to grasp the blue spoon in the basket", "grasp the blue spoon in the basket"):
        assert gone.lower() not in text, gone

    # The planted phrase is redacted in every field it reached, and the rows stay.
    by = {(r["chain_id"], r["step_id"]): r for r in rows}
    first = by[("c000010", "e1f00")]
    assert first["think"] == "The gripper (500, 500) is open. [redacted] next."
    assert first["think_raw"] == "The {gripper} is open. [redacted] next."
    assert "towel (700, 600)" in first["motion"]                  # a point from an incremental fill part
    second = by[("c000010", "e1f08")]
    assert "[redacted]" in second["memory_out"] and json.loads(second["memory_json"])["event"] == "Tried to [redacted]"
    assert "[redacted]" in by[("c000010", "e2f00")]["memory_in"]
    # A steering label that is also the chain's Bridge instruction is allowed and kept.
    assert by[("c000010", "e2f00")]["subtask"] == "put the spoon on the towel"
    # A three-word steering label is not checked.
    assert by[("c000020", "e1f00")]["think"].startswith("Open the drawer slowly")

    sc = stats["steering_check"]
    assert sc["matches_by_field"] == dict(think=1, think_raw=1, memory_out=1, memory_json=1, memory_in=1)
    assert sc["matches_found"] == 5 and sc["rows_with_match"] == 3 and sc["chains_with_match"] == 1
    assert sc["distinct_phrases_matched"] == 1 and sc["allowed_matches_inside_bridge_instruction"] > 0
    assert sc["handled"] == dict(action="redact", phrases_redacted=5, rows_changed=3, chains_changed=1)
    assert stats["rows"] == len(rows) == 7 and stats["task_rows"] == 6
    assert stats["rows_by_split"] == dict(train=5, validation=2)
    assert stats["chains"] == 2 and stats["episodes"] == 3
    assert stats["chains_total"] == 3 and stats["chains_labelled"] == 2 and stats["chains_without_valid_reply"] == 1
    assert stats["chains_by_length"] == {"1": 1, "2": 1}
    assert stats["leak_scan"] == dict(files=4, hits=0, status="clean")
    assert json.loads((dst / "stats.json").read_text()) == stats

    card = (dst / "README.md").read_text()
    assert "@@" not in card and "—" not in card
    assert "| Chains labelled (valid reply) | 2 of 3 |" in card and "| Keyframes (rows) | 7, of which 6" in card
    assert "path: data/validation-*.parquet" in card
    # The matched phrases go to a private report in the run folder only.
    rep = json.loads((root.root / "derived" / "reason" / "label-off" / "public_matches.json").read_text())
    assert rep["matched"] == [["grasp the blue spoon in the basket", 5]]


def test_clean_export(root, tmp_path):
    """The public copy: no raw column and no early end, the same rows; hf_backup refuses the raw export and takes the copy."""
    raw, dst = tmp_path / "raw", tmp_path / "clean"
    rp.build_export(root, "off", raw, scan=False)
    stats = rp.clean_export(raw, dst)
    rows, was = ([r for f in stats["shards"] for r in pq.read_table(d / f).to_pylist()] for d in (dst, raw))
    key = lambda r: (r["chain_id"], r["episode_index"], r["frame"])
    assert [key(r) for r in rows] == [key(r) for r in was if r["instruction_matches_video"] is not False] and stats["rows"] == len(rows)
    assert {r["chain_len"] for r in rows} == {1} and all(r["memory_out"].count("\n[") == 1 for r in rows if r["is_task"])
    assert not {"think_raw", "motion_raw", "memory_json", "raw_reply"} & set(rows[0]) and stats["columns"] == list(rows[0])
    assert hf_backup.early_ends(raw, stats["shards"]) == ["data"] and hf_backup.early_ends(dst, stats["shards"]) == []
    card = (dst / "README.md").read_text()
    assert "only at the final step of successful episodes" in " ".join(card.split()) and "think_raw" not in card


def test_drop(root):
    dst = root.root / "derived" / "reason_public"
    stats = rp.build_export(root, "off", dst, on_match="drop", min_words=4)
    _, rows = read_export(dst)
    assert {r["chain_id"] for r in rows} == {"c000020"}
    assert stats["steering_check"]["handled"] == dict(action="drop", chains_dropped=1, rows_dropped=5)
    assert stats["rows"] == 2 and stats["chains"] == 1
    assert "[redacted]" not in all_text(rows)


def test_leak_scan_stops(tmp_path, monkeypatch):
    monkeypatch.delenv("OPI_LEAK_PATTERNS", raising=False)
    replies = json.loads(json.dumps(REPLIES))
    replies[1]["reply"]["motion_steps"][1]["motion"] = "Move back to /home/someone now."
    paths = make_root(tmp_path, replies)
    stats = rp.build_export(paths, "off", tmp_path / "derived" / "reason_public")
    assert stats["leak_scan"]["status"] == "MATCHED" and stats["leak_scan"]["hits"] >= 1


def test_matcher_and_redact():
    m = rp.Matcher(["Grasp the blue spoon.", "move the arm to the left side", "too short here"], 4)
    assert m.n == 2
    assert m.find("too short here") == ()
    t = "Then move the {arm} to the left side (120, 340), and stop."
    hits = m.find(t)
    assert [h[2] for h in hits] == ["move the arm to the left side"]
    assert rp.redact(t, [h[:2] for h in hits]) == "Then [redacted], and stop."
    assert rp.redact("GRASP THE {blue spoon}!", [h[:2] for h in m.find("GRASP THE {blue spoon}!")]) == "[redacted]!"


def test_backup_set():
    s = hf_backup.BY_NAME["reasoning-public"]
    assert not s.private and s.repo.endswith("/open-pi-bridge-reasoning") and s.base == "derived/reason_public"
    assert not s.own_card
    r = hf_backup.BY_NAME["reasoning"]
    assert r.private and r.repo.endswith("/open-pi-reasoning") and r.parts[0].path == "derived/reason"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
