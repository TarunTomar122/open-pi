"""Tests of record_fixes.py, grip_camera.py and the loader's use of them. No network, no GPU; the command is in test_reason_v2.py."""
from __future__ import annotations

import ast
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grip_camera as K  # noqa: E402
import grip_frozen as G  # noqa: E402
import record_fixes as F  # noqa: E402

STAGE2 = Path(__file__).resolve().parents[2] / "02-base-vla"


# ---------------------------------------------------------------- the cameras

def camera(at=(0.25, 0.0, 0.9), look=(0.3, 0.05, 0.0), f=3.0):
    """A real pinhole camera above the table, as a function from positions to points."""
    at, look = np.array(at), np.array(look)
    z = (look - at) / np.linalg.norm(look - at)
    x = np.cross(z, [1.0, 0, 0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])

    def see(X):
        c = (X - at) @ R.T
        return c[:, :2] / c[:, 2:] * f * 500 + 500
    return see


def path(g, n=8):
    return np.array([0.3, 0, 0.1]) + np.cumsum(g.normal(0, 0.03, (n, 3)), 0)


def test_fit():
    g, see = np.random.default_rng(0), camera()
    X = np.concatenate([path(g) for _ in range(5)])
    cam = K.fit(X, see(X))
    Y = path(g)
    assert np.abs(K.project(cam, Y) - see(Y)).max() < 25                # a new episode, seen through the camera of five others
    assert K.moves(cam, X) > K.MOVES
    still = K.fit(X, np.full((len(X), 2), (90.0, 930.0)) + g.normal(0, 4, (len(X), 2)))
    assert K.moves(still, X) < 3 < K.MOVES


def folder(g, see, n, bad=0, tool=0):
    """n episodes of one scene; the last `bad` ones have the points of another camera, and `tool` more the ones of a still thing."""
    other, job = camera(at=(0.5, 0.3, 0.8), look=(0.1, -0.2, 0)), []
    for e in range(n + tool):
        X = path(g)
        U = see(X) if e < n - bad else other(X) if e < n else np.full((8, 2), (90.0, 930.0)) + g.normal(0, 3, (8, 2))
        job.append((e, X, U + g.normal(0, 3, (8, 2))))
    return job


def test_cameras_of_a_folder():
    g = np.random.default_rng(1)
    found = K.cameras(folder(g, camera(), 14, bad=2, tool=6))
    assert len(found) == 1 and sorted(found[0][1]) == list(range(12))       # not the two odd ones, and no camera for the tool


def test_same_view_and_verdict():
    g, see = np.random.default_rng(2), camera()
    room, other_room = g.integers(0, 255, (2, 48, 48))
    I = np.stack([np.clip(r + g.normal(0, 20, (48, 48)), 0, 255) for r in (room, room, room, other_room)]).astype(np.uint8)
    f = K.features(I)
    assert np.allclose(np.linalg.norm(f, axis=1), 1, atol=1e-5) and (f[0] @ f[1:3].T > 0.6).all() and f[0] @ f[3] < 0.2
    near = K.views(f[0] @ f.T, np.array([7, 7, 8, 9]), np.array([True, False, False, False]))
    assert [c for _, c in near] == [7, 8, 9] and near[0][0] > 0.6             # never the episode itself; a camera once

    X = np.concatenate([path(g) for _ in range(6)])
    cam, far = K.fit(X, see(X)), K.fit(X, see(X) - 300)
    Y = path(g)
    U = see(Y).copy()
    U[3] += 250
    wrong = lambda near, cams, U=U: np.flatnonzero(K.wrong(U, Y, near, cams)).tolist()
    assert wrong([(0.8, 0), (0.7, 1)], [cam, cam]) == [3]
    assert wrong([(0.8, 0), (0.4, 1)], [cam, cam]) == []                      # only one camera that shows the same view: not judged
    assert wrong([(0.8, 0), (0.7, 1)], [far, cam]) == [3]                     # a wrong camera cannot condemn the others alone
    C = np.full((8, 2), (100.0, 900.0))                                       # in the corner: a lower bar, and one of three may agree
    there = K.fit(X, np.full((len(X), 2), (100.0, 900.0)))
    assert wrong([(0.4, 0), (0.35, 1)], [cam, cam], C) == list(range(8))
    assert wrong([(0.4, 0), (0.35, 1), (0.32, 2)], [cam, cam, there], C) == list(range(8))
    assert wrong([(0.4, 0), (0.35, 1)], [cam, there], C) == []


def test_spans():
    assert K.spans(np.array([0, 2, 4, 6, 9]), np.array([1, 1, 0, 0, 1], bool)) == [(0, 2), (9, 9)]
    assert K.spans(np.array([3]), np.array([False])) == []


def test_camera_list():
    rows = list(csv.DictReader(open(K.LIST)))
    bad = G.read_list(K.LIST)
    assert len(rows) == 7212 and len(bad) == 5704 and all(0 <= int(r["first"]) <= int(r["last"]) for r in rows)
    # seen before with the gripper really in the corner, or really still (test_grip_frozen.py), in the frames that were seen
    assert not {19257, 5110, 5845, 33594, 53056, 14145, 24638, 46153, 23047, 48038, 51552, 42355, 33572} & set(bad)
    # 26 December: on a toy, a drawer, a bottle, the power tool
    assert {28506, 9552, 24177, 7724, 32812, 35966, 6967} <= set(bad)


def test_reasoning_loses_the_listed_points(tmp_path, monkeypatch):
    """A listed gripper point goes from the text, and the object's point is no longer judged by it."""
    import collections
    import json
    import reason_ends as RE
    from reason_more import clean_rows

    def row(frame, gripper, motion, e=3):
        said = [["spoon", [578, 586]]] + ([["gripper", gripper]] if "gripper (" in motion else [])
        return dict(episode_index=e, frame=frame, is_task=False, think=None, subtask=None, memory_in=None, memory_out=None, motion=motion, gripper=gripper, points=json.dumps(dict(think=[], motion=said)))
    rows = [row(4, [90, 930], "The spoon (578, 586) is held in the closed gripper (90, 930). Goal: lift it."),
            row(9, [560, 560], "The spoon (578, 586) is held in the closed gripper (560, 560). Goal: lift it."), row(4, [90, 930], "The spoon (578, 586) is held. Goal: lift it.", e=4)]
    n = collections.Counter()
    out = RE.clear_points(rows, n, {3: [(2, 5)]})
    assert out[0]["motion"] == "The spoon (578, 586) is held in the closed gripper. Goal: lift it." and out[1] == rows[1]
    assert json.loads(out[0]["points"])["motion"] == [["spoon", [578, 586]], ["gripper", None]]
    assert n["points taken out: listed"] == 1 and "spoon (" not in out[2]["motion"]                 # not listed: the two disagree, as before
    assert RE.clear_points(rows)[0]["motion"].startswith("The spoon is held in the closed gripper.")
    monkeypatch.setattr(RE, "bridge_grip", lambda: {3: [(2, 5)]})
    for name, more in (("bridge", {}), ("other", dict(source="so100_v1"))):                         # a v2 set's episode 3 is another one
        pq.write_table(pa.Table.from_pylist([dict(r, **more) for r in rows[:2]]), tmp_path / f"{name}.parquet")
        c, m, whole = collections.Counter(), collections.Counter(), [dict(r, **more) for r in rows[:2]]
        v2 = RE.load_clean(tmp_path / f"{name}.parquet", list(whole[0]), count=c, grip=True)
        assert c["points taken out: listed"] == (name == "bridge")
        assert clean_rows(whole, m) == v2 and m == c and clean_rows(v2) == v2                        # the public copy is cleaned the same way, once
        assert name == "other" or v2[0]["motion"] == out[0]["motion"] and v2[1] == whole[1]
        c.clear()
        RE.load_clean(tmp_path / f"{name}.parquet", list(whole[0]), count=c)                         # v1's loader does not ask
        assert c["points taken out: listed"] == 0
    assert clean_rows([]) == []


def test_both_lists_reach_the_reasoning():
    import reason_ends as RE
    off = RE.bridge_grip()
    assert set(off) == set(G.read_list()) | set(G.read_list(K.LIST)) and off[199][0] == (0, 20)
    sys.path.insert(0, str(STAGE2.parent / "06-v2-data"))
    import mix_cache
    assert "00-set-the-table/data/*.csv" in mix_cache.CODE                 # a new list makes a new cache


# ---------------------------------------------------------------- the records

def record(i, q, a="x", source="bridge", offset=0, split="train", tar="a.tar", group="A"):
    task = i.split("/")[1] if source == "bridge" else "vqa"
    return dict(id=i, source=source, group=group, task=task, split=split, turns=[dict(q=x, a=y) for x, y in ([(q, a)] if isinstance(q, str) else q)],
                image_tar=tar, image_offset=offset, image_size=1)


BOX, OBJ = "Where is the {}? Answer with a box.", "What objects are in the scene?"
MOVE = "How will the robot move in the next 0.6 seconds? Answer with a move."
ROWS = [
    ("", record("bridge-train/box/000001-004", BOX.format("red cup"), "[1, 2, 3, 4]", offset=4)),
    ("", record("bridge-big-train/left_right/000001-006", "In the image, is the pot to the left or to the right of the green spoon? Answer with left or right.", "left", offset=6)),
    ("", record("bridge-big-train/objects/000001-004", OBJ, "red cup, pot", offset=4)),
    ("objects", record("bridge-big-train/objects/000001-008", OBJ, "red cup", offset=8)),
    ("objects", record("bridge-big-train/objects/000001-010", OBJ, "red cup, unicorn", offset=10)),
    ("objects", record("bridge-big-train/objects/000002-004", OBJ, "red cup, pot", offset=20)),          # another episode's boxes prove nothing
    ("repeat", record("bridge-train/box/000003-002", BOX.format("pot"), "[1, 1, 9, 9]", offset=30)),
    ("", record("bridge-big-train/box/000003-002-pot", BOX.format("pot"), "[1, 1, 9, 9]", offset=30)),
    ("", record("bridge-big-train/box/000003-002-lid", BOX.format("lid"), "[1, 1, 9, 9]", offset=30)),
    ("", record("bridge-big-train/box/000003-002-pot", BOX.format("pot"), "[1, 1, 9, 9]", offset=30, tar="b.tar")),
    ("camera", record("bridge-train/point/000007-012", "Where is the gripper? Answer with a point.", "(1, 2)", offset=40)),
    ("camera", record("bridge-big-train/point_1s/000007-007", "Where will the gripper be in 1 second? Answer with a point.", "(1, 2)", offset=41)),
    ("", record("bridge-train/point/000007-009", "Where is the gripper? Answer with a point.", "(1, 2)", offset=42)),
    ("stop", record("bridge-big-train/move/000008-004", MOVE, "stop", offset=50)),
    ("", record("bridge-big-train/move/000008-006", MOVE, "stop", offset=51)),
    ("", record("bridge-big-train/move/000008-004", MOVE, "move down", offset=52)),
    ("", record("v7w/1", [("Question: who?\nA. x", "Answer: A"), ("Question: Question: why?", "B")], source="visual7w", group="D")),
    ("", record("aok/1", "Why? 'Answer: answer'", "Answer: x.\nRationale: y.", source="aokvqa", group="D")),
]


def table(rows):
    return pa.Table.from_pylist(rows, schema=pa.schema([("id", pa.string()), ("source", pa.string()), ("group", pa.string()), ("task", pa.string()), ("split", pa.string()),
                                                        ("turns", pa.list_(pa.struct([("q", pa.string()), ("a", pa.string())]))), ("image_tar", pa.string()),
                                                        ("image_offset", pa.int64()), ("image_size", pa.int32())]))


def lists(tmp_path, monkeypatch):
    (tmp_path / "camera.csv").write_text("episode,first,last\n7,11,20\n")
    (tmp_path / "rest.csv").write_text("episode,frame\n8,6\n")
    monkeypatch.setattr(F, "CAMERA", tmp_path / "camera.csv")
    monkeypatch.setattr(F, "read_rest", lambda path=tmp_path / "rest.csv", read=F.read_rest: read(path))


def test_repair(tmp_path, monkeypatch):
    lists(tmp_path, monkeypatch)
    t = table([r for _, r in ROWS])
    out, n = F.repair(t)
    assert out["image_offset"].to_pylist() == [r["image_offset"] for why, r in ROWS if not why]         # in the same order
    assert n == dict(objects=3, repeat=1, camera=2, stop=1, prefix=3)
    assert out.schema == t.schema
    turns = dict(zip(out["id"].to_pylist(), out["turns"].to_pylist()))
    assert turns["v7w/1"] == [dict(q="who?\nA. x", a="A"), dict(q="Question: why?", a="B")]              # once off the front, no more
    assert turns["aok/1"] == [dict(q="Why? 'Answer: answer'", a="x.\nRationale: y.")]                     # the Prompter's own "Answer: " gives the form it asks for
    again, m = F.repair(out.slice(0, len(out) - 2))
    assert again.equals(out.slice(0, len(out) - 2)) and not m                                            # nothing left to do
    assert F.repair(table([ROWS[-1][1]]))[1] == {"prefix": 1}                                                       # no Bridge records at all
    made_up = table([dict(record("bridge-train/objects/1", OBJ, "cup"), id=f"smoke-{i}", task=t, image_offset=i) for i, t in enumerate(("objects", "move", "box"))])
    assert F.repair(made_up)[0].equals(made_up)                                                          # smoke_data.py's ids name no frame


def test_a_repeat_of_a_faulty_record_stays(tmp_path, monkeypatch):
    """Of two records with one question, the later goes when its answer is faulty; then the earlier one is no repeat."""
    lists(tmp_path, monkeypatch)
    rows = [ROWS[0][1], ROWS[1][1], record("bridge-train/objects/000001-004", OBJ, "pot, red cup", offset=4), record("bridge-big-train/objects/000001-004", OBJ, "pot", offset=4)]
    out, n = F.repair(table(rows))
    assert out["id"].to_pylist() == [r["id"] for r in rows[:3]] and n == dict(objects=1)


def test_stories():
    good = [("Locate the red shirt at center in the image. Answer with a point.", "(520, 775)"), ("Can you confirm if a is left of b? (A) yes (B) no", "(A) Yes."),
            ("What do you see at coordinate (169, 298)?", "green tree at left"), ("Is point (332, 375) farther from viewer?", "No."),
            ("You are a hiker. Which is further left, a or b?", "a is to the left of b."), ("You have a cake 12 inches wide. Does it fit on the table?", "Yes.")]     # stories without a point
    bad = [("You are a hiker. Which is closer, point (704, 39) or point (386, 525)?", "Point (704, 39)."), ("Where is the shirt at left?", "At point 0.602 on the x axis and 0.130 on the y axis."),
           ("If the frame is centred on your side, where is it?", "At (1, 20), to the left."), ("Give the 2D coordinates of a, with the origin at the bottom left corner.", "(510, 870)")]
    blank = [("Where is the tree?", "The tree is located at point coordinates, so look left."), ("Where is a?", "It is at Point coordinates of (3, 40).")]
    rows = [record("r/0", [good[0], bad[0]], source="refspatial2d", group="C"), record("r/1", [bad[1], good[1], bad[2]], source="refspatial2d", group="C"),
            record("r/2", [bad[3]], source="refspatial2d", group="C"), record("r/3", good[2:4], source="refspatial2d", group="C"), record("r/4", [good[4], bad[0], good[5]], source="refspatial2d", group="C"),
            record("r/5", [blank[0], good[0], blank[1]], source="refspatial2d", group="C"), record("v/0", [bad[0], blank[0]], source="vqav2", group="D")]
    out, n = F.repair(table(rows))
    got = {i: [(x["q"], x["a"]) for x in t] for i, t in zip(out["id"].to_pylist(), out["turns"].to_pylist())}
    assert got == {"r/0": good[:1], "r/1": good[1:2], "r/3": good[2:4], "r/4": good[4:], "r/5": good[:1], "v/0": [bad[0], blank[0]]} and n == {"story": 7, "no turn left": 1}
    out, n = F.repair(table(rows).slice(3))                              # a slice, as a filter leaves it
    assert len(out) == 4 and n == {"story": 3}


def test_rests():
    S = np.zeros((10, 8))
    assert F.rests(S, 0)
    S[3:, 0] = 0.02                                                      # 2 cm: under ECoT's 3, and no stop
    assert not F.rests(S, 0) and F.rests(S, 3)
    S = np.zeros((10, 8))
    S[2, 1] = 0.02                                                       # there and back
    assert not F.rests(S, 0)
    S = np.zeros((10, 8))
    S[:, 5] = np.pi - 0.01
    S[2:, 5] = -np.pi + 0.01                                             # across the half turn: 0.02 rad
    assert F.rests(S, 0)
    S[2:, 5] = -np.pi + 0.1
    assert not F.rests(S, 0)


def test_rest_list():
    rest = F.read_rest()
    assert len(rest) == 1633 and all(j >= 0 for _, j in rest)


def test_named():
    assert F.named("box", BOX.format("red cup")) == ["red cup"]
    assert F.named("closer", "In the image, which is closer to the gripper, the pot or the green cloth? Answer with its name.") == ["pot", "green cloth"]
    assert F.named("left_right", "In the image, is the cup to the left or to the right of the pot? Answer with left or right.") == ["cup", "pot"]


# ---------------------------------------------------------------- the loader

def test_loader(tmp_path, monkeypatch, capsys):
    import imagetext_loader as L
    lists(tmp_path, monkeypatch)
    rows = [r for _, r in ROWS] + [record("bridge-heldout/objects/000001-008", OBJ, "red cup", split="heldout")]
    d = tmp_path / "derived" / "imagetext"
    d.mkdir(parents=True)
    pq.write_table(table(rows), d / "index.parquet")
    r = L.ImageTextRecords("train", root=tmp_path, fixes=True)
    assert len(r) == len(r.turns) == sum(not why for why, _ in ROWS) and r.n_fixed["objects"] == 3 and "objects 3" in capsys.readouterr().out
    v1 = L.ImageTextRecords("train", root=tmp_path)                       # v1 keeps every record as it is
    assert v1.turns.to_pylist() == [x["turns"] for _, x in ROWS] and v1.n_fixed == {} and not capsys.readouterr().out
    h = L.ImageTextRecords("heldout", root=tmp_path, fixes=True)
    assert len(h) == 1 and h.n_fixed == {}


def test_only_v2_asks_for_them():
    calls = [n for n in ast.walk(ast.parse((STAGE2 / "train.py").read_text())) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "ImageTextRecords"]
    train = [ast.unparse(n) for n in calls if n.args[0].value == "train"]
    assert len(train) == 2 and all("fixes=a.recipe == 'v2'" in x for x in train), train
    assert not [x for n in calls if n.args[0].value != "train" and "fixes" in (x := ast.unparse(n))]


def test_the_modal_image_has_what_they_read(tmp_path):
    tree = ast.parse((STAGE2 / "modal" / "v2_imagetext_pool.py").read_text())
    for f in next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "FILES"):
        shutil.copy(Path(__file__).with_name(f), tmp_path / f)
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import imagetext_loader, record_fixes as F, grip_frozen as G; "
            "print(F.__file__, len(G.read_list(F.CAMERA)), len(F.read_rest()))")
    p = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path)], capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0 and p.stdout.split() == [str(tmp_path / "record_fixes.py"), "5704", "1633"], p.stderr
