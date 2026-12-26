"""Tests of turn_fixes.py and of the loader's use of it. No network, no GPU; the command is in test_reason_v2.py."""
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
import turn_fixes as T  # noqa: E402

STAGE2 = Path(__file__).resolve().parents[2] / "02-base-vla"
BOX = "Where is the {}? Answer with a box."


def listed():
    with open(T.BOXES, newline="") as f:
        return next(csv.DictReader(f))


def records():
    """(id, source, group, task, split, turns, the turns v2 trains on: None = the record leaves)."""
    b = listed()
    box, ok = (BOX.format(b["object"]), b["answer"]), (BOX.format("mug"), "[10, 20, 60, 80]")
    lr = "In the image, is the {} to the left or to the right of the {}?"
    close = "In the image, which is closer to the gripper, the {} or the {}?"
    two = "Point to the cup.Point to the cup in the image."
    return [
        (b["record"], "libero", "F", "box", "train", [box, ok], [ok]),
        (b["record"] + "-x", "libero", "F", "box", "train", [box], [box]),                      # the list names a record
        ("bridge-train/left_right/000001-000", "bridge", "A", "left_right", "train", [(lr.format("green cube", "cube"), "left")], None),
        ("bridge-train/left_right/000002-000", "bridge", "A", "left_right", "train", [(lr.format("green cube", "red cube"), "left")], [(lr.format("green cube", "red cube"), "left")]),
        ("bridge-train/closer/000003-000", "bridge", "A", "closer", "train", [(close.format("pot", "silver pot"), "pot"), (close.format("pot", "spoon"), "pot")], [(close.format("pot", "spoon"), "pot")]),
        ("bridge-train/objects/000004-000", "bridge", "A", "objects", "train", [(T.Q_ALL, "pot, spoon")], [(T.Q_SOME, "pot, spoon")]),
        ("vqav2/1", "vqav2", "D", "vqa", "train", [(T.Q_ALL, "a cup"), (two, "(1, 2)")], [(T.Q_ALL, "a cup"), (two, "(1, 2)")]),        # another source
        ("rs/1", "refspatial", "F", "point", "train", [("Point to several spots on the table.", "(1, 2)"), ("Point to several spots on the table.", "(1, 2), (3, 4)")],
         [("Point to a spot on the table.", "(1, 2)"), ("Point to several spots on the table.", "(1, 2), (3, 4)")]),
        ("rs2/1", "refspatial2d", "F", "point", "train", [(two, "(500, 500)"), ("Point to the cup at upper left.", "(900, 100)")], [("Point to the cup in the image.", "(500, 500)")]),
        ("bridge-heldout/objects/1", "bridge", "A", "objects", "heldout", [(T.Q_ALL, "pot")], [(T.Q_ALL, "pot")]),
    ]


def write(tmp_path):
    rec = records()
    t = pa.table(dict(id=[r[0] for r in rec], source=[r[1] for r in rec], group=[r[2] for r in rec], task=[r[3] for r in rec], split=[r[4] for r in rec],
                      turns=[[dict(q=q, a=a) for q, a in r[5]] for r in rec], image_tar=["a.tar"] * len(rec), image_offset=list(range(len(rec))), image_size=[1] * len(rec)))
    d = tmp_path / "derived" / "imagetext"
    d.mkdir(parents=True)
    pq.write_table(t, d / "index.parquet")
    return rec


def pairs(r):
    return [[(x["q"], x["a"]) for x in ts] for ts in r.turns.to_pylist()]


def test_loader(tmp_path, capsys):
    """Every rule, on records of the real layout; the kept records keep their pictures; v1 and the held-out records are as they were."""
    import imagetext_loader as L
    rec = write(tmp_path)
    train = [(k, r) for k, r in enumerate(rec) if r[4] == "train"]
    v2 = L.ImageTextRecords("train", root=tmp_path, frozen_grip=True)
    want = [(k, r) for k, r in train if r[6] is not None]
    assert v2.ids.to_pylist() == [r[0] for _, r in want] and v2.offset.tolist() == [k for k, _ in want]
    for got, (_, r) in zip(pairs(v2), want):
        assert got == r[6], r[0]
    assert v2.source.tolist() == [r[1] for _, r in want] and v2.task.tolist() == [r[3] for _, r in want] and v2.group.tolist() == [r[2] for _, r in want]
    assert len(v2) == len(v2.turns) == len(v2.tar_code) == len(v2.size)
    assert v2.n_turn_fixes == {"box": 1, "side": 1, "glued": 1, "plural": 1, "pair": 2, "list": 1, "records left without a turn": 1}
    assert capsys.readouterr().out
    v1 = L.ImageTextRecords("train", root=tmp_path)
    assert v1.ids.to_pylist() == [r[0] for _, r in train] and pairs(v1) == [r[5] for _, r in train] and v1.n_turn_fixes == {}
    h = L.ImageTextRecords("heldout", root=tmp_path, frozen_grip=True)
    assert pairs(h) == [r[5] for r in rec if r[4] == "heldout"] and h.n_turn_fixes == {}


def test_twice_is_once(tmp_path):
    """What the rules leave, they leave alone."""
    rec = [r for r in write(tmp_path) if r[4] == "train"]
    col = lambda k: np.array([r[k] for r in rec])
    turns = pa.array([[dict(q=q, a=a) for q, a in r[5]] for r in rec], pa.list_(pa.struct([("q", pa.string()), ("a", pa.string())])))
    ids = pa.array([r[0] for r in rec])
    keep, once, n = T.repair(ids, col(1), col(3), turns)
    assert n and once.type == turns.type
    again, same, m = T.repair(ids.filter(pa.array(keep)), col(1)[keep], col(3)[keep], once)
    assert again.all() and same.equals(once) and m == {}
    # a slice, whose offsets do not start at 0, gives the same
    k2, part, _ = T.repair(ids.slice(3), col(1)[3:], col(3)[3:], turns.slice(3))
    assert k2.tolist() == keep[3:].tolist() and part.to_pylist() == once.to_pylist()[int(keep[:3].sum()):]


def test_one_point():
    f = lambda q, a="(1, 2)": T.one_point(q, a)
    assert f("Identify several points on the shelf.") == "Identify a point on the shelf."
    assert f("Find some areas left of the cup.") == "Find an area left of the cup." and f("Mark a few locations.") == "Mark a location."
    assert f("Find some cups at one spot.") == "Find some cups at one spot."
    assert f("Identify several points.", "(1, 2), (3, 4)") == "Identify several points."


def test_unglue():
    assert T.unglue("Point to the cup.Point to the red cup.") == "Point to the red cup."
    assert T.unglue("Where is the cup? Please provide its 2D coordinates.Locate the cup.") == "Locate the cup."
    for q in ("Point to the cup.", "Point to the cup. Point to the plate.", "Point to the no.5 cup."):
        assert T.unglue(q) == q


def test_wrong_side():
    w = T.wrong_side
    assert w("the cup at left", "(900, 500)") and w("the cup at right", "(100, 500)") and w("the cup at upper left", "(100, 800)") and w("the cup at lower right", "(900, 100)")
    assert not w("the cup at upper left", "(100, 100)") and not w("the cup at lower right", "(900, 900)")
    assert not w("the cup at left", "(500, 500)") and not w("the cup at left", "(900, 1), (1, 1)") and not w("the cup at left of (3, 4)", "(900, 1)") and not w("the cup", "(900, 1)")


def test_one_in_the_other():
    lr = "In the image, is the {} to the left or to the right of the {}?".format
    assert T.one_in_the_other(lr("cube", "green cube")) and T.one_in_the_other(lr("green cube", "cube"))
    assert not T.one_in_the_other(lr("red cube", "green cube")) and not T.one_in_the_other("Is the cube left of the cube?")


def test_boxes():
    """The rule on made-up scenes, and the list in the repo."""
    q, a = [BOX.format("mug")] * 7, ["[0, 0, 100, 100]"] * 6 + ["[0, 0, 100, 160]"]
    assert T.stretched(["s"] * 7, q, a).tolist() == [False] * 6 + [True]
    assert not T.stretched(["s"] * 7, q, ["[0, 0, 100, 100]"] * 6 + ["[0, 0, 100, 140]"]).any()
    assert not T.stretched(["s"] * 3 + ["t"] * 4, q, a).any()                         # too few in one scene to tell
    got = T.read_boxes()
    assert len(got) == 1438 and len({r for r, _, _ in got}) == 1314 and all(T._FOUR.fullmatch(x[2]) for x in got)


def image_files() -> tuple[str, ...]:
    """What the pool app copies into its image: FILES, and what is added to it."""
    out: tuple[str, ...] = ()
    for n in ast.parse((STAGE2 / "modal" / "v2_imagetext_pool.py").read_text()).body:
        t = getattr(n, "target", None) or (getattr(n, "targets", None) or [None])[0]
        if getattr(t, "id", "") == "FILES":
            out = (*out, *ast.literal_eval(n.value)) if isinstance(n, ast.AugAssign) else tuple(ast.literal_eval(n.value))
        elif isinstance(n, ast.For) and getattr(n.iter, "id", "") == "FILES":
            return out                                    # what comes after the loop would not be copied
    raise AssertionError("the app does not loop over FILES")


def test_the_modal_image_has_what_the_loader_needs(tmp_path):
    """With the image's files alone the loader builds v2's training records, repairs included."""
    code, root = tmp_path / "code", tmp_path / "root"
    code.mkdir()
    write(root)
    files = image_files()
    assert {"turn_fixes.py", "libero_boxes.csv"} <= set(files) and len(files) == len(set(files))
    for f in files:
        shutil.copy(Path(__file__).with_name(f), code / f)
    run = ("import sys; sys.path.insert(0, sys.argv[1]); import imagetext_loader as L, turn_fixes as T; r = L.ImageTextRecords('train', root=sys.argv[2], frozen_grip=True); "
           "print(T.__file__); print(len(T.read_boxes()), sum(r.n_turn_fixes.values()))")
    p = subprocess.run([sys.executable, "-I", "-c", run, str(code), str(root)], capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert str(code) in p.stdout and p.stdout.split()[-2:] == ["1438", "8"], p.stdout
