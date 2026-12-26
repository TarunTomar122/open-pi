"""Tests of grip_frozen.py and of the loader's use of its list. No network, no GPU; the command is in test_reason_v2.py."""
from __future__ import annotations

import ast
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grip_frozen as G  # noqa: E402


def drive(n=30, cm=20.0):
    """A robot that goes cm to the side and back."""
    x = np.zeros((n, 3))
    x[:, 1] = np.abs(np.linspace(-1, 1, n)) * cm / 100
    return x


def seen(xyz, at=(500, 500), scale=1900):
    """The point of a real gripper: it moves with the robot (19 units per cm)."""
    return {j: (int(at[0] + scale * (xyz[j, 1] - xyz[0, 1])), int(at[1] + scale * xyz[j, 0])) for j in range(0, len(xyz), 2)}


def still(at, frames, jitter=4, seed=0):
    g = np.random.default_rng(seed)
    return {j: tuple(int(v) for v in np.array(at) + g.integers(-jitter, jitter + 1, 2)) for j in frames}


def test_whole_episode():
    x = drive()
    assert G.frozen(still((90, 930), range(0, 30, 2)), x) == [(0, 29, "whole")]
    assert G.frozen(still((700, 300), range(0, 30, 2)), x) == [(0, 29, "whole")]        # a bottle, not in the corner
    # the robot rests, or nearly: a still point is right
    assert G.frozen(still((90, 930), range(0, 30, 2)), drive(cm=1)) == []
    assert G.frozen(still((700, 300), range(0, 30, 2)), drive(cm=5)) == []
    assert G.frozen(still((90, 930), range(0, 30, 2)), drive(cm=5)) == [(0, 29, "whole")]
    # too little to tell
    assert G.frozen(still((700, 300), (0, 10, 20)), x) == [] and G.frozen(still((700, 300), (0, 2, 4, 6)), x) == [] and G.frozen({}, x) == []


def test_a_real_gripper_stays():
    x = drive()
    assert G.frozen(seen(x), x) == []
    corner = {j: (10 + 950 * j // 60, 820 + 6 * j) for j in range(0, 12, 2)}              # it works in the corner and moves there
    assert all(p[0] < 200 for p in corner.values()) and G.frozen(corner, x) == []
    # it goes to the corner, waits there and comes back
    x = np.zeros((40, 3))
    x[:, 1] = np.r_[np.linspace(0.25, 0, 12), np.zeros(16), np.linspace(0, 0.25, 12)]
    visit = {j: (100 + int(1900 * x[j, 1]), 900) for j in range(0, 40, 2)}
    assert sum(p[0] < 200 for p in visit.values()) >= 8 and G.frozen(visit, x) == []


def test_run_in_the_corner():
    x = drive(40, 25)
    track = seen(x) | still((90, 930), range(10, 22, 2))                                # the detector sat on the tool for a while
    assert G.frozen(track, x) == [(10, 20, "run")]
    track |= still((60, 900), (30,), seed=1)                                            # and once more, later: the episode's other corner points go too
    assert G.frozen(track, x) == [(10, 20, "run"), (30, 30, "run")]
    assert G.frozen(seen(x) | still((90, 930), (10, 12)), x) == []                      # two points are not a run
    assert G.frozen(seen(x) | still((700, 300), range(10, 22, 2)), x) == []             # a run elsewhere is not judged
    assert G.frozen(seen(x) | {j: (30 + 12 * k, 930) for k, j in enumerate(range(10, 22, 2))}, x) == [(10, 20, "run")]     # slow drift
    assert G.frozen(seen(x) | {j: (20 + 30 * k, 850 + 20 * k) for k, j in enumerate(range(10, 22, 2))}, x) == []           # it moves as a gripper does


def test_touched():
    bad = {7: [(10, 20)], 8: [(0, 29)]}
    rec = [("point", "bridge-train/point/000007-010", 1), ("point", "bridge-big-train/point/000007-009", 0), ("point_1s", "x/point_1s/000007-005", 1),
           ("point_1s", "x/point_1s/000007-016", 0), ("trace", "x/trace/000007-000", 1), ("trace", "x/trace/000007-019", 0), ("trace", "x/trace/000007-018", 1),
           ("trace_path", "x/trace_path/000007-024", 1), ("trace_path", "x/trace_path/000007-025", 0), ("closer", "x/closer/000007-013", 1),
           ("box", "x/box/000007-013-red_pot", 0), ("move", "x/move/000007-013", 0), ("objects", "x/objects/000008-013", 0), ("left_right", "x/left_right/000008-013", 0),
           ("point", "x/point/000008-029", 1), ("point", "x/point/000009-013", 0), ("point", "made-up", 0)]
    got = G.touched([r[0] for r in rec], [r[1] for r in rec], bad)
    assert got.tolist() == [bool(r[2]) for r in rec]


def test_list():
    rows = G.read_list()
    n = sum(len(v) for v in rows.values())
    assert len(rows) == 722 and n == 737 and all(0 <= a <= b for v in rows.values() for a, b in v)
    # episodes looked at on 26 December: the gripper is really in the corner, or really rests
    good = {19257, 5110, 5845, 33594, 36958, 4800, 40615, 53056, 13842, 14145, 24638, 42267, 46153, 39628, 14803, 23047, 4390, 14185, 10084, 48038, 51552, 17697,
            22402, 47523, 6011, 31131, 16022, 25407, 37997, 27790, 15674, 8426, 3247, 42710, 35704, 1204, 33572, 49420, 49855, 49534, 42355, 28262, 15382, 52495,
            10145, 47200, 10669, 14398, 649, 13487}
    assert not good & set(rows)
    assert {38512, 27341, 40564, 46433, 52748, 6938, 5149} <= set(rows)            # on the power tool, a rail, a bottle


def test_loader(tmp_path, monkeypatch, capsys):
    import imagetext_loader as L
    turn = [dict(q="q", a="(1, 2)")]
    ids = [("bridge-train/point/000007-012", "point", "train"), ("bridge-train/point/000007-002", "point", "train"), ("bridge-train/box/000007-012", "box", "train"),
           ("bridge-heldout/point/000007-012", "point", "heldout"), ("vsr/000007-012", "vsr", "train")]
    t = pa.table(dict(id=[i for i, _, _ in ids], source=["bridge"] * 4 + ["vsr"], group=["A"] * 4 + ["C"], task=[k for _, k, _ in ids], split=[s for _, _, s in ids],
                      turns=[turn] * 5, image_tar=["a.tar"] * 5, image_offset=list(range(5)), image_size=[1] * 5))
    d = tmp_path / "derived" / "imagetext"
    d.mkdir(parents=True)
    pq.write_table(t, d / "index.parquet")
    lst = tmp_path / "list.csv"
    lst.write_text("episode,first,last,rule\n7,10,20,run\n")
    read = G.read_list
    monkeypatch.setattr(G, "read_list", lambda path=lst: read(path))
    r = L.ImageTextRecords("train", root=tmp_path, frozen_grip=True)
    assert r.ids.to_pylist() == [ids[1][0], ids[2][0], ids[4][0]] and r.n_frozen == 1 and r.offset.tolist() == [1, 2, 4] == [int(x) for x in r.offset]
    assert len(r.turns) == len(r) == 3 and "1 Bridge questions left out" in capsys.readouterr().out
    v1 = L.ImageTextRecords("train", root=tmp_path)                # v1 keeps every record
    assert len(v1) == 4 and v1.n_frozen == 0
    h = L.ImageTextRecords("heldout", root=tmp_path, frozen_grip=True)
    assert len(h) == 1 and h.n_frozen == 0


STAGE2 = Path(__file__).resolve().parents[2] / "02-base-vla"


def test_only_v2_leaves_them_out():
    """Every call that builds a training set of records in train.py follows --recipe; no other caller asks for it unseen."""
    calls = [n for n in ast.walk(ast.parse((STAGE2 / "train.py").read_text())) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "ImageTextRecords"]
    train = [ast.unparse(n) for n in calls if n.args[0].value == "train"]
    assert len(train) == 2 and all("frozen_grip=a.recipe == 'v2'" in x for x in train), train


def test_the_modal_image_has_what_the_loader_imports(tmp_path):
    """The pool app copies single files into its image: with those files alone, the loader imports and finds the list."""
    tree = ast.parse((STAGE2 / "modal" / "v2_imagetext_pool.py").read_text())
    files = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "FILES")
    for f in files:
        shutil.copy(Path(__file__).with_name(f), tmp_path / f)
    code = "import sys; sys.path.insert(0, sys.argv[1]); import imagetext_loader, grip_frozen; print(imagetext_loader.__file__, len(grip_frozen.read_list()))"
    p = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path)], capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0 and str(tmp_path) in p.stdout and int(p.stdout.split()[-1]) == len(G.read_list()) > 700, p.stderr
