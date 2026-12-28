"""Tests of eo_grounding.py, of the loader's "eo" set and of its Modal job's copy step. No network, no GPU, made-up pictures.

  uv run --with pytest --with numpy==2.5.5 --with pyarrow==26.0.1 --with pillow==13.0.0 --with modal \\
      python -m pytest -q stages/00-set-the-table/data/test_eo_grounding.py
"""
from __future__ import annotations

import collections
import csv
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eo_grounding as G  # noqa: E402
import imagetext_loader as IT  # noqa: E402
from imagetext import dhash, fmt_box, record_schema, to_256  # noqa: E402

KUKA, LT, AGIBOT, BRIDGE = "kuka_0.1.0_lerobot", "language_table_0.1.0_lerobot", "AgiBotWorld-Beta-Franka-LeRobot/task_1", "bridge_orig_1.0.0_lerobot"
FMB, BCZ, FRACTAL, DROID = "fmb_dataset_1.0.0_lerobot", "bc_z_0.1.0_lerobot", "fractal20220817_data_0.1.0_lerobot", "droid_1.0.0_lerobot"
ROBOMIND = "RoboMIND-Train-LeRobot/benchmark1_0_release/ur_1rgb/x"
FURNITURE = "furniture_bench_dataset_converted_externally_to_rlds_0.1.0_lerobot"
W, H = 336, 280
BOX = (40, 40, 100, 90)
Q_BOXES = "Detect all individual objects within the given image and output their corresponding bounding boxes in json format."


def picture(seed: int, w=W, h=H) -> bytes:
    """A smooth random picture, so that two seeds have hashes far apart and a resize or a JPEG hardly changes one."""
    g = np.random.default_rng(seed).integers(0, 256, (8, 9, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(g).resize((w, h), Image.Resampling.BILINEAR).save(b, "PNG")
    return b.getvalue()


def js(*boxes) -> str:
    return "```json\n" + json.dumps([dict(bbox_2d=list(b), label=x) for x, *b in boxes]) + "\n```"


def pts(*p) -> str:
    return "```json\n" + json.dumps([dict(point_2d=list(x)) for x in p]) + "\n```"


def write_src(src: Path, boxes, points):
    """boxes, points: [(source, question, answer, picture bytes)]. The two parts as they are on the Hub: one image, or a list of one."""
    for part, rows in zip(G.PARTS, (boxes, points)):
        (src / part).mkdir(parents=True, exist_ok=True)
        im = [dict(bytes=r[3], path=None) for r in rows]
        t = pa.table(dict(source=[r[0] for r in rows], conversation=[[{"from": "human", "value": r[1]}, {"from": "gpt", "value": r[2]}] for r in rows],
                          image=im if part == "qa-object_referring_qa" else [[x] for x in im]))
        pq.write_table(t, src / part / "train-00000-of-00001.parquet", row_group_size=7)


def sample_rows():
    """A mix in which Kuka and Language Table are far over their caps, with Bridge and simulator rows among them."""
    k = iter(range(1000, 10_000))
    box = lambda s, x: (s, Q_BOXES, js((x, *BOX), ("gripper(s) of the robotic arm", 0, 0, 60, 60)), picture(next(k)))
    boxes = [box(KUKA, "red cup") for _ in range(20)] + [box(LT, "small red star-shaped block") for _ in range(20)] + [box(AGIBOT, "towel") for _ in range(14)]
    boxes += [box(BCZ, "sponge") for _ in range(6)] + [box(BRIDGE, "pot"), box("libero_goal_no_noops_1.0.0_lerobot", "plate"), box(DROID, "mug"), box(FRACTAL, "can")]
    points = [(FRACTAL, f'What should be found to "open drawer {i}"? Output these points in XML format.', pts((168, 140)), picture(next(k))) for i in range(12)]
    points += [(AGIBOT, "Point? Output in json format.", pts((1, 1)), picture(next(k))), (BRIDGE, "Point? Output in json format.", pts((1, 1)), picture(next(k)))]
    return boxes, points


def held(*pictures) -> np.ndarray:
    return np.array([dhash(Image.open(io.BytesIO(p))) for p in pictures or [picture(s) for s in range(20)]], np.uint64)


# ---------- text ----------
def test_parse_three_formats():
    want = [("red cup", 1.0, 2.0, 30.5, 40.0), ("lid", 5.0, 6.0, 7.0, 8.0)]
    plain = "```plaintext\n1, 2, 30.5, 40 red cup\n\n[5,6,7,8], lid\n```"
    xml = '```xml\n<object label="red cup" bbox_2d="[1, 2, 30.5, 40]"/>\n<box x1="5" y1="6" x2="7" y2="8">lid</box>\n```'
    for a in (js(*want), plain, xml):
        assert G.parse_boxes(a) == want, a
    two = [(148.0, 105.0), (3.0, 4.5)]
    for a in (pts(*two), '```xml\n<points x1="148" y1="105" x2="3" y2="4.5"></points>\n```',
              '```xml\n<points x1="148" y1="105"></points> <points x1="3" y1="4.5"></points>\n```', '```xml\n<point x="148" y="105"/><point x="3" y="4.5"/>\n```',
              "```plaintext\n(148, 105)\n3, 4.5\n```"):
        assert G.parse_answer_points(a) == two, a
    for bad in ("[1, 2, 3, 4]", "```json\n[]\n```", "```json\n[{\"bbox_2d\": [1, 2, 3], \"label\": \"x\"}]\n```", "```json\n{\n```", "```xml\n<a x1=\"1\"/>\n```",
                "```plaintext\nnothing here\n```", "```plaintext\n\n```", "```json\n[1]\n```"):
        for f in (G.parse_boxes, G.parse_answer_points):
            with pytest.raises(ValueError):
                f(bad)


def test_normalised_answers_and_questions():
    assert G.box_turns(KUKA, "k", js(("red cup", 84, 70, 168, 140)), 336, 280) == [("Where is the red cup? Answer with a box.", "[250, 250, 500, 500]")]
    # each picture by its own size, and one pixel past the edge is not clipped but left out
    assert G.box_turns(AGIBOT, "k", js(("towel", 0, 0, 182, 252)), 364, 252)[0][1] == "[0, 0, 500, 1000]"
    q = "Which part is needed to \"open the drawer\"? Present these points in XML format."
    assert G.point_turns(FRACTAL, "<image>\n" + q, pts((154, 126)), 308, 252) == [('Which part is needed to "open the drawer"? Answer with a point.', "(500, 500)")]
    assert G.point_turns(FRACTAL, q, pts((0, 0), (308, 252)), 308, 252) == [('Which part is needed to "open the drawer"? Answer with points.', "(0, 0), (1000, 1000)")]
    for tail in ("Output in json format.", "Output in xml format.", "Return their coordinates in JSON format.", "Provide the points in plain text format.",
                 "Give them as plaintext.", "Output in xml format. Use JSON."):
        assert G.plain_question("Where is the lid? " + tail) == "Where is the lid?", tail


# ---------- the filters ----------
def left(source, *boxes, w=W, h=H):
    why = collections.Counter()
    return [q[len("Where is the "):-len("? Answer with a box.")] for q, _ in G.box_turns(source, "k", js(*boxes), w, h, why)], why


def test_box_filters():
    ok = ("red cup", *BOX)
    for x in ("gripper(s) of the robotic arm", "robot arm", "robotic hand", "metal claw", "left arm", "finger", "end-effector", "", "x" * 90, "object", "the item",
              "another blue clamp", "various snacks", "unidentified object"):
        assert left(KUKA, ok, (x, 150, 40, 220, 90))[0] == ["red cup"], x
    assert left(KUKA, ("armchair", *BOX))[0] == ["armchair"]                       # only the word "arm"
    assert left(KUKA, ("cup", *BOX), ("cup", 150, 40, 220, 90), ("lid", 10, 150, 80, 220))[0] == ["lid"]                          # one name, two boxes
    assert left(KUKA, ("Cup (possibly a mug)", *BOX), ("the cup", 150, 40, 220, 90))[0] == []                                    # the same once cleaned
    assert left(KUKA, ("cup", *BOX), ("blue cup", 150, 40, 220, 90))[0] == ["blue cup"]                                          # "cup" fits both
    assert left(KUKA, ("blue object", *BOX), ("blue cup", 150, 40, 220, 90))[0] == ["blue cup"]
    for b in ((-1, 40, 100, 90), (40, 40, W + 1, 90), (40, 40, 100, H + 1), (100, 40, 40, 90), (40, 40, 45, 200), (0, 0, W, H), (40, 40, 60, 60)):
        assert left(KUKA, ok, ("lid", *b))[0] == ["red cup"], b
    assert left(KUKA, ok, ("lid", 40, 40, W * 1.03, 90))[0] == []                  # far outside: the row's boxes are in another size's pixels
    assert left(KUKA, ok, ("lid", 40, 40, 100, H * 1.03))[0] == []
    many = [(f"{x} toy", 10 + 40 * i, 40, 45 + 40 * i, 120) for i, x in enumerate("red blue green pink black white grey".split())]
    got = left(KUKA, *many)[0]
    assert len(got) == G.MAX_TURNS and got == left(KUKA, *many)[0]
    n = left(KUKA, ok, ("gripper", *BOX), ("lid", *BOX), ("lid", *BOX))[1]
    assert n == {"box: the robot itself": 1, "box: label twice in the picture": 2}


def test_kuka_cables_and_one_point():
    for x in ("yellow coiled cable", "wires and cables", "black cord", "metallic object with wires"):
        assert left(KUKA, ("red cup", *BOX), (x, 150, 40, 220, 90))[0] == ["red cup"], x
        assert left(BCZ, (x, 150, 40, 220, 90))[0] == [x], x                       # on other robots a cable is a thing on the table
    assert left(KUKA, ("wireless mouse", *BOX))[0] == ["wireless mouse"]
    ask = lambda q, *p: bool(G.point_turns(FRACTAL, q + " Output in json format.", pts(*p), W, H))
    for q in ("Which point is on the rim of the cup?", "Identify the point on the lid."):
        assert ask(q, (5, 5)) and not ask(q, (5, 5), (9, 9)), q
    for q in ("Which points are on the cups?", "What must be found to open the drawer?", "Which point is on the doll and which point is on the elephant?",
              "Point to each point where a leg touches the floor.", "Identify a point on the near part and another point on the far one."):
        assert ask(q, (5, 5), (9, 9)), q
    for q in ("Point to all the objects on the table.", "Indicate a point on each of the blocks.", "Place a point on each of these two items.",
              "Place a point on the inner bottom surface of every open container."):                    # several points, though "point" is said once
        assert ask(q, (5, 5), (9, 9)), q
    for q in ("Point to the dog standing on all four paws.", "Pick a point on the box so that they all fit."):
        assert not ask(q, (5, 5), (9, 9)), q


def test_language_table_blocks():
    small = (10, 10, 40, 40)                                                       # 0.6% of the picture: allowed here, not on other robots
    got = left(LT, ("small red star-shaped block", *small), ("yellow cylinder", 60, 10, 100, 40), ("Green Star", 120, 10, 160, 40), w=420, h=224)[0]
    assert got == ["red star", "green star"]
    assert left(LT, ("red star", *small), ("red star-shaped block", 60, 10, 100, 40), w=420, h=224)[0] == []
    assert left(KUKA, ("red star", *small), w=420, h=224)[0] == []


def test_robots_within_the_error_limit():
    assert G.BOX_ROBOTS == {"agibot", "bc_z", "fmb", "kuka", "language_table"}
    assert all(G.BOX_SCORES[r][0] / G.BOX_SCORES[r][1] <= 0.15 for r in G.BOX_ROBOTS)
    assert all(G.BOX_SCORES[r][0] / G.BOX_SCORES[r][1] > 0.15 for r in ("robomind", "fractal", "bridge", "droid", "furniture_bench"))
    ok = ("red star", *BOX)
    for s in (KUKA, LT, AGIBOT, FMB, BCZ):
        assert left(s, ok)[0] == ["red star"], s
    sims = ("libero_goal_no_noops_1.0.0_lerobot", "simpler_env_fractal_1", "robocasa_x", "sim_x")
    for s in (BRIDGE, FRACTAL, DROID, ROBOMIND, FURNITURE, "taco_play_0.1.0_lerobot", "dobbe_0.0.1_lerobot", "never heard of", *sims):
        assert left(s, ok)[0] == [], s
    p = lambda s, *x: G.point_turns(s, "Where? Output in json format.", pts(*x), W, H)
    for s in (FRACTAL, DROID, ROBOMIND, KUKA, "roboturk_0.1.0_lerobot"):
        assert p(s, (5, 5)), s
    for s in (AGIBOT, BRIDGE, LT, "never heard of", *sims):
        assert not p(s, (5, 5)), s
    assert p(DROID, *((i, i) for i in range(8))) and not p(DROID, *((i, i) for i in range(9)))
    assert not p(DROID, (W + 1, 5)) and not p(DROID, (5, -1)) and not p(DROID, (5, 5), (5, 5))
    assert not G.point_turns(DROID, "Output in json format.", pts((5, 5)), W, H)


def test_caps():
    for n in (dict(free=80, kuka=500, language_table=500), dict(free=80, kuka=3, language_table=500), dict(free=7, kuka=50, language_table=50), dict(free=5, kuka=1),
              dict(free=80_123, kuka=50_452, language_table=31_880), dict(kuka=10)):
        rows = [(f"{r}/{i}", r) for r, k in n.items() for i in range(k)]
        stay = G.capped(rows)
        c = collections.Counter(r for i, r in rows if i in stay)
        assert stay == G.capped(rows[::-1]) and c["free"] == n.get("free", 0)
        for r in G.CAPPED:
            assert c[r] <= 0.10 * len(stay) + 1e-9, (n, c)
            if 0 < c[r] < n.get(r, 0) and len(stay) > 1000:
                assert c[r] > 0.0999 * len(stay), (n, c)                           # and no less than it may be
    assert len(G.capped([(f"{r}/{i}", r) for r, k in dict(free=80, kuka=500, language_table=500).items() for i in range(k)])) in (98, 99, 100)


# ---------- the held-out Bridge box pictures ----------
def test_bridge_by_name_is_refused(tmp_path):
    im, h = picture(1), held()
    d = to_256(im)[3]
    assert G.guard([KUKA], [to_256(picture(500))[3]], h) > G.NEAR
    for s in (BRIDGE, "Bridge_v3", "my/bridge_data"):
        with pytest.raises(G.HeldoutLeak, match="come from Bridge"):
            G.guard([s], [to_256(picture(500))[3]], h)
    # the packer's own filter leaves Bridge rows out, and its writer refuses one that got past it
    boxes, points = sample_rows()
    write_src(tmp_path / "src", boxes, points)
    m = G.pack(tmp_path / "root", h, tmp_path / "src", workers=1)
    assert "bridge" not in m["robots"] and m["left_out"]["box row: robot left out (bridge)"] == 1 and m["left_out"]["point row: robot left out (bridge)"] == 1
    row = dict(id="eo/box/x/0/0", robot="bridge", source=BRIDGE, task="box", turns=[("q", "a")], width=W, height=H, dhash=d, jpegs="", at=0, size=0)
    with pytest.raises(G.HeldoutLeak, match="come from Bridge"):
        G.write_set([row], tmp_path / "root2", h, {})
    assert not (tmp_path / "root2").exists()


@pytest.mark.parametrize("part", ["box", "point"])
def test_heldout_picture_under_another_name_is_refused(tmp_path, part):
    """A held-out Bridge box picture in a row that says it is Kuka's or Fractal's, stored in another size as EO-Data stores Bridge."""
    stolen = picture(3, 256, 256)                       # the frame store's picture
    disguised = io.BytesIO()
    Image.open(io.BytesIO(stolen)).resize((252, 252), Image.Resampling.BICUBIC).save(disguised, "PNG")
    h = held(*[picture(s, 256, 256) for s in range(20)])
    assert G.nearest([to_256(disguised.getvalue())[3]], h)[0] <= G.NEAR
    boxes, points = sample_rows()
    if part == "box":
        boxes.append((KUKA, Q_BOXES, js(("red cup", *BOX)), disguised.getvalue()))
    else:
        points.append((FRACTAL, "Where? Output in json format.", pts((5, 5)), disguised.getvalue()))
    write_src(tmp_path / "src", boxes, points)
    for workers in (1, 2):
        with pytest.raises(G.HeldoutLeak, match="held-out Bridge box"):
            G.pack(tmp_path / "root", h, tmp_path / "src", workers=workers)
    assert not (tmp_path / "root").exists()             # nothing was written
    G.pack(tmp_path / "root", np.delete(h, 3), tmp_path / "src", workers=1)          # it was that picture, and nothing else


def test_heldout_file(tmp_path):
    """The hashes come from the pictures of the gate's own records (whose dhash column is 0), and a short or zero list is refused."""
    root = tmp_path / "root"
    (root / "derived/imagetext/records").mkdir(parents=True)
    (root / "datasets/bridge_jpeg/frames").mkdir(parents=True)
    blob, rows = b"", []
    for i in range(6):
        p = to_256(picture(i))[0]
        rows.append(dict(id=f"b/{i}", source="bridge", group="A", task="box" if i < 4 else "point", split="heldout" if i != 3 else "train", licence="", turns=[dict(q="q", a="a")],
                         image_tar="datasets/bridge_jpeg/frames/chunk-000.tar", image_offset=len(blob), image_size=len(p), width=256, height=256, image_key=f"{i}/0", dhash=0))
        blob += p
    (root / "datasets/bridge_jpeg/frames/chunk-000.tar").write_bytes(blob)
    pq.write_table(pa.Table.from_pylist(rows, schema=record_schema()), root / "derived/imagetext/records/bridge_verified.parquet")
    got = G.heldout_from_root(root)
    assert list(got) == ["0/0", "1/0", "2/0"] and all(got.values())
    f = tmp_path / "h.json"
    G.write_heldout(got, f)
    assert G.nearest([to_256(picture(1))[3]], G.read_heldout(f, 3))[0] == 0
    assert G.HELDOUT_IMAGES == 794
    with pytest.raises(ValueError, match="not 794"):
        G.read_heldout(f)
    G.write_heldout({"0/0": 0}, f)
    with pytest.raises(ValueError, match="hash of 0"):
        G.read_heldout(f, 1)
    with pytest.raises(ValueError):
        G.guard([KUKA], [5], np.array([], np.uint64))


# ---------- the validation episodes of run v2 ----------
def test_validation_pictures_are_left_out(tmp_path, monkeypatch):
    real = G.val_overlap()
    rows = list(csv.DictReader(open(G.VAL_OVERLAP, newline="")))
    assert len(real) == len(rows) == 1551 and all(re.fullmatch(r"eo/(box|point)/train-\d{5}-of-00(173|068)/\d+/\d+", i) for i in real)
    assert {r["store"] for r in rows} == {"agibot", "bc_z", "droid", "droid_fail", "fmb", "fractal", "hydra", "taco_play"}
    boxes, points = sample_rows()
    write_src(tmp_path / "src", boxes, points)
    G.pack(tmp_path / "all", held(), tmp_path / "src", workers=1)
    ids = lambda root: set(pq.read_table(root / G.HOME / "records/eo-000.parquet")["id"].to_pylist())
    f = "train-00000-of-00001"
    bad = {f"eo/box/{f}/6/5", f"eo/point/{f}/0/3"}                                 # an AgiBot row and a Fractal row
    assert bad <= ids(tmp_path / "all")
    monkeypatch.setattr(G, "val_overlap", lambda: frozenset(bad))
    m = G.pack(tmp_path / "some", held(), tmp_path / "src", workers=1)
    assert not bad & ids(tmp_path / "some") and all(m["left_out"][f"{k} row: from a validation episode of run v2"] == 1 for k in ("box", "point"))
    with pytest.raises(ValueError, match="validation episode"):                    # and the check at the end of a pack refuses one
        G.check(tmp_path / "all")


# ---------- the packed set ----------
@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("eo")
    boxes, points = sample_rows()
    boxes.append(boxes[-10])                             # the same row twice
    write_src(tmp / "src", boxes, points)
    return tmp / "root", G.pack(tmp / "root", held(), tmp / "src", workers=2), boxes, points


def test_packed_set(packed, tmp_path):
    root, m, _, _ = packed
    home = root / G.HOME
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()) == [f"{G.HOME}/{x}" for x in (
        "PRIVATE.txt", "images/eo-000.tar", "manifest.json", "records/eo-000.parquet")]
    assert "never push" in (home / "PRIVATE.txt").read_text() and m["private"] is True and m["revision"] == "c841b20dd2a14b7ff971e03c375e276791f5d211"
    t = pq.read_table(home / "records/eo-000.parquet")
    assert t.schema == record_schema() and set(t["split"].to_pylist()) == {"train"} and set(t["group"].to_pylist()) == {"G"}
    c = collections.Counter(G.robot(k) for k in t["image_key"].to_pylist())
    assert c == {"agibot": 14, "bc_z": 6, "fractal": 12, "kuka": 4, "language_table": 4}, c
    assert {k: v["box"] + v["point"] for k, v in m["robots"].items()} == c and m["left_out"]["record: the same questions about the same picture"] == 1
    for r in t.to_pylist():
        assert ("NC-SA" in r["licence"]) == r["image_key"].startswith("AgiBot") and (r["width"], r["height"]) == (W, H) and r["dhash"]
    # the check at the end of a pack sees a Bridge record and a robot over its cap
    for i, new, why in ((0, BRIDGE, "Bridge record"), (None, KUKA, "over the cap")):
        bad = tmp_path / why
        (bad / G.HOME / "records").mkdir(parents=True)
        (bad / G.HOME / "images").symlink_to(home / "images")
        keys = [f"{new}#{j}" if (j == i if i is not None else j < 5) else k for j, k in enumerate(sorted(t["image_key"].to_pylist()))]
        pq.write_table(t.set_column(t.schema.get_field_index("image_key"), "image_key", pa.array(keys)), bad / G.HOME / "records/eo-000.parquet")
        with pytest.raises(ValueError, match=why):
            G.check(bad)
    with pytest.raises(FileExistsError):                 # never over a finished set
        G.pack(root, held(), root)


def test_round_trip_through_the_loader(packed, monkeypatch, tmp_path):
    root, m, boxes, points = packed
    data = tmp_path / "data"
    (data / "derived/imagetext").mkdir(parents=True)
    (data / "derived/grounding").mkdir()
    (data / G.HOME).symlink_to(root / G.HOME)
    pic = to_256(picture(7))[0]
    (data / "x.tar").write_bytes(pic)
    base = [dict(id=f"i/{g}", source=s, group=g, task="vqa", split="train", licence="", turns=[dict(q="q", a="a")], image_tar="x.tar", image_offset=0, image_size=len(pic),
                 width=1, height=1, image_key="", dhash=1) for g, s in (("A", "bridge"), ("D", "vqav2"), ("E", "localized_narratives"), ("F", "libero"), ("C", "vsr"))]
    pq.write_table(pa.Table.from_pylist(base, schema=record_schema()), data / "derived/imagetext/index.parquet")
    plain = IT.ImageTextRecords("train", root=data)
    # the one-line change that puts the set in a mix (here v1's, whose other buckets these made-up records fill)
    monkeypatch.setitem(IT.MIXES, "with-eo", dict(IT.MIXES["2b"], eo_grounding=0.10))
    assert IT.pool_sets("with-eo") == ("eo",)
    recs = IT.ImageTextRecords("train", root=data, pool=IT.pool_sets("with-eo"), frozen_grip=False, fixes=True)
    assert len(recs) == len(plain) + m["records"] and list(recs.source[:5]) == list(plain.source)
    n = IT.mix_counts(recs, "with-eo")["eo_grounding"]
    assert n["records"] == m["records"] and abs(n["share"] - 0.10 / 1.10) < 1e-3
    assert not (IT.mix_weights(recs, "2b") > 0)[recs.source == "eo"].any()         # a mix that does not name it never draws it
    asked = {}
    for s, q, a, p in boxes + points:
        asked[to_256(p)[0]] = (s, G.box_turns(s, "k", a, W, H) or G.point_turns(s, q, a, W, H))
    for i in np.flatnonzero(recs.source == "eo"):
        x = recs[int(i)]
        jpeg = recs.reader.read(recs.tar_names[recs.tar_code[i]], int(recs.offset[i]), int(recs.size[i]))
        assert x["image"].shape == (256, 256, 3) and x["turns"] == asked[jpeg][1]    # each record with its own picture
    good = root / G.HOME / "records/eo-000.parquet"
    other = tmp_path / "other"
    (other / G.HOME / "records").mkdir(parents=True)
    (other / "derived/imagetext").symlink_to(data / "derived/imagetext")
    with pytest.raises(FileNotFoundError, match="needs eo .*grounding/eo/records.*v2_eo_grounding.py"):
        IT.ImageTextRecords("train", root=other, pool=("eo",))
    t = pq.read_table(good)
    # records without the manifest (a copy that stopped partway) are refused, and so are fewer records than it says
    pq.write_table(t.slice(0, len(t) - 3), other / G.HOME / "records/eo-000.parquet")
    with pytest.raises(FileNotFoundError, match="not whole"):
        IT.ImageTextRecords("train", root=other, pool=("eo",))
    (other / G.HOME / "manifest.json").write_text((root / G.HOME / "manifest.json").read_text())
    with pytest.raises(ValueError, match="manifest says"):
        IT.ImageTextRecords("train", root=other, pool=("eo",))
    pq.write_table(t.set_column(t.schema.get_field_index("group"), "group", pa.array(["C"] * len(t))), other / G.HOME / "records/eo-000.parquet")
    with pytest.raises(ValueError, match="expected only eo records of group G"):
        IT.ImageTextRecords("train", root=other, pool=("eo",))


def test_the_mixes():
    """The set is in run v2's mix since 28 December and in no other: v1's mixes are as they were."""
    assert IT.MIXES["2b-v2"] == dict(bridge_grounding=0.555, robot_grounding=0.085, eo_grounding=0.04, spatial_large=0.18, vqa=0.05, captions=0.09)
    assert IT.MIXES["2b"] == dict(bridge_grounding=0.40, robot_grounding=0.20, spatial_small=0.15, vqa=0.13, captions=0.12)
    assert IT.pool_sets("2b-v2") == ("eo", "refspatial2d") and all("eo" not in IT.pool_sets(m) for m in IT.MIXES if m != "2b-v2")
    assert IT.pool_records(Path("/r"), "refspatial2d") == Path("/r/derived/grounding/records")


# ---------- where it reads and writes ----------
SPY = """
import os, sys
decoy, log = os.path.realpath(os.environ["OPI_DATA"]), os.environ["SPY_LOG"]
fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
def hook(event, args):
    for a in args:
        if isinstance(a, (str, bytes)) and event.split(".")[0] in ("open", "os", "shutil", "pathlib", "glob", "tempfile"):
            p = os.path.abspath(os.fsdecode(a))
            if p == decoy or p.startswith(decoy + os.sep) or p.startswith(os.environ["OPI_DATA"]):
                os.write(fd, (event + " " + p + "\\n").encode())
sys.addaudithook(hook)
import runpy
sys.argv = sys.argv[1:]
if sys.argv[0] == "touch":
    open(os.path.join(os.environ["OPI_DATA"], "x"), "w")
else:
    runpy.run_path(sys.argv[0], run_name="__main__")
"""


def test_opi_data_is_never_touched(tmp_path):
    """The command with OPI_DATA set to a decoy that holds what the packer could be drawn to: it neither reads nor writes there."""
    decoy, src, out, log = (tmp_path / x for x in ("decoy", "src", "out", "spy.log"))
    boxes, points = sample_rows()
    write_src(src, boxes, points)
    for d in ("derived/imagetext/records", "derived/grounding/records", G.HOME + "/records", "datasets/bridge_jpeg/frames", *G.PARTS):
        (decoy / d).mkdir(parents=True)
        (decoy / d / "eo-000.parquet").write_bytes(b"bait")
    (decoy / G.HOME / "manifest.json").write_text("{}")                             # read, it would stop the pack
    G.write_heldout({f"{i}/0": to_256(picture(i))[3] for i in range(G.HELDOUT_IMAGES)}, tmp_path / "heldout.json")
    (tmp_path / "spy.py").write_text(SPY)
    env = dict(os.environ, OPI_DATA=str(decoy), SPY_LOG=str(log), PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(tmp_path))
    run = lambda *x: subprocess.run([sys.executable, str(tmp_path / "spy.py"), *map(str, x)], env=env, capture_output=True, text=True, cwd=tmp_path)
    before = sorted((str(p), p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in decoy.rglob("*"))
    closed = [decoy, *(p for p in decoy.rglob("*") if p.is_dir())]
    try:
        for p in closed[::-1]:
            p.chmod(0)                                    # and what the spy cannot see (Arrow's own files) fails
        got = run(HERE / "eo_grounding.py", "pack", "--src", src, "--out", out, "--heldout", tmp_path / "heldout.json", "--workers", 1)
        assert got.returncode == 0, got.stderr[-2000:]
    finally:
        for p in closed:
            p.chmod(0o755)
    assert log.read_text() == ""
    assert before == sorted((str(p), p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in decoy.rglob("*"))
    assert {str(p.relative_to(out)).split("/images")[0].split("/records")[0] for p in out.rglob("*") if p.is_file()} == {
        G.HOME, G.HOME + "/manifest.json", G.HOME + "/PRIVATE.txt"}
    assert not list(tmp_path.glob("opi-eo-*"))            # the unfinished files are gone
    assert run("touch").returncode == 0 and "decoy" in log.read_text()              # the spy does see a write there
    for miss in (("pack", "--heldout", "x"), ("pack", "--out", out), ("heldout", "--to", "x")):        # no folder is a default
        assert run(HERE / "eo_grounding.py", *miss).returncode == 2, miss


def test_modal_copy_and_nothing_public(packed, tmp_path, monkeypatch):
    root, _, _, _ = packed
    job = HERE.parents[1] / "02-base-vla" / "modal" / "v2_eo_grounding.py"
    text = job.read_text()
    assert not re.search(r"gpu\s*=|Secret|upload|create_commit|create_repo", text + (HERE / "eo_grounding.py").read_text())
    assert "derived/grounding" not in (HERE / "hf_backup.py").read_text()          # the backup to Hugging Face does not know the pool's folder
    pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("v2_eo_grounding", job)
    J = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(J)
    base = tmp_path / "base"
    (base / "derived/grounding/records").mkdir(parents=True)
    (base / "derived/grounding/records/refspatial2d-000.parquet").write_bytes(b"theirs")
    (base / G.HOME / "images").mkdir(parents=True)
    (base / G.HOME / "images/eo-009.tar").write_bytes(b"what a stopped copy left")
    with monkeypatch.context() as mp:                    # a copy that fails its check is not marked as whole, and the next one goes ahead
        mp.setattr(G, "check", lambda *_: (_ for _ in ()).throw(ValueError("not on the grid")))
        with pytest.raises(ValueError, match="not on the grid"):
            J.install(root, base)
    assert (base / G.HOME / "records/eo-000.parquet").exists() and not (base / G.HOME / "manifest.json").exists()
    J.install(root, base)
    files = lambda d: {str(p.relative_to(d)): p.read_bytes() for p in Path(d).rglob("*") if p.is_file()}
    assert files(base) == {**files(root), "derived/grounding/records/refspatial2d-000.parquet": b"theirs"}
    assert G.check(base) == len(pq.read_table(base / G.HOME / "records/eo-000.parquet"))
    with pytest.raises(FileExistsError):
        J.install(root, base)
