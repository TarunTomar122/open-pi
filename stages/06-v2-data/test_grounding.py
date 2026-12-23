# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0", "huggingface_hub==2.8.0"]
# ///
"""Tests of grounding.py: the converters on rows copied from each source, the image transform, the
shard writer, the leak scan, the dedup pass and the loader. With OPI_GROUNDING_ROOT set to a data
root holding downloaded shards (`--fetch` downloads a few from the Hub into it), it also loads 1,000
random records and renders 10 to a picture sheet for a person to check.

  uv run stages/06-v2-data/test_grounding.py
  OPI_GROUNDING_ROOT=<folder> uv run stages/06-v2-data/test_grounding.py --fetch molmoact --sheet <png>
"""
import argparse
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grounding as g  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def jpeg(seed: int, size=(320, 240)) -> bytes:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (size[1] // 16, size[0] // 16, 3), dtype=np.uint8)
    im = Image.fromarray(a).resize(size, Image.Resampling.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_format():
    assert g.fmt_point(0.4615, 0.5274) == "(462, 527)"
    assert g.fmt_box(10, 20, 110, 220, 200, 400) == "[50, 50, 550, 550]"
    assert g.fmt_points([(128, 64), (256, 0)], 256, 256) == "(500, 250), (1000, 0)"
    assert g.parse_box("[50, 50, 550, 550]") == (50, 50, 550, 550)
    assert g.parse_points("(1, 2), (3, 4)") == [(1, 2), (3, 4)]


def test_molmoact():
    q = "The task is place blue plastic bottle into top drawer. What is the trajectory that the end effector should take?"
    a = "The trajectory of the end effector is [[170,33],[212,92],[186,136],[105,192],[119,206]]"
    tq, ta = g.molmoact_turn(q, a)
    assert tq == "The task is place blue plastic bottle into top drawer. Where should the end effector go? Answer with 5 points in order."
    assert ta == "(664, 129), (828, 359), (727, 531), (410, 750), (465, 805)"
    assert g.molmoact_turn("The task is . What is the trajectory that the end effector should take?", a) is None
    assert g.molmoact_turn(q, "The trajectory of the end effector is [[300,33],[212,92]]") is None


def test_robo2vlm():
    q, a = g.robo2vlm_turn("Is the robot's grasp of the kcup holder stable?",
                           "['Partially stable', 'Yes', 'No', 'Cannot be determined']", 2)
    assert q == ("Is the robot's grasp of the kcup holder stable?\nOptions: (A) Partially stable (B) Yes (C) No "
                 "(D) Cannot be determined\nAnswer with one of the options.")
    assert a == "(C) No"
    assert g.robo2vlm_turn("q", "not a list", 0) is None
    assert g.robo2vlm_turn("q", "['a', 'b']", 5) is None


def test_robopoint():
    rows = [{"id": "region_ref/1033888784-63bd2a7_cam05_obj5-obj18_left", "image": "region_ref/1033888784-63bd2a7_cam05_obj5-obj18.png",
             "conversations": [{"from": "human", "value": "<image>\nIn the image, there is an item encased within a red rectangle. "
                                "Pinpoint several points within the vacant space situated to the left of the object that is highlighted. "
                                "Your answer should be formatted as a list of tuples, i.e. [(x1, y1), (x2, y2), ...], where each tuple "
                                "contains the x and y coordinates of a point satisfying the conditions above. The coordinates should be "
                                "between 0 and 1, indicating the normalized pixel locations of the points in the image."},
                               {"from": "gpt", "value": "[(0.461, 0.527), (0.498, 0.521), (0.481, 0.521), (0.445, 0.529)]"}]},
            {"id": "lvis/123", "image": "lvis/1.jpg", "conversations": []}]
    qa = g.robopoint_prep(rows)
    assert list(qa) == ["region_ref/1033888784-63bd2a7_cam05_obj5-obj18.png"]
    (q, a), = qa["region_ref/1033888784-63bd2a7_cam05_obj5-obj18.png"]
    assert q.endswith("situated to the left of the object that is highlighted. Answer with points.")
    assert a == "(461, 527), (498, 521), (481, 521), (445, 529)"


def test_refspatial2d():
    choice = [{"id": "00056c76aa3dd52a", "image": ["00056c76aa3dd52a.jpg"], "conversations": [
        {"from": "human", "value": "Which of the following is the closest to the observer? (A) (0.407, 0.852) (B) (0.195, 0.681)"},
        {"from": "gpt", "value": "(A) (0.407, 0.852)"},
        {"from": "human", "value": "Is natural wood cabin at center smaller than black matte door at center? (A) no (B) yes"},
        {"from": "gpt", "value": "(A) Incorrect, natural wood cabin at center is not smaller in size than black matte door at center."}]}]
    reasoning = [{"id": "00056c76aa3dd52a", "image": ["00056c76aa3dd52a.jpg"], "conversations": [
        {"from": "human", "value": "How much distance is there between the cabin and the door?"},
        {"from": "gpt", "value": "The cabin is 45.40 centimeters away from the door."},
        {"from": "human", "value": "What is the 2D location of matte plastic wagon at center? Your answer should be formatted as a tuple, "
                                   "i.e. [(x, y)], where the tuple contains the x and y coordinates of a point satisfying the conditions above."},
        {"from": "gpt", "value": "[(0.502, 0.775)]"}]}]
    qa = g.refspatial2d_prep([choice, reasoning])
    turns = qa["00056c76aa3dd52a.jpg"]
    assert len(turns) == g.REFSPATIAL2D_TURNS
    assert turns[0] == ("What is the 2D location of matte plastic wagon at center? Answer with a point.", "(502, 775)")
    assert all("centimet" not in q + a for q, a in turns)
    assert g.refspatial2d_turn("Which of the following is the closest to the observer? (A) (0.407, 0.852) (B) (0.195, 0.681)",
                               "(A) (0.407, 0.852)") == (
        "Which of the following is the closest to the observer? (A) (407, 852) (B) (195, 681)", "(A) (407, 852)")


def test_gqa():
    scene = {"width": 500, "height": 400, "objects": {
        "1": {"name": "sky", "x": 0, "y": 0, "w": 500, "h": 100},
        "2": {"name": "car", "x": 100, "y": 200, "w": 100, "h": 80},
        "3": {"name": "tree", "x": 10, "y": 50, "w": 50, "h": 50},
        "4": {"name": "tree", "x": 300, "y": 50, "w": 50, "h": 50}}}
    qs = [("Is the sky dark?", "yes", ["1"]), ("What color is the car?", "red", ["2"]), ("Is the tree green?", "yes", ["3"])]
    recs = g.gqa_records("1", qs, scene, real_size=(1000, 800))
    assert len(recs) == 1
    task, turns = recs[0]
    assert task == "vqa+box"
    assert turns[0] == ("Is the sky dark?" + g.Q_VQA_SUFFIX, "yes")
    assert ("Where is the car? Answer with a box.", "[200, 500, 400, 700]") in turns
    assert not any("tree" in q and "box" in q for q, _ in turns)          # two trees: ambiguous
    assert not any("box" in q for q, _ in g.gqa_records("1", qs, scene, real_size=(1000, 500))[0][1])   # size mismatch
    rows = [{"imageId": "1", "question": "Is the sky dark?", "answer": "yes",
             "annotations": "{'question': [{'objectId': '2', 'value': '1'}], 'answer': [], 'fullAnswer': []}"}]
    prepared = g.gqa_prep(rows, {"1": scene})
    assert prepared["1"] == ([("Is the sky dark?", "yes", ["1"])], scene)
    rows[0]["annotations"] = {"question": [{"objectId": "2", "value": "2"}], "answer": [], "fullAnswer": []}
    assert g.gqa_prep(rows, {"1": scene})["1"][0] == [("Is the sky dark?", "yes", ["2"])]


def test_ln():
    n = {"caption": "In this image there is a dog on the grass.",
         "timed_caption": [{"utterance": "In", "start_time": 0.0, "end_time": 0.5},
                           {"utterance": "this image there is a", "start_time": 0.5, "end_time": 1.0},
                           {"utterance": "dog", "start_time": 1.0, "end_time": 1.4},
                           {"utterance": "on the", "start_time": 1.4, "end_time": 1.6},
                           {"utterance": "grass.", "start_time": 2.0, "end_time": 2.5}],
         "traces": [[{"x": 0.30 + 0.001 * k, "y": 0.40, "t": 0.9 + 0.05 * k} for k in range(12)] +
                    [{"x": 0.1 + 0.08 * k, "y": 0.9 - 0.1 * k, "t": 1.9 + 0.08 * k} for k in range(10)]]}
    recs = g.ln_records(n)
    assert recs[0] == ("caption", [(g.Q_CAPTION, "In this image there is a dog on the grass.")])
    assert recs[1][0] == "point"
    assert recs[1][1] == [("Point to the dog. Answer with a point.", "(306, 400)")]   # grass: the trace moves too much


def test_image_transform():
    res = g.to_256(jpeg(1))
    assert not isinstance(res, str)
    data, w, h, dh, sha = res
    im = Image.open(io.BytesIO(data))
    assert im.size == (256, 256) and (w, h) == (320, 240)
    _, w2, h2, _, _ = g.to_256(jpeg(1), rotate=90)
    assert (w2, h2) == (240, 320)
    assert g.to_256(b"not an image").startswith("broken")
    blank = io.BytesIO()
    Image.new("RGB", (100, 100), (7, 7, 7)).save(blank, format="PNG")
    assert g.to_256(blank.getvalue()) == "blank"
    tiny = io.BytesIO()
    Image.new("RGB", (20, 100)).save(tiny, format="PNG")
    assert g.to_256(tiny.getvalue()) == "too_small"


def test_shards_dedup_loader():
    pats = g.load_leak_patterns(REPO / "tools" / "leak_patterns.txt", "secretname\n")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "root"
        files_all = []
        for s in range(2):
            name = f"molmoact-u{s:03d}"
            w = g.ShardWriter(Path(d) / name, name, "molmoact", pats)
            for k in range(6):
                img = jpeg(k % 4)           # images 4 and 5 repeat 0 and 1
                q = f"The task is t{k % 3}. Where should the end effector go? Answer with 2 points in order."
                w.add(f"{name}/{k}", g.to_256(img), [("trace", [(q, "(1, 2), (3, 4)")])])
            w.add("leaky", g.to_256(jpeg(9)), [("trace", [("contact me at someone@example.com", "(1, 1)")])])
            w.add("leaky2", g.to_256(jpeg(10)), [("trace", [("the SecretName lab", "(1, 1)")])])
            w.add("broken", g.to_256(b"xx"), [("trace", [("q", "(1, 1)")])])
            files = w.close()
            assert w.report["images"] == 4 and w.report["records"] == 6
            assert w.report["dropped_leak_pattern"] == 2 and w.report["dropped_image_broken"] == 1
            assert w.report["merged_identical_images"] == 2
            assert not g.scan_files(files, pats)
            for rel, p in files.items():
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(p, dst)
            files_all.append(root / g.BASE / "records" / f"{name}.parquet")
        changed, c = g.dedup_records(files_all, "sha1")
        # shard 1 repeats shard 0's four images; its (image, question) pairs: image k%4 with t(k%3)
        assert c["unique_images"] == 4
        assert set(changed) == {files_all[1]}
        import pyarrow.parquet as pq
        for f, t in changed.items():
            pq.write_table(t, f)
        recs = g.GroundingRecords(root, split="train")
        held = g.GroundingRecords(root, split="heldout") if c["heldout_records"] else None
        n = len(recs) + (len(held) if held else 0)
        assert n == c["records"], (n, c)
        s = recs[0]
        assert s["image"].shape == (256, 256, 3) and s["image"].dtype == np.uint8
        assert s["turns"][0][1] == "(1, 2), (3, 4)"
        tars = {recs.tar_names[recs.tar_code[i]] for i in range(len(recs))}
        assert tars == {f"{g.BASE}/images/molmoact-u000.tar"}       # every record now points at shard 0's copy
        w8 = recs.weights({"molmoact": 1.0, "gqa": 1.0})
        assert abs(w8.sum() - 1) < 1e-9


def test_dhash_drops_near_duplicates():
    """In "dhash" mode a near-identical but different image's records are dropped, not re-pointed."""
    import pyarrow.parquet as pq
    with tempfile.TemporaryDirectory() as d:
        w = g.ShardWriter(Path(d), "gqa-000", "gqa")
        a = g.to_256(jpeg(1))
        b = list(g.to_256(jpeg(2)))
        b[3] = a[3] ^ 1                        # a different JPEG whose hash is one bit away
        w.add("1", a, [("vqa", [("q1", "a")])])
        w.add("2", tuple(b), [("vqa", [("q2", "b")])])
        files = w.close()
        rec = [Path(p) for r, p in files.items() if "/records/" in r]
        changed, c = g.dedup_records(rec, "dhash")
        assert c["records_dropped_near_duplicate"] == 1 and c["records"] == 1 and "records_repointed" not in c
        changed, c = g.dedup_records(rec, "sha1")
        assert c["records"] == 2 and not changed


def real_check(root: Path, sheet_path: str | None, n_sheet: int = 10):
    import re
    recs = g.GroundingRecords(root, split="train")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(recs), size=min(1000, len(recs)), replace=False)
    bad = 0
    for i in idx:
        s = recs[int(i)]
        assert s["image"].shape == (256, 256, 3)
        for q, a in s["turns"]:
            if re.search(r"Answer with (a point|points|\d+ points|a box)", q):
                vals = [int(v) for v in re.findall(r"-?\d+", a)]
                bad += not vals or any(v < 0 or v > 1000 for v in vals)
    print(f"loaded {len(idx)} random records of {len(recs)}; answers off the grid: {bad}")
    assert bad == 0
    if sheet_path:
        pics = [g.render(recs[int(i)]) for i in idx[:n_sheet]]
        g.sheet(pics).save(sheet_path)
        print(f"sheet of {len(pics)} records written")


def fetch(root: Path, source: str, n: int):
    from huggingface_hub import HfApi, hf_hub_download
    repo = g.SOURCES[source]["repo"]
    token = os.environ.get("HF_TOKEN") or Path("~/.config/open-pi/hf_token").expanduser().read_text().strip()
    api = HfApi(token=token)
    shards = sorted(Path(f).stem for f in api.list_repo_files(repo, repo_type="dataset")
                    if f.startswith(f"{g.BASE}/reports/") and Path(f).stem.startswith(source))[:n]
    for s in shards:
        for rel in (f"{g.BASE}/records/{s}.parquet", f"{g.BASE}/images/{s}.tar"):
            hf_hub_download(repo, rel, repo_type="dataset", local_dir=root, token=token)
    print(f"fetched {len(shards)} shards of {source}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", default="", help="source whose first shards to download into $OPI_GROUNDING_ROOT")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--sheet", default="")
    args = ap.parse_args()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"pass  {t.__name__}")
    root = os.environ.get("OPI_GROUNDING_ROOT")
    if root:
        if args.fetch:
            fetch(Path(root), args.fetch, args.shards)
        real_check(Path(root), args.sheet or None)
