# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "scikit-learn==1.7.2", "pytest"]
# ///
"""Tests of junk_text.py (instructions that are not a task) and of the camera faults of the community sets, and of the loader's use of both.
No network, no GPU. Run from the repo root: uv run stages/06-v2-data/test_junk_text.py"""
from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "00-set-the-table" / "data")]
import junk_text as J  # noqa: E402

BAD = ["video frames not showing", "none of the images loaded in this task", "N/A - images did not load", "no action", "Not action.", "nothing", "not moving anything",
       "the robotic arm did not move", "its doing nothing", "there is no change in the image", "kfghuyti", "7210-2199-5955-2055-534", "9", "l vjn,vcdas", "t", ",ove t",
       "https://www.youtube.com/watch?v=jwa5hjl4dv0", "what did the robot arm do?", "put the", "unsure", "free ****", "poor quality images",
       # Bridge's test_env split
       "bmbfbbfgjjg", "gyhezriuo", "Look at the sequence of images, which progresses from left", "Description", "Naturals", "no move",
       # not in the two sets, but the same complaints
       "no video", "the video is not loading", "videos did not load", "Images not loaded.", "no motion", "the robot is not moving", "it doesn't move anything", "nothing happened",
       "none", "null", "n/a", "???", "https://example.org/x"]
# real tasks of the two sets that hold the same words, or look odd
GOOD = ["move something", "put the pot on the stove", "move the green bowl to the left (action not fully visible)", "repeat the same action for the other cup", "try to open the drawer",
        "process the remote", "place the yellow image on top of the cloth", "holding nothing open the draw", "lever vertical to front", "right pepper shaker", "end effector reaching corn",
        "upright basil bottle cardboard fence", "ut the blue figure on the top edge of the cloth", "pu the marker inside the cup", "put the red spoon no the bottom left burner",
        "famindrana lovia", "mamindra zavatra tsy fantatra", "mandamina", "abriu a gaveta", "cierra la gaveta", "le bras du robot souleve et poser la marmite sur le feu",
        "robot unfolded from center to bottom right", "the robot arm moves the pan near the knife and spoon", "move the robotic arm with a gripper to the right and then to the left",
        "fold the cloth from top left to bottom right with blue figure inside", "pick up the spatula and put it down\" (does not mention the locations of the objects)",
        "unfold", "arrange items", "cooking the food", "yellow duck in the draw", "touch the cloth", "stand the cylinder", "the clamp is between the boxes", "open lid", "move napkin",
        "place the picture frame on the table", "remove the clip from the paper", "turn off the video player", "press no on the screen", "write the number 1 on the board",
        "move the blank card to the left", "change the position of the white container to stand upright", "spell the word 'nine'", "put nothing but the cup in the bowl",
        "move left", "no, move the cup", "look at the clock", "natural sponge to the left", "move the description card",
        "make sure the robot does not touch the cup and pick up the spoon", "left click the mouse", "do not spill the water while moving the cup"]


def test_junk():
    assert [t for t in BAD if not J.junk(t)] == []
    assert [(t, J.junk(t)) for t in GOOD if J.junk(t)] == []
    assert J.junk("") is None and J.junk(None) is None                                   # no text is not a junk text
    assert set(J.listed().values()) == {"no pictures", "nothing happens", "mash", "not a task"} and all(J._norm(t) == t and J.junk(t) for t in J.listed())
    assert J.split_texts(["no action", "Close the door.", "not action"]) == (["Close the door."], ["no action", "not action"])


def test_loader_droid(tmp_path):
    """An episode keeps its real instructions; it leaves when it has none. Other sources are not touched."""
    from test_v2_fixes import eef_episode, make_store, opts
    from v2_frames import V2Frames
    root = tmp_path
    texts = [["no action"], ["not action", "close the door"], ["open the door", "t"], ["put the cup down"]]
    for name in ("droid", "roboarena_fail"):
        make_store(root, name, [eef_episode(30) for _ in texts])
        p = root / name / "meta" / "episodes.parquet"
        t = pq.read_table(p)
        order = t["episode"].to_pylist()
        for c, v in (("instructions", [texts[e] for e in order]), ("instruction", [texts[e][0] for e in order])):
            t = t.set_column(t.column_names.index(c), t.schema.field(c), pa.array(v, t.schema.field(c).type))
        pq.write_table(t, p)
    out = io.StringIO()
    with redirect_stdout(out):
        f = V2Frames("droid", "train", root=root, options=opts())
        g = V2Frames("roboarena_fail", "train", root=root, options=opts())
    assert f.instructions == {1: ["close the door"], 2: ["open the door"], 3: ["put the cup down"]} and f.junk_drops == 1
    assert f.task[1] == "close the door" and set(f.ep_len) == {1, 2, 3} and "1 episodes left out" in out.getvalue() and "2 more" in out.getvalue()
    assert set(g.ep_len) == {0, 1, 2, 3} and g.junk_drops == 0


def test_bridge(tmp_path):
    from test_v2_fixes import bridge_v1_store
    ep = lambda k, text, split="train", src="bridge_teleop": dict(episode_index=k, src=src, instruction=text, has_instruction=bool(text), length=12, split=split)
    bridge_v1_store(tmp_path, [ep(0, "put the pot on the stove"), ep(1, "video frames not showing"), ep(2, "nothing", "val"), ep(3, ""), ep(4, "kfghuyti", src="bridge_scripted"),
                               ep(5, "mandamina")])
    table = tmp_path / "datasets" / "bridge_jpeg" / "meta" / "episode_table.parquet"
    assert J.bridge_junk(table, "train") == {1: "no pictures"} and J.bridge_junk(table, "val") == {2: "nothing happens"}
    from loader import BridgeFrames
    f = BridgeFrames("train", root=tmp_path, without=J.bridge_junk(table, "train"))
    assert set(f.ep.tolist()) == {0, 5} and f.left_out == (1, 12)


FAULTS = {"so100_v1": {"Chojins/chess_game_001_blue_stereo", "Chojins/chess_game_001_red_stereo"}, "so100_v2": {"Gano007/so100_second", "jlitch/so100multicam3", "jlitch/so100multicam6", "jlitch/so100multicam7", "speedyyoshi/so100_grasp_pink_block"},
          "so100_v3": {"EGLima/pen_task_v5", "cerealkiller2527/so101_rayban_quality_assessment_001", "marmau2/record_pick01"}}


def test_camera_faults(tmp_path):
    """The 10 sets leave a store packed from today's cameras, whatever the text check says; the manifest and the packed cameras stay valid."""
    import v2_frames as F
    from sources import camera_check, camera_faults, manifest_rows
    from test_v2_fixes import episode, make_store, opts
    assert {s: set(camera_faults(s)) for s in FAULTS} == FAULTS
    man = {(r["source"], r["set"]): r for r in manifest_rows(keep_only=False)}
    assert all(man[s, x]["keep"] == "yes" and man[s, x]["main_camera"] == camera_check()[s, x]["main_camera"] for s in FAULTS for x in FAULTS[s])
    root = tmp_path
    names = sorted(FAULTS["so100_v3"]) + ["u/new"]
    make_store(root, "so100_v3", [episode(41, set_name=n) for n in names])
    for rules in ("ivy", ""):
        out = io.StringIO()
        with redirect_stdout(out):
            f = F.V2Frames("so100_v3", "train", root=root, options=opts(so100_sets=rules), labels="off")
        assert set(f.ep_len) == {3} and f.camera_drops == 3 and "3 episodes left out, their packed camera is no good" in out.getvalue(), out.getvalue()


def test_chojins(tmp_path):
    """The 1,171 episodes of Chojins's chess sets whose packed picture is the gripper camera's never load, in train or val, although
    so100_calib.py's file of 26 December says keep of all four sets (the old one called them unsure, which hid them); the 382 with a
    scene view do, and 4 leftovers of one row do not."""
    import json

    import so100_calib as K
    import v2_frames as F
    from sources import camera_faulty
    from test_v2_fixes import episode, make_store, opts
    held = {"blue_stereo": 10, "red_stereo": 7}
    sets = dict(zip(("Chojins/chess_game_000_white_red", "Chojins/chess_game_001_blue_stereo", "Chojins/chess_game_001_red_stereo", "Chojins/chess_game_009_white"),
                    (103, 577, 535, 342)))
    pic = [episode(1)["frames"][0]] * 3
    eps = [episode(3, set_name=s, frames=pic, split="val" if k < next((v for x, v in held.items() if s.endswith(x)), 1) or k in (n - 1, n // 2) else "train")
           for s, n in sets.items() for k in range(n)]
    d = make_store(tmp_path, "so100_v1", eps) / "so100_v1"
    t = pq.read_table(d / "meta" / "episodes.parquet").to_pylist()
    start = {s: next(r["episode"] for r in t if r["set"] == s) for s in sets}
    t = [dict(r, src_episode=r["episode"] - start[r["set"]]) for r in t]                # numbered within the uploader's set, as pack_v2 does
    pq.write_table(pa.Table.from_pylist(t), d / "meta" / "episodes.parquet")
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps(K.document(1, {f"so100_v1/{s}": dict(verdict="keep") for s in sets})))
    # as looked at on 26 December; 4 one-row leftovers of another arm (000: 1, 009: 3) are inside the two ranges
    gripper = {r["episode"] for r in t if "stereo" in r["set"] or r["set"].endswith("000_white_red") and r["src_episode"] >= 51 or r["set"].endswith("009_white") and r["src_episode"] >= 331}
    leftovers = {start[s] + k for s, ks in (("Chojins/chess_game_000_white_red", (57,)), ("Chojins/chess_game_009_white", (334, 338, 340))) for k in ks}
    assert len(gripper - leftovers) == 1171 and leftovers < gripper
    for rules in ("ivy", ""):
        seen, dropped = set(), 0
        for split in ("train", "val"):
            with redirect_stdout(io.StringIO()) as said:
                f = F.V2Frames("so100_v1", split, root=tmp_path, options=opts(calib=str(calib), so100_sets=rules), labels="off")
            assert f.calib["unsure_sets"] == f.calib["bad_sets"] == f.calib["unknown"] == 0
            seen, dropped = seen | set(f.ep_len), dropped + f.camera_drops
            assert "their packed camera is no good" in said.getvalue()
        assert not seen & gripper and dropped == len(gripper) == 1175
        assert rules or seen == {r["episode"] for r in t} - gripper and len(seen) == 382
    assert camera_faulty("so100_v2", ["Chojins/chess_game_009_white"], [335]) == [False]                    # that source's set of the name is another


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
