# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "scikit-learn==1.7.2", "pytest"]
# ///
"""Tests of episode_fixes.py (faults of single episodes in the two-arm sets, the YAM value pairs and Human-1M) and of the loader's and the
embedder's use of it. No network, no GPU, made-up stores. Run from the repo root: uv run stages/06-v2-data/test_episode_fixes.py"""
from __future__ import annotations

import collections
import csv
import io
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "00-set-the-table" / "data")]
import episode_fixes as EF  # noqa: E402

OK = "put the red block in the bowl"


def rows():
    with open(EF.FILE, newline="") as f:
        return list(csv.DictReader(f))


def pick(source, why, k=0):
    """The k-th row of the list for a source and a reason."""
    return [r for r in rows() if (r["source"], r["why"]) == (source, why)][k]


def store(root, source, eps, n=40, extra=None):
    """A made-up store. eps: (src_episode, instruction, source_task, split) each; extra: {column: values}."""
    import test_bimanual as TB
    import test_yam as TY
    from test_v2_fixes import make_store, make_text_table
    make = (lambda i, sp: TB.pose_episode(n, seed=i, split=sp)) if source == "agibot" else (lambda i, sp: TY.yam_episode(*TY.walk(n, i), split=sp))
    make_store(root, source, [make(i, e[3]) for i, e in enumerate(eps)])
    p = root / source / "meta" / "episodes.parquet"
    t = pq.read_table(p)
    put = lambda t, c, v: t.set_column(t.column_names.index(c), c, v) if c in t.column_names else t.append_column(c, v)
    t = put(t, "src_episode", pa.array([int(e[0]) for e in eps], t.schema.field("src_episode").type))
    t = put(t, "instruction", pa.array([e[1] for e in eps]))
    t = put(t, "instructions", pa.array([[e[1]] for e in eps]))
    if source == "agibot":
        t = put(t, "source_task", pa.array([e[2] for e in eps]))
    for c, v in (extra or {}).items():
        t = put(t, c, pa.array(v))
    pq.write_table(t, p)
    make_text_table(root / source)
    return root


def load(root, source, split="train"):
    from load_options import LoadOptions
    from v2_frames import V2Frames
    out = io.StringIO()
    with redirect_stdout(out):
        f = V2Frames(source, split, root=root, options=LoadOptions())
    return f, out.getvalue()


def of(r, split="train"):
    return (r["src_episode"], r["instruction"], r["source_task"], split)


# ---------------------------------------------------------------- the list

def test_the_list():
    rs = rows()
    assert collections.Counter((r["source"], r["fix"], r["why"]) for r in rs) == {
        ("fineart", "drop", "drift"): 52, ("fineart", "drop", "twice"): 70, ("fineart", "drop", "wrong task"): 1,
        ("agibot", "arm", "right arm works"): 477, ("agibot", "drop", "wrong arm"): 30,
        ("yam_abc", "skip", "arm does not follow"): 227, ("yam_abc", "drop", "wrong task"): 1,
        ("yam_molmoact", "drop", "wrong task"): 12, ("robocolosseum_yam", "drop", "false win"): 2, ("robocolosseum_yam", "drop", "pair of a false win"): 2}
    key = lambda r: (r["source"], r["source_task"], r["src_episode"])
    assert len({key(r) for r in rs if r["fix"] != "skip"}) == sum(r["fix"] != "skip" for r in rs)       # one fix an episode
    skips = [r for r in rs if r["fix"] == "skip"]
    assert len({key(r) for r in skips}) == 198 and all(0 <= int(r["first"]) and int(r["last"]) - int(r["first"]) >= 8 for r in skips)     # 1.6 s at 5 Hz
    assert all(r["instruction"].strip() for r in rs) and all((r["source_task"] != "") == (r["source"] == "agibot") for r in rs)
    arms = [r for r in rs if r["fix"] == "arm"]
    assert {r["source_task"] for r in arms} == {"508"} and all("left arm" in r["instruction"] and "right arm" not in r["instruction"] for r in arms)
    assert len(EF.FINEART_SWAPPED_WRISTS) == 36
    assert not EF.FINEART_SWAPPED_WRISTS & {int(r["src_episode"]) for r in rs if r["source"] == "fineart"}       # a swapped episode is not a dropped one


def test_agibot_text():
    f = EF.agibot_text
    assert f("grasp the left arm with red canvas tote bag") == "grasp the red canvas tote bag with the left arm"
    assert f("Grasp the right arm with the red bag.") == "grasp the red bag with the right arm"
    assert f("grasp the left arm with the left hand") is None and f("grasp the left arm with the right gripper") is None
    assert f("pick up a var:g1qv from the shelf") is None and f("pick up the variable: item with the left arm") is None
    for t in ("grasp the red bag with the left arm", "pick up the variable resistor", "Pick up the cup.", "solve for the var"):
        assert f(t) == t
    assert f(f("grasp the left arm with red canvas tote bag")) == f("grasp the left arm with red canvas tote bag")


def test_steps_off_task():
    f = EF.steps_off_task
    assert f("pick out the oranges", ["pick up lemon", "place lemon"]) and not f("pick out the oranges", ["pick up lemon", "take the orange"])
    assert not f("sort the berries", ["pick up a berry"]) and not f("fold the shirt", []) and not f("folding a towel", ["fold in half"])
    # one or many of a thing is the same thing
    for one, many in (("plate", "plates"), ("shoe", "shoes"), ("glass", "glasses"), ("box", "boxes"), ("berry", "berries"), ("clothes", "cloth")):
        assert not f(f"wash the {many}", [f"pick up {one}"]) and not f(f"wash the {one}", [f"pick up {many}"]), one
    assert f("place the lemons into the box", ["pick up the lime"])
    assert f("fold the shirt", ["put it on the table with both hands"])                  # words that name nothing do not count


# ---------------------------------------------------------------- the loader

def test_fineart_drops(tmp_path):
    """Drift, a recording twice and a wrong task leave, in either split; the same number with another text is not that episode."""
    d, w, x, y = pick("fineart", "drift"), pick("fineart", "twice"), pick("fineart", "wrong task"), pick("fineart", "drift", 1)
    root = store(tmp_path, "fineart", [of(d), of(w), of(x), (y["src_episode"], OK, "", "train"), (7, OK, "", "train"), of(pick("fineart", "drift", 2), "val"), (8, OK, "", "val")])
    f, out = load(root, "fineart")
    assert set(f.ep_len) == {3, 4} and f.episode_fixes == {"drift": 1, "twice": 1, "wrong task": 1}
    assert "drift 1, twice 1, wrong task 1" in out and "WARNING" in out and "119 episodes" in out, out
    v, _ = load(root, "fineart", "val")
    assert set(v.ep_len) == {6} and v.episode_fixes == {"drift": 1}


def wrists(root, source, eps, n, pair):
    """Wrist pictures, the left camera's dark and the right one's light: both in one (the old layout), or two sidecars."""
    from PIL import Image
    from test_v2_fixes import make_wrist
    noise = np.random.default_rng(0).integers(-30, 31, (8, 8, 3))

    def jpeg(im):
        b = io.BytesIO()
        Image.fromarray(im.clip(0, 255).astype(np.uint8)).save(b, format="JPEG", quality=95)
        return b.getvalue()
    dark, light = 60 + noise, 190 + noise
    both = np.concatenate([dark[:, :4], light[:, :4]], 1)
    for folder, im in ((("wrist_left", dark), ("wrist_right", light)) if pair else (("wrist", both),)):
        make_wrist(root / source, {(e, r): jpeg(im) for e in range(eps) for r in range(n)}, folder=folder)


@pytest.mark.parametrize("pair", (False, True))
def test_fineart_wrists(tmp_path, pair):
    """The loader turns the two views of each of the 36 episodes, in both splits and both wrist layouts, and of no other one."""
    from v2_frames import V2Source
    s = sorted(EF.FINEART_SWAPPED_WRISTS)
    near = [e for e in range(min(s) - 1, max(s) + 2) if e not in s][:6]                 # their neighbours in the source
    eps = [(e, OK, "", "val" if k % 9 == 8 else "train") for k, e in enumerate([*s, *near])]
    root = store(tmp_path, "fineart", eps, n=12)
    wrists(root, "fineart", len(eps), 12, pair)

    def dark_left(f, i):
        v = f.wrist_images(i)
        assert list(v) == ["wrist_left_image", "wrist_right_image"]
        a, b = v["wrist_left_image"].mean(), v["wrist_right_image"].mean()
        assert min(a, b) < 90 and max(a, b) > 160
        return bool(a < b)
    seen = {}
    for split in ("train", "val"):
        f, out = load(root, "fineart", split)
        for e in f.ep_len:
            seen[eps[e][0]] = {dark_left(f, f.ep_start[e] + r) for r in (0, 11)}
        n = sum(eps[e][0] in EF.FINEART_SWAPPED_WRISTS for e in f.ep_len)
        assert f.episode_fixes == {"left and right wrist view swapped back": n} and f"swapped back {n}" in out
    assert seen == {**{e: {False} for e in s}, **{e: {True} for e in near}} and len(seen) == 42
    f, _ = load(root, "fineart")
    if pair:                                             # what a sample shows (an old picture's halves are made 256 wide, not a made-up store's 8)
        with redirect_stdout(io.StringIO()):
            x, y = V2Source(f, wrist=True).get(0), V2Source(f, wrist=True).get(f.ep_start[36])
        assert x["wrist_left_image"].mean() > x["wrist_right_image"].mean() and y["wrist_left_image"].mean() < y["wrist_right_image"].mean()
        # one camera without a picture: the other one changes its name too
        f.wrist_ok[:, 0] = False
        assert list(f.wrist_images(f.ep_start[0])) == ["wrist_left_image"] and list(f.wrist_images(f.ep_start[36])) == ["wrist_right_image"]
        assert f.wrist_images(f.ep_start[0])["wrist_left_image"].mean() > 160
    # another source with the same numbers is left alone
    assert EF.swapped_wrists("yam_abc", pq.read_table(root / "fineart" / "meta" / "episodes.parquet")) == frozenset()


def test_the_packer_keeps_the_sources_order():
    """New wrist pictures are held against the old ones, so the plan never turns a pair; only the loader does."""
    import bimanual as B
    eps = [dict(src_episode=e, length=900, fps=30.0, instructions=[OK], data="d", video="v", t0=0.0, wrist=[("l", 1.0), ("r", 2.0)]) for e in (5, *sorted(EF.FINEART_SWAPPED_WRISTS))]
    assert [x["wrist"] for x in B.make_units("fineart", eps)] == [[("l", 1.0), ("r", 2.0)]] * 37


def test_agibot(tmp_path):
    a, w = pick("agibot", "right arm works"), pick("agibot", "wrong arm")
    eps = [of(a), of(w), (3, "grasp the left arm with the red bag", "9", "train"), (4, "grasp the left arm with the left hand", "9", "train"), (5, "pick up a var:g1qv", "9", "train"),
           (6, "pick up the cup with the left arm", "9", "train"), (a["src_episode"], a["instruction"], "9", "train"), (7, "pick up a var:x", "9", "val"), (8, OK, "9", "val")]
    root = store(tmp_path, "agibot", eps)
    f, out = load(root, "agibot")
    want = {0: a["instruction"].replace("left arm", "right arm"), 2: "grasp the red bag with the left arm", 5: eps[5][1], 6: a["instruction"]}      # 6: that number in another task
    assert {e: v for e, v in f.instructions.items()} == {e: [t] for e, t in want.items()} and set(f.ep_len) == set(want)
    assert "right arm" in want[0] and "left" not in f.task[0]
    assert f.episode_fixes == {"arm put right": 1, "wrong arm": 1, "text put right": 1, "broken text": 2} and "broken text 2" in out
    v, _ = load(root, "agibot", "val")
    assert set(v.ep_len) == {8}
    # the texts a draw shows need embeddings: a table of the stored texts is refused, one of text_embed.store_texts has them all
    import text_embed as E
    import v2_frames as F
    from test_v2_fixes import make_text_table
    with pytest.raises(SystemExit, match="no cached embedding"):
        F.require_text_rows(f)
    texts = E.store_texts(root / "agibot")
    assert set(f.shown_texts()) | set(v.shown_texts()) | {eps[0][1]} <= set(texts)
    make_text_table(root / "agibot")
    m = root / "agibot" / "meta"
    pq.write_table(pa.table({"row": pa.array(range(len(texts)), pa.int32()), "instruction": texts}), m / f"{F.TEXT_TABLE}.parquet")
    np.save(m / f"{F.TEXT_TABLE}.npy", np.ones((len(texts), 768), np.float32))
    assert set(f.shown_texts()) <= set(F.require_text_rows(f)[1])


def test_yam_abc(tmp_path):
    """Rows where the arm does not follow, and "trim" segments, start no chunk, beside the "mistake" rows; the episode and its length stay."""
    x = next(r for r in rows() if r["fix"] == "skip" and int(r["last"]) < 60 and int(r["first"]) > 20)
    lo, hi = int(x["first"]), int(x["last"])
    eps = [of(x), of(pick("yam_abc", "wrong task")), (3, OK, "", "train"), (4, OK, "", "train")]
    extra = dict(skip_rows=[[2, 4], [], [], []], subtask_rows=[[0], [0], [0, 30, 50], [0]], subtasks=[["a"], ["a"], ["a", "Trim.", "b"], ["trim it"]])
    root = store(tmp_path, "yam_abc", eps, n=80, extra=extra)
    f, out = load(root, "yam_abc")
    assert set(f.ep_len) == {0, 2, 3} and all(n == 80 for n in f.ep_len.values())
    drawn = lambda e: set(f.stored_row[f.sample_rows[f.ep[f.sample_rows] == e]].tolist())
    h = f.horizon
    off = lambda *runs: {r for a, b in runs for r in range(max(0, a - h + 1), b)}
    assert drawn(0) == set(range(80)) - off((2, 4), (lo, hi)) and drawn(2) == set(range(80)) - off((29, 51)) and drawn(3) == set(range(80))
    assert f.episode_fixes == {"wrong task": 1, "arm does not follow (rows skipped)": 1, '"trim" (rows skipped)': 1} and "not to be trained on" in out
    # a store without the column gets it
    root = store(tmp_path / "b", "yam_abc", [of(x), (3, OK, "", "train")], n=80)
    f, _ = load(root, "yam_abc")
    assert drawn(0) == set(range(80)) - off((lo, hi)) and drawn(1) == set(range(80))


def test_trim_in_the_packer():
    import yam as Y
    assert Y.segments([0.0, 2.1, 4.0], ["Pick up the cup.", "Trim.", "Put it down."], 300) == ([0, 20], ["Pick up the cup.", "Put it down."], [10, 20])
    assert Y.segments([0.0, 2.0, 4.0], ["mistake", "trim", "Put it down."], 300)[2] == [0, 20]           # neighbours are joined
    assert Y.segments([0.0], ["trim the paper"], 60) == ([0], ["trim the paper"], [])
    # the loader's rows, from the packed row of the label, hold the packer's
    assert EF.trimmed([0, 10, 20], ["a", "trim", "b"], 50) == [9, 21] and EF.trimmed([0, 10], ["a", "trim"], 11) == [9, 11] and EF.trimmed([0], ["a"], 9) == []


def test_yam_molmoact_and_pairs(tmp_path):
    r = pick("yam_molmoact", "wrong task")
    f, _ = load(store(tmp_path, "yam_molmoact", [of(r), (1, OK, "", "train")]), "yam_molmoact")
    assert set(f.ep_len) == {1} and f.episode_fixes == {"wrong task": 1}
    # a false win goes with its partner, so wins and failures stay even
    from collections import Counter
    rs = [r for r in rows() if r["source"] == "robocolosseum_yam"]
    et = pa.table(dict(episode=[0, 1, 2, 3, 4], src_episode=[int(r["src_episode"]) for r in rs] + [10 ** 6], split=["train"] * 5, instruction=[r["instruction"] for r in rs] + [OK],
                       instructions=[[r["instruction"]] for r in rs] + [[OK]]))
    t, done, lost = EF.apply("robocolosseum_yam", et)
    assert t["episode"].to_pylist() == [4] and Counter({k: len(v) for k, v in done.items()}) == {"false win": 2, "pair of a false win": 2} and lost == 0


def test_human1m(tmp_path):
    """Steps that name nothing of the task go, and the task stays; steps that do stay."""
    import stats_v2
    import test_human1m as TH
    d = TH.store(tmp_path)
    with redirect_stdout(io.StringIO()):
        stats_v2.human_pose_stats(tmp_path)
    p = d / "meta" / "episodes.parquet"
    t = pq.read_table(p)
    was = load(tmp_path, "human1m_studio")[0]
    assert was.step_texts[0] and was.off_steps == 0
    texts = ["pick out the oranges", *t["instruction"].to_pylist()[1:]]
    for c, v in (("instruction", texts), ("instructions", [[x] for x in texts]), ("subtasks", [["", "pick up lemon", "place lemon"], [], []])):
        t = t.set_column(t.column_names.index(c), t.schema.field(c), pa.array(v, t.schema.field(c).type))
    pq.write_table(t, p)
    f, out = load(tmp_path, "human1m_studio")
    assert f.step_texts[0] == [] == f.step_rows[0] and f.off_steps == 1 and "lose their step texts" in out
    assert {f.human_text(r, d) for r in (0, 6, 25) for d in range(20)} == {("pick out the oranges", None)}
    assert "pick up lemon" not in f.shown_texts() and f.ep_len == was.ep_len and f.sample_rows.tolist() == was.sample_rows.tolist()


def test_other_sources_are_left_alone(tmp_path):
    """One arm: the table is the very same object, whatever its numbers and texts are."""
    from test_v2_fixes import eef_episode, make_store
    make_store(tmp_path, "droid", [eef_episode(30, text="grasp the left arm with the left hand"), eef_episode(30)])
    et = pq.read_table(tmp_path / "droid" / "meta" / "episodes.parquet")
    assert EF.apply("droid", et)[0] is et and EF.apply("droid", et)[1:] == ({}, 0)
    f, out = load(tmp_path, "droid")
    assert set(f.ep_len) == {0, 1} and f.episode_fixes == {} and f.wrists_swapped == frozenset() and "episode_fixes" not in out


def test_twice_is_once():
    """The repairs of texts and the drops, done again, change nothing."""
    a = pick("agibot", "right arm works")
    texts = [a["instruction"], "grasp the left arm with the red bag", "pick up a var:x"]
    et = pa.table(dict(episode=[0, 1, 2], src_episode=[int(a["src_episode"]), 1, 2], source_task=[a["source_task"], "9", "9"], split=["train"] * 3, instruction=texts,
                       instructions=[[t] for t in texts]))
    one, done, _ = EF.apply("agibot", et)
    two, more, _ = EF.apply("agibot", one)
    assert len(one) == 2 and done and two.equals(one) and more == {} and one.schema.equals(et.schema)


def test_the_modal_images_have_it(tmp_path):
    """The packing apps copy this whole folder: with the folder alone the module imports and finds its list."""
    for app in ("bimanual_modal.py", "yam_modal.py"):
        assert "add_local_dir" in (HERE / app).read_text(), app
    for f in ("episode_fixes.py", "episode_fixes.csv"):
        shutil.copy(HERE / f, tmp_path / f)
    p = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); import episode_fixes as E; print(sum(len(v) for v in E.listed().values()))", str(tmp_path)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0 and int(p.stdout) == 477 + 30 + 123 + 199 + 12 + 4, p.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
