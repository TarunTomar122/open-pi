# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "scikit-learn==1.7.2", "pytest"]
# ///
"""Tests of the single-arm data fixes of 26 December: episode_faults.py and its lists, Hydra's late main camera, the true turn of
an arm action (convert.py), the filter's spike and duplicate rules, Bridge's v2 switches, the mix without Taco Play. Made-up stores only.

  uv run stages/06-v2-data/test_episode_faults.py
"""
import collections
import csv
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "00-set-the-table" / "data")]
import convert as C  # noqa: E402
import episode_faults as E  # noqa: E402
from test_v2_fixes import bridge_v1_store, eef_episode, episode, jpeg, make_store, make_wrist, opts  # noqa: E402

HEAD = "source,episode,split,fault,n_rows,set,detail\n"


@pytest.fixture
def lists(tmp_path, monkeypatch):
    """lists(rows): the module reads these rows instead of its two files."""
    def use(*rows):
        p = tmp_path / f"faults-{len(list(tmp_path.glob('faults-*')))}.csv"
        p.write_text(HEAD + "".join(r + "\n" for r in rows))
        monkeypatch.setattr(E, "FILES", (p,))
    return use


def frames(source, root, split="train", **kw):
    from v2_frames import V2Frames
    out = io.StringIO()
    with redirect_stdout(out):
        f = V2Frames(source, split, root=root, options=opts(**{k: v for k, v in kw.items() if k not in ("labels", "mismatched")}), labels=kw.get("labels"),
                     mismatched=kw.get("mismatched"))
    f.log = out.getvalue()
    return f


def set_texts(root, source, texts):
    p = root / source / "meta" / "episodes.parquet"
    t = pq.read_table(p)
    for c, v in (("instructions", texts), ("instruction", [x[0] for x in texts])):
        t = t.set_column(t.column_names.index(c), t.schema.field(c), pa.array(v, t.schema.field(c).type))
    pq.write_table(t, p)


def test_the_lists():
    """What the audits confirmed, as the files say it; one copy of every pair stays and the lists never drop it for something else."""
    rows = {s: E.rows(s) for s in E._read(tuple(E.FILES))}
    n = {s: dict(collections.Counter(r["fault"] for r in v)) for s, v in rows.items()}
    assert n["fractal"] == {"duplicate": 492, "no_reward": 3863} and n["bc_z"] == {"duplicate": 2962}, n
    assert n["hydra"] == {"stale_start": 362, "no_wrist": 6} and {int(r["detail"]) for r in rows["hydra"] if r["fault"] == "stale_start"} == {1, 2, 3}
    assert n["droid"]["dark"] == 34 and n["droid"]["duplicate"] == 95 and len({r["episode"] for r in rows["droid"] if r["fault"] == "bad_phrase"}) == 758
    assert n["molmoact_household"] == {"no_wrist": 131, "duplicate": 69, "bad_phrase": 508} and n["molmoact_tabletop"] == {"duplicate": 29, "bad_phrase": 137}
    assert n["bridge"] == {"duplicate": 95, "wrong_text": 44, "state_jump": 3} and n["bridge_ivy"] == {"duplicate": 13}
    so = [r for s in ("so100_v1", "so100_v2", "so100_v3") for r in rows[s]]
    sets = lambda f: {r["set"] for r in so if r["episode"] is None and r["fault"] == f}
    assert len(sets("staged_failure")) == 6 and all(s.startswith("sixpigs1/") and s.endswith("_error") for s in sets("staged_failure"))
    assert len(sets("wrong_rate")) == 19 and all(s.startswith("lt-s/rsj2025_") for s in sets("wrong_rate"))
    assert sum(r["fault"] == "duplicate" for r in so) == 271 and not any("Chojins" in r["set"] for r in so)
    # 79 frozen, 10 + 120 of the scene, and one whole set of 20
    assert sum(r["fault"] == "no_wrist" and r["episode"] is not None for r in so) == 79 + 130 and sets("no_wrist") == {"vicwu666/so100_test2"}
    drop = {(s, r["episode"]) for s, v in rows.items() for r in v if r["fault"] in E.DROP and r["episode"] is not None}
    with open(E.FILES[0], newline="") as f:
        copies = [r for r in csv.DictReader(f) if r["fault"] == "duplicate"]
    for r in copies:
        s, _, e = r["detail"].removeprefix("of ").partition("/")
        assert (s, int(e)) not in drop, r
    assert {r["split"] for r in copies} == {"train"}          # of a pair across the splits the validation copy stays
    assert len({(r["source"], r["episode"]) for r in copies}) == len(copies) == 492 + 2962 + 95 + 69 + 29 + 95 + 13 + 271


def test_rows_hold_for_one_packing(lists):
    lists("droid,1,train,dark,30,,", "droid,2,train,dark,30,,", "droid,9,train,dark,30,,", "so100_v1,0,train,no_wrist,40,u/a,frozen",
          "so100_v1,,,wrong_rate,,u/b,")
    f = E.Faults("droid", {0: 30, 1: 30, 2: 31, 3: 30})
    assert f.drop == {1: "dark"} and (f.listed, f.unknown) == (3, 1)          # 2 has another length; 9 is past a small pack's end
    assert E.Faults("droid", {1: 30, 2: 30, 12: 5}).unknown == 1              # 9 is missing in the middle
    f = E.Faults("so100_v1", {0: 40, 1: 9, 2: 9}, {0: "u/other", 1: "u/b", 2: "u/b"})
    assert f.drop == {1: "wrong_rate", 2: "wrong_rate"} and not f.no_wrist and f.unknown == 1
    lists("droid,1,train,odd,30,,")
    with pytest.raises(ValueError, match="unknown fault"):
        E.rows("droid")


def test_loader_drops(tmp_path, lists):
    """Listed episodes and phrases leave the store in both splits, t_ref and the value tasks included; nothing else does."""
    root = make_store(tmp_path / "v2", "droid", [eef_episode(30, split="val" if k == 5 else "train") for k in range(6)])
    set_texts(root, "droid", [["lift it"], ["move it left", "move it right", "move it"], ["open it", "close it"], ["push it"], ["grasp it"], ["turn it"]])
    lists("droid,0,train,dark,30,,", "droid,1,train,bad_phrase,30,,move it left", "droid,1,train,bad_phrase,30,,move it right",
          "droid,2,train,bad_phrase,30,,open it", "droid,2,train,bad_phrase,30,,close it", "droid,5,val,duplicate,30,,of droid/3")
    f = frames("droid", root)
    assert f.instructions == {1: ["move it"], 3: ["push it"], 4: ["grasp it"]} and f.task[1] == "move it" and set(f.t_ref) == {1, 3, 4}
    assert f.fault_drops == {"bad_phrase": 1, "dark": 1} and f.phrase_drops == 1 and not f.quality_problems and "listed faults leave out 2 episodes" in f.log
    from v2_frames import EmptySplit
    with pytest.raises(EmptySplit):
        frames("droid", root, "val")
    lists("droid,0,train,dark,31,,")
    f = frames("droid", root)
    assert set(f.ep_len) == {0, 1, 2, 3, 4} and len(f.quality_problems) == 1 and "another packing" in f.quality_problems[0]
    lists()
    assert not frames("droid", root).log.count("listed faults")


def test_sets_leave(tmp_path, lists):
    root = make_store(tmp_path / "v2", "so100_v2", [episode(41, set_name=s) for s in ("u/a", "sixpigs1/so100_pull_cube_error", "u/b", "u/b")])
    lists("so100_v2,,,staged_failure,,sixpigs1/so100_pull_cube_error,", "so100_v2,3,train,duplicate,41,u/b,of so100_v1/9")
    f = frames("so100_v2", root, labels="off")
    assert set(f.ep_len) == {0, 2} and f.fault_drops == {"staged_failure": 1, "duplicate": 1}


def test_a_listed_episode_that_left_before(tmp_path, lists):
    """An episode that the reasoning labels leave out and the lists name too is still in the store: no unknown one, which would stop train.py
    (the so100_v1 of the 4B rehearsal, 27 December). One of another set stays unknown."""
    root = make_store(tmp_path / "v2", "so100_v2", [episode(41, set_name=s) for s in ("u/a", "u/a", "u/b", "u/b")])
    said = {k: str(pq.read_table(root / "so100_v2" / "meta" / "episodes.parquet")["instruction"][k]) for k in (1, 3)}
    lists("so100_v2,1,train,duplicate,41,u/a,of so100_v1/9", "so100_v2,3,train,no_wrist,41,u/b,frozen", "so100_v2,2,train,duplicate,41,u/b,of so100_v1/8")
    f = frames("so100_v2", root, labels="off", mismatched=said)
    assert f.mismatched_drops == 2 and set(f.ep_len) == {0} and not f.quality_problems, f.quality_problems
    lists("so100_v2,1,train,duplicate,41,u/c,of so100_v1/9")
    f = frames("so100_v2", root, labels="off", mismatched=said)
    assert len(f.quality_problems) == 1 and "another packing" in f.quality_problems[0]


def test_no_wrist(tmp_path, lists):
    root = make_store(tmp_path / "v2", "molmoact_household", [eef_episode(12) for _ in range(2)])
    make_wrist(root / "molmoact_household", {(e, r): jpeg(90, 20, r) for e in range(2) for r in range(12)})
    lists("molmoact_household,1,train,no_wrist,12,,frozen")
    from v2_frames import V2Source
    f = frames("molmoact_household", root)
    s = V2Source(f, wrist=True)
    assert s.get(3)["has_wrist"] and not any(s.get(i)["has_wrist"] for i in range(f.ep_start[1], len(f))) and f.wrist_ok[:12].all()


def test_chess_wrist(tmp_path):
    """A community set whose wrist view v2_frames.WRIST_DENY_SET hides loads, without that view; the other sets keep theirs."""
    root = make_store(tmp_path / "v2", "so100_v3", [episode(41, set_name=s) for s in ("u/a", "u/chess_game_1")])
    make_wrist(root / "so100_v3", {(e, r): jpeg(90, 20, r) for e in range(2) for r in range(41)})
    f = frames("so100_v3", root, labels="off")
    ok = f.wrist_ok.reshape(len(f), -1).any(1)
    assert set(f.ep_len) == {0, 1} and ok[f.ep == 0].all() and not ok[f.ep == 1].any()


def test_ivy_labels(tmp_path):
    assert [E.weak_label(*x) for x in (("yes", 0.85), ("yes", 0.84), ("no", 0.99), ("unclear", 0.9), ("yes", None))] == [False, True, True, True, True]
    root = make_store(tmp_path / "v2", "bridge_ivy", [eef_episode(20, robot="widowx_bridge", fps=5.0, step=1) for _ in range(4)])
    p = root / "bridge_ivy" / "meta" / "episodes.parquet"
    t = pq.read_table(p).append_column("ivy_completed", pa.array(["yes", "yes", "no", "yes"])).append_column("ivy_confidence", pa.array([0.9, 0.5, 0.95, 0.85]))
    pq.write_table(t, p)
    f = frames("bridge_ivy", root)
    assert set(f.ep_len) == {0, 3} and f.fault_drops == {"weak_label": 2}


def test_hydra_opening_and_late_camera(tmp_path, lists):
    """Row r shows the picture stored with row r + 1, the last its own; the wrist picture, state and action stay. The stale opening rows are
    gone: no sample and no past frame shows them, with the idle trims or without."""
    from v2_frames import V2Source
    n = 24
    shots = [[jpeg(40 + 8 * r) for r in range(n)] for _ in range(2)]
    store = {}
    for name in ("hydra", "fmb"):
        store[name] = make_store(tmp_path / name, name, [eef_episode(n, frames=shots[k]) for k in range(2)])
        make_wrist(store[name] / name, {(e, r): jpeg(40 + 8 * r) for e in range(2) for r in range(n)})
    lists("hydra,1,train,stale_start,24,,3")
    grey = lambda im: int(round((float(np.mean(im)) - 40) / 8))
    f, g = frames("hydra", store["hydra"]), frames("fmb", store["fmb"])
    assert [grey(g.image(i)) for i in range(n)] == list(range(n))                       # another source is as it was
    assert [grey(f.image(i)) for i in range(n)] == [*range(1, n), n - 1]
    assert [grey(f.wrist_images(i)["wrist_image"]) for i in range(n)] == list(range(n)) and np.array_equal(f.state[:n], g.state[:n])
    a = f.ep_start[1]
    assert f.ep_len == {0: n, 1: n - 3} and f.trims == {1: (3, 0)} and f.stored_row[a] == 3 and f.frame[a] == 0
    assert np.array_equal(f.state[a], g.state[g.ep_start[1] + 3])
    s = V2Source(f, wrist=True)
    for i in range(a, a + f.ep_len[1]):
        x = s.get(i)
        assert min(grey(im) for im in [x["image"], *x["past_images"]]) >= 4 and grey(x["wrist_image"]) == i - a + 3
    assert not s.get(a)["past_valid"].any()
    # with an idle trim of its own the larger cut counts
    d = tmp_path / "filter"
    d.mkdir()
    head = "episode,set,split,success,keep,reasons,n_rows,seconds,trim_start,trim_end,spike_rule\n"
    (d / "hydra.csv").write_text(head + "0,,train,True,yes,,24,4.8,2,1,turn\n1,,train,True,yes,,24,4.8,1,4,turn\n")
    f = frames("hydra", store["hydra"], filter_dir=str(d), trim=True)
    assert f.trims == {0: (2, 1), 1: (3, 4)} and f.ep_len == {0: 21, 1: 17} and not f.quality_problems


def test_frame_scores_after_the_cut(tmp_path, lists):
    """FrameSkip's scores of an episode whose opening rows are cut carry the packed row numbers, so every loaded row finds its own."""
    import frame_importance as FI
    from v2_frames import V2Source
    root = make_store(tmp_path, "hydra", [eef_episode(40) for k in range(3)])
    lists("hydra,1,train,stale_start,40,,3")
    with redirect_stdout(io.StringIO()):
        path, info = FI.score_v2_source("hydra", root)
    f, scores = frames("hydra", root), FI.read_scores(path)
    ep, row = scores[:2]
    assert info["rows"] == 117 == len(f) and np.array_equal(ep, f.ep) and np.array_equal(row, f.stored_row)
    assert row[ep == 1].tolist() == list(range(3, 40)) and row[ep == 2].tolist() == list(range(40)) and f.frame[f.ep == 1].tolist() == list(range(37))
    assert FI.lookup(scores, f.ep, f.stored_row)[2].all() and not FI.lookup(scores, f.ep, f.frame)[2].all()
    m, got = V2Source(f).importance_map(0.2)
    assert got["episodes_without_scores"] == 0 and got["kept"] < 0.5 and (np.diff(m)[np.diff(f.ep) == 0] >= 0).all()


def level_hand(n=40, seed=0, turn=3):
    """A Franka holding its hand near level (pitch about 88 degrees) and turning it by a few degrees a row: the numbers of DROID's false spikes."""
    rng = np.random.default_rng(seed)
    R, out = C.rpy_to_matrix([0.3, np.radians(88), -0.4]), []
    for _ in range(n + 1):
        out.append(C.matrix_to_rpy(R))
        v = rng.normal(0, 1, 3)
        R = C.rotvec_to_matrix(np.radians(turn) * v / np.linalg.norm(v)) @ R
    return np.array(out)


def test_turns():
    rpy = np.concatenate([level_hand(seed=k) for k in range(20)])
    d = C.wrap(np.r_[rpy[1:] - rpy[:-1], [[0, 0, 0]]])
    d[40::41] = 0
    true = C.turn_angle(rpy, d)
    assert np.allclose(np.delete(true, np.s_[40::41]), np.radians(3), atol=1e-6) and np.abs(d).max() > np.radians(60)
    bad = C.false_turns(rpy, d)
    out = C.short_turns(rpy, d)
    assert 20 < bad.sum() < len(d) / 2 and np.array_equal(out[~bad], d[~bad])
    assert np.abs(out[bad]).max() < np.radians(25) and np.abs(out[bad]).max(1).mean() < 0.5 * np.abs(d[bad]).max(1).mean()
    # what the policy is taught after the loader's clip at a typical range (+-2 x 8 degrees): nearer to the true turn
    rpy = np.concatenate([level_hand(seed=k, turn=8) for k in range(20)])
    d = C.wrap(np.r_[rpy[1:] - rpy[:-1], [[0, 0, 0]]])
    d[40::41] = 0
    bad, x, most = C.false_turns(rpy, d), C.short_turns(rpy, d), np.radians(16)

    def left(x):
        x = np.clip(x[bad], -most, most)
        return np.degrees(C.turn_angle(rpy[bad] + x, d[bad] - x).mean())
    assert left(x) < 0.8 * left(d), (left(x), left(d))
    # honest rotations stay: a large yaw turn far from level, and small numbers near it
    s = np.array([[3.0, 0.1, 0.2], [0.1, 1.5, 0.3]])
    big = np.array([[0.0, 0.0, 0.8], [0.1, 0.0, 0.0]])
    assert np.allclose(C.turn_angle(s, big), [0.8, 0.1]) and np.array_equal(C.short_turns(s, big), big)


def turn_range(store, deg):
    """The store with +-deg as the range of its actions' roll, pitch and yaw, as thousands of plain rows give a real one."""
    p = store / "meta" / "stats.json"
    s = json.loads(p.read_text())
    for e in s["keys"].values():
        e["action"]["p01"][3:6], e["action"]["p99"][3:6] = [-np.radians(deg)] * 3, [np.radians(deg)] * 3
    p.write_text(json.dumps(s))


def test_loader_mends_turns(tmp_path, lists):
    """DROID's false turns are written small, wins and failures alike; Fractal's commanded rotations and WidowX's rows stay (2 pi off WidowX)."""
    lists()
    rpy = level_hand(40, 1)
    e = eef_episode(40)
    e["state"][:, 3:6], e["action"][:, 3:6] = rpy[:-1], C.wrap(rpy[1:] - rpy[:-1])
    want = C.short_turns(e["state"][:, 3:6], e["action"][:, 3:6])
    assert not np.array_equal(want, e["action"][:, 3:6])
    for name in ("droid", "droid_fail", "fractal"):
        root = make_store(tmp_path / name, name, [e])
        turn_range(root / name, 2)
        f = frames(name, root)
        assert np.allclose(f.action[:, 3:6], e["action"][:, 3:6] if name == "fractal" else want, atol=1e-6), name
        assert (f.turns_mended > 0) == (name != "fractal") and np.array_equal(f.action[:, [0, 1, 2, 6]], e["action"][:, [0, 1, 2, 6]])
    w = eef_episode(20, robot="widowx_bridge", fps=5.0, step=1)
    w["action"][7, 5] = 2 * np.pi - 0.1
    f = frames("bridge_ivy", make_store(tmp_path / "w", "bridge_ivy", [w]))
    assert f.turns_mended == 1 and abs(f.action[7, 5] + 0.1) < 1e-5


def test_mend_never_worse(tmp_path, lists):
    """Where the small numbers lose more to the Normaliser's clip than the stored ones, the row stays as it is."""
    import v2_frames as F
    lists()
    rng = np.random.default_rng(3)
    eps = []
    for k in range(12):
        e = eef_episode(40)
        rpy = level_hand(40, k, turn=6)
        e["state"][:, 3:6], e["action"][:, 3:6] = rpy[:-1], C.wrap(rpy[1:] - rpy[:-1]) * [1, 0.3 if k % 2 else 1, 1] + rng.normal(0, 0.02, (40, 3))
        eps.append(e)
    root = make_store(tmp_path, "droid", eps)
    turn_range(root / "droid", 8)
    f = frames("droid", root)
    was = np.concatenate([e["action"][:, 3:6] for e in eps]).astype(np.float32)
    want, rows = C.short_turns(f.state[:, 3:6], was), np.arange(len(f))
    a, b = f._turn_left(rows, was, was), f._turn_left(rows, was, want)
    n = next(iter(f.norm_of.values()))
    got = n.action_inverse(n.action(np.c_[f.action[:, :3], was, f.action[:, 6:]]))[:, 3:6]
    assert np.allclose(a, C.turn_angle(f.state[:, 3:6] + got, was - got), atol=1e-6)
    changed = (want != was).any(1)
    kept = changed & (b - a > F.MEND_LOSS)
    assert 0 < kept.sum() < changed.sum() == f.turns_mended + kept.sum()
    assert np.array_equal(f.action[kept, 3:6], was[kept]) and np.array_equal(f.action[~kept, 3:6], want[~kept])
    assert (f._turn_left(rows, was, f.action[:, 3:6]) <= a + F.MEND_LOSS).all()


def filter_rows(root, *names, **kw):
    import filter_v2 as Fl
    with redirect_stdout(io.StringIO()):
        by = {n: Fl.run_source(root / n, 1, **kw) for n in names}
        Fl.mark_duplicates([x for r in by.values() for x in r])
        for n, r in by.items():
            Fl.write_lists(root / "lists", n, r)
    return {n: Fl.read_lists(root / "lists", n) for n in names}


def test_spike_rule(tmp_path, lists):
    """The filter counts the true turn: a level hand's 100 degree numbers are no spike, a real 60 degree turn and a jump of the position are."""
    lists()
    rng = np.random.default_rng(0)

    def ep(kind):
        e = eef_episode(40)
        e["state"][:, 3:6] = np.array([3.0, 0.1, 0.2]) + np.cumsum(rng.normal(0, 0.02, (40, 3)), 0)
        if kind == "level":
            r = level_hand(40, 1)
            e["state"][:, 3:6] = r[:-1]
        d = C.wrap(np.diff(e["state"][:, 3:6], axis=0, append=e["state"][-1:, 3:6]))
        if kind == "turn":
            d[20, 2] = np.radians(60)
        if kind == "fast":
            d[20, 2] = np.radians(19)
        e["action"][:, 3:6] = d
        if kind == "jump":
            e["action"][20, 0] = 3.0
        return e
    kinds = ["plain"] * 12 + ["level", "turn", "fast", "jump"]
    for name in ("droid", "droid_fail"):
        root = make_store(tmp_path, name, [ep(k) for k in kinds])
    assert np.abs(pq.read_table(root / "droid/data/shard-0000.parquet")["action"].to_pylist()[12 * 40 + 1: 13 * 40])[:, 3:6].max() > 1
    got = filter_rows(root, "droid", "droid_fail")
    for v in got.values():
        assert [k for k, e in zip(kinds, sorted(v)) if v[e]["reasons"]] == ["turn", "jump"], got
    f = frames("droid", root, filter_dir=str(root / "lists"))
    assert set(f.ep_len) == set(range(16)) - {13, 15} and not f.quality_problems
    # a list from before the change stops the run
    before_the_change(root / "lists" / "droid.csv")
    f = frames("droid", root, filter_dir=str(root / "lists"))
    assert len(f.quality_problems) == 1 and "small turn" in f.quality_problems[0] and "run filter_v2.py again" in f.quality_problems[0]


def before_the_change(p):
    """A filter list as it was before 26 December."""
    with open(p, newline="") as fh:
        rows = [{k: v for k, v in r.items() if k != "spike_rule"} for r in csv.DictReader(fh)]
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_duplicate_rule(tmp_path, lists):
    """Copies by motion alone, over the community stores and another camera; the validation copy stays, and never one that leaves for a
    listed fault, a bad camera or the per-set check."""
    other = lambda seed: [jpeg(50 + (r * 11) % 150, 20, seed + r) for r in range(60)]

    def move(k):
        t = np.linspace(0, 1, 60)
        return np.c_[np.outer(t, [30 + k, 40, 50 - k, 20, 10]), np.zeros(60), np.where(t < 0.5, 40.0, 2.0)]
    ep = lambda k, s, split="train": episode(60, state=move(k), set_name=s, split=split, frames=other(100 * k + len(s)))
    make_store(tmp_path, "so100_v1", [ep(1, "a/one"), ep(2, "a/one"), ep(3, "a/one"), ep(5, "a/one")])
    root = make_store(tmp_path, "so100_v3", [ep(1, "b/copy", "val"), ep(2, "b/copy"), ep(3, "b/copy"), ep(4, "b/copy"), ep(5, "EGLima/pen_task_v5")])
    lists("so100_v1,2,train,duplicate,60,a/one,of so100_v3/2")
    got = filter_rows(root, "so100_v1", "so100_v3")
    why = {(s[-2:], e): r["reasons"] for s, v in got.items() for e, r in v.items()}
    assert why == {("v1", 0): ["duplicate"], ("v1", 1): [], ("v1", 2): ["fault_duplicate", "duplicate"], ("v1", 3): [],
                   ("v3", 0): [], ("v3", 1): ["duplicate"], ("v3", 2): [], ("v3", 3): [], ("v3", 4): ["fault_camera", "duplicate"]}, why
    # the loader refuses lists made before the rule
    use = lambda s: frames(s, root, filter_dir=str(root / "lists"), labels="off")
    assert not use("so100_v1").quality_problems
    before_the_change(root / "lists" / "so100_v1.csv")
    f = use("so100_v1")
    assert len(f.quality_problems) == 1 and "validation episode" in f.quality_problems[0] and "run filter_v2.py again" in f.quality_problems[0]


def test_duplicate_rule_later_drops(tmp_path, lists, monkeypatch):
    """The copy that stays is never one that the loader leaves out by the calibration check or as one of the swapped-camera episodes."""
    import filter_v2 as Fl
    import so100_calib
    import sources
    lists()
    t = np.linspace(0, 1, 60)
    move = lambda k: np.c_[np.outer(t, [30 + k, 40, 50 - k, 20, 10]), np.zeros(60), np.where(t < 0.5, 40.0, 2.0)]
    ep = lambda k, s: episode(60, state=move(k), set_name=s, frames=[jpeg(50 + (r * 11) % 150, 20, 100 * k + len(s) + r) for r in range(60)])
    make_store(tmp_path, "so100_v1", [ep(1, "a/bad"), ep(2, "a/unsure"), ep(3, "a/swap"), ep(4, "a/swap"), ep(5, "a/bad"), ep(6, "a/flip")])
    root = make_store(tmp_path, "so100_v3", [ep(k, "b/fine") for k in (1, 2, 3, 4, 6)])
    monkeypatch.setattr(sources, "SWAPPED_EPISODES", {("so100_v1", "a/swap"): (3, 9)})
    p = tmp_path / "calib.json"
    say = {"so100_v1/a/bad": "bad", "so100_v1/a/unsure": "unsure", "so100_v1/a/swap": "keep", "so100_v1/a/flip": "flip", "so100_v3/b/fine": "keep"}
    p.write_text(json.dumps(dict(format=so100_calib.FORMAT, sets={k: dict(verdict=v) for k, v in say.items()})))
    why = lambda **kw: {(s[-2:], e): r["reasons"] for s, v in filter_rows(root, "so100_v1", "so100_v3", **kw).items() for e, r in v.items() if r["reasons"]}
    dup, swapped = ["duplicate"], ["fault_camera", "duplicate"]
    assert why(calib=str(p)) == {("v1", 0): dup, ("v1", 1): dup, ("v3", 2): dup, ("v1", 3): swapped, ("v3", 4): dup}
    assert why(calib=str(p), unsure="keep") == {("v1", 0): dup, ("v3", 1): dup, ("v3", 2): dup, ("v1", 3): swapped, ("v3", 4): dup}
    assert why() == {("v3", 0): dup, ("v3", 1): dup, ("v3", 2): dup, ("v1", 3): swapped, ("v3", 4): dup}
    # the script reads the loader's file, and does not run without it or with one of the older rule
    monkeypatch.setattr(sys, "argv", ["filter_v2.py", "--data", str(root), "--out", str(tmp_path / "out"), "--workers", "1"])
    monkeypatch.setenv("OPI_V2_SO100_CALIB", str(tmp_path / "none.json"))
    with pytest.raises(SystemExit, match="so100_calib.py first"):
        Fl.main()
    monkeypatch.setenv("OPI_V2_SO100_CALIB", str(p))
    with redirect_stdout(io.StringIO()):
        Fl.main()
    assert {e for e, r in Fl.read_lists(tmp_path / "out", "so100_v1").items() if r["reasons"]} == {0, 1, 3}
    p.write_text(p.read_text().replace(so100_calib.FORMAT, so100_calib.FORMATS[1]))
    with pytest.raises(SystemExit, match="so100_calib.py first"):
        Fl.main()


SCENES = {"put knife in pot cardboard fence": "put knife in pot", "open small4fbox flaps": "open small box flaps", "close large4fbox flaps": "close large box flaps",
          "pick up bowl and put in small4fbox": "pick up bowl and put in small box", "close white1fbox flap": "close white box flap",
          "cardboard fence": "", "put the cardboard box down": "put the cardboard box down", "Move the pot.": "Move the pot."}


def test_scene_text():
    assert {t: E.scene_text(t) for t in SCENES} == SCENES


def test_scene_reasoning():
    """The instruction's echo goes from the labels; episodes that work towards the "fence" give no reasoning; every other row is the same object."""
    row = lambda e, **k: dict(episode_index=e, frame=0, is_task=True, **{c: None for c in E.REASON_TEXTS}, instruction="x") | k
    echo = row(0, memory_in="<memory>\n[ ] put knife in pot cardboard fence\n</memory>", think="Reach for the small4fbox flaps.", motion="move left")
    rows = [echo, row(1, think="Topple the pot onto the cardboard fence."), row(1, motion="move down"), row(2, memory_out="[x] put knife in pot"),
            row(3, memory_out="[ ] put pan on board cardboard fence\nThe fence is behind it.")]
    before = json.dumps(rows)
    out, lost = E.scene_reasoning(rows)
    assert lost == {1, 3} and [r["episode_index"] for r in out] == [0, 2] and out[1] is rows[3] and json.dumps(rows) == before
    assert out[0] == echo | dict(memory_in="<memory>\n[ ] put knife in pot\n</memory>", think="Reach for the small box flaps.")


def bridge_store(tmp_path):
    ep = lambda k, text, split="train": dict(episode_index=k, src="bridge_teleop", instruction=text, has_instruction=True, length=12, split=split)
    bridge_v1_store(tmp_path, [ep(0, "put knife in pot cardboard fence"), ep(1, "put eggplant in pot or pan"), ep(2, "cardboard fence"),
                               ep(3, "put the pot down"), ep(4, "put the pot down", "val"), ep(5, "open small4fbox flaps", "val")])
    p = tmp_path / "datasets" / "bridge_jpeg" / "data" / "chunk-000.parquet"
    t = pq.read_table(p)
    A = t["action"].combine_chunks().flatten().to_numpy().reshape(len(t), 7).copy()
    A[3, 5], A[40, 3] = 2 * np.pi - 0.05, -2 * np.pi + 0.02
    t = t.set_column(t.column_names.index("action"), "action", pa.FixedSizeListArray.from_arrays(pa.array(A.reshape(-1)), 7))
    pq.write_table(t, p)
    return A, tmp_path / "datasets" / "bridge_jpeg" / "meta" / "episode_table.parquet"


def test_bridge_only_in_v2(tmp_path, lists):
    """v1's BridgeFrames reads every row and text as before; with v2's switches the listed episodes leave, the 2 pi jumps are wrapped and
    the texts lose their scene's name, in the FAST chunks too. (build_mix: stages/02-base-vla/test_v2.py, test_bridge_v2_switches.)"""
    import v2_frames as F
    from loader import BridgeFrames
    A, table = bridge_store(tmp_path)
    lists("bridge,1,train,wrong_text,12,,", "bridge,3,train,duplicate,99,,of bridge/7")
    drop, texts = E.bridge(table, "train")
    assert drop == {1: "wrong_text", 2: "no_text"} and texts == {"put knife in pot cardboard fence": "put knife in pot"}
    v1 = BridgeFrames("train", root=tmp_path)
    assert np.array_equal(v1.action, A[:48]) and set(v1.ep.tolist()) == {0, 1, 2, 3} and v1.turns_wrapped == 0 and v1.left_out == (0, 0)
    assert v1[0]["instruction"] == "put knife in pot cardboard fence"
    v2 = BridgeFrames("train", root=tmp_path, without=drop, wrap_turns=True, texts=texts)
    keep = np.r_[A[:12], A[36:48]].copy()
    assert v2.turns_wrapped == 2 and abs(v2.action[3, 5] + 0.05) < 1e-5 and abs(v2.action[16, 3] - 0.02) < 1e-5
    keep[3, 5], keep[16, 3] = v2.action[3, 5], v2.action[16, 3]
    assert np.array_equal(v2.action, keep) and v2[0]["instruction"] == "put knife in pot"
    keep_init, seen = BridgeFrames.__init__, []
    try:
        BridgeFrames.__init__ = lambda self, *x, **k: (seen.append(k), keep_init(self, *x, **k))[1]
        with redirect_stdout(io.StringIO()):
            got = F.chunks("train", n=50, root=tmp_path / "none", data_root=tmp_path, options=opts())
    finally:
        BridgeFrames.__init__ = keep_init
    assert seen[0]["wrap_turns"] and set(seen[0]["without"]) == {1, 2} and np.abs(got["widowx"]).max() <= 2


def test_bridge_text_rows(tmp_path, lists):
    """text_embed.py puts the new texts of Bridge at the end of its table: v1's rows stay where and what they are."""
    import text_embed as T
    lists()

    def write_table(meta, texts, emb):                # p7_text.write_table, which needs torch
        np.save(meta / "text_siglip2_base.npy", emb)
        pq.write_table(pa.table({"row": pa.array(range(len(texts)), pa.int32()), "instruction": pa.array(texts)}), meta / "text_siglip2_base.parquet")
    bridge_store(tmp_path)
    meta = tmp_path / "datasets" / "bridge_jpeg" / "meta"
    (tmp_path / "datasets" / "v2").mkdir()
    old = sorted({"put knife in pot cardboard fence", "put eggplant in pot or pan", "cardboard fence", "put the pot down", "open small4fbox flaps"})
    vec = lambda x: np.random.default_rng(list(x.encode())).normal(0, 1, 768).astype(np.float32)
    enc = lambda ts: np.stack([vec(x) for x in ts])
    write_table(meta, old, enc(old))
    for k in range(2):
        with redirect_stdout(io.StringIO()):
            out = T.build(tmp_path, ["bridge"], enc, write_table)
        assert out["bridge"] == dict(rows=7, new=2 if k == 0 else 0), out
    table, t = np.load(meta / "text_siglip2_base.npy"), pq.read_table(meta / "text_siglip2_base.parquet")
    names = t["instruction"].to_pylist()
    assert names == old + ["open small box flaps", "put knife in pot"] and t["row"].to_pylist() == list(range(7)) and np.array_equal(table, enc(names))


def test_mix_without_taco():
    import v2_frames as F
    g = F.MIX_GROUPS["Franka"]
    assert g["taco_play"] == 0 and abs(sum(g.values()) - 0.200925) < 1e-9 and abs(sum(F.DEFAULT_MIX.values()) - 1) < 1e-9

    class Rows:
        def __len__(self):
            return 5000
    src = {n: Rows() for n in F.DEFAULT_MIX}
    for w in (F.DEFAULT_MIX, F.cooldown_weights(F.DEFAULT_MIX)):
        mix = F.V2Mix(src, w)
        assert mix.share.get("taco_play", 0) == 0
        drawn = {mix.names[mix.locate(int(i))[0]] for i in np.random.default_rng(0).integers(0, len(mix), 4000)}
        assert "taco_play" not in drawn and {"droid", "fmb", "hydra", "bridge"} <= drawn


def test_fractal_rewards():
    """An episode is found by text, length and end positions; it is listed when no copy of it has a reward."""
    import fractal_rewards as R
    s = lambda text, n, x, reward: dict(text=text, n=n, first_xyz=[x, 0, 0], last_xyz=[x, 0.1, 0], reward=reward)
    source = [s("Pick coke can", 9, 0.1, 0), s("pick coke can", 9, 0.2, 1), s("pick coke can", 9, 0.3, 0), s("pick coke can", 9, 0.3, 1), s("close drawer", 9, 0.1, 1)]
    store = [dict(s("pick coke can", 9, x, None), episode=k) for k, x in enumerate((0.1, 0.2004, 0.3, 0.5))]
    found, count = R.match(source, store)
    assert count == {"found": 3, "not found": 1} and R.failures(found) == ([0], [2])
    with open(R.OUT, newline="") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == R.COLUMNS and len({r["episode"] for r in rows}) == len(rows) == 3863 and json.dumps(sorted({r["split"] for r in rows})) == '["train", "val"]'


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
