# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "huggingface_hub==2.8.0"]
# ///
"""Tests of the paired value stores (paired.py), on small synthetic data; no download needed.

  uv run stages/06-v2-data/test_paired.py           # every test
  uv run stages/06-v2-data/test_paired.py -k plan   # names holding "plan"

  pairing        the four ties in their order, each rollout used once, wins without a failure dropped
  choosing       who is left out: commercial language models, failures scored nearly done, short, no text,
                 an "@", a comparison noted as a test; the 44 done RoboArena rollouts
  index          RoboArena's index holds no name, address, place or time of its metadata; both date forms
  plan           half and half per scene, whole pairs per split, no scene label or evaluator field in it
  numbers        a Franka episode by DROID's rule, a YAM one in 14 slots (when convert.yam is there)
  store          check_store passes a good store and refuses a broken one; a pair leaves whole
  loader         value-only, a domain of its own, the borrowed statistics, the 44 never load
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import traceback
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert as C  # noqa: E402
import paired as P  # noqa: E402
from sources import SOURCES  # noqa: E402
from test_v2_fixes import eef_episode, make_store, opts  # noqa: E402

PAIRED = ("robocolosseum_franka", "robocolosseum_yam", "roboarena_paired")


def run(id, success, policy="a", start="c", scene="s", task="t", length=300, partial=0.0, **kw):
    return dict(id=str(id), src_episode=kw.pop("src_episode", 0), success=success, policy=policy, start=start, scene=scene,
                task=task, length=length, partial=1.0 if success else partial, **kw)


def test_pairing():
    rows = [run("w1", True, "a", "c1", "s", "t"), run("f1", False, "b", "c1", "s", "t"), run("f1b", False, "a", "c9", "s", "t"),
            run("w2", True, "a", "c2", "s", "u"), run("f2", False, "b", "c2", "s", "u"),
            run("w3", True, "a", "c3", "s", "v"), run("f3", False, "b", "c4", "s", "v"),
            run("w4", True, "z", "c5", "s", "x"), run("f4", False, "z", "c6", "s", "y"),
            run("w5", True, "a", "c7", "other", "t")]                      # its scene has no failure
    got = {w["id"]: (f["id"], how) for w, f, how in P.pair(rows)}
    assert got == {"w1": ("f1b", "same_policy"), "w2": ("f2", "start"), "w3": ("f3", "scene_task"), "w4": ("f4", "scene_policy")}, got
    # nearest in length within a tie; a failure is used once
    rows = [run("w", True, length=300), run("near", False, length=310), run("far", False, length=900), run("w_", True, length=305)]
    got = P.pair(rows)
    assert len(got) == 2 and {f["id"] for _, f, _ in got} == {"near", "far"}
    rng = np.random.default_rng(0)
    rows = [run(i, rng.random() < 0.3, f"p{rng.integers(4)}", f"c{i // 2}", f"s{rng.integers(6)}", f"t{rng.integers(5)}") for i in range(600)]
    got = P.pair(rows)
    ids = [r["id"] for w, f, _ in got for r in (w, f)]
    assert len(set(ids)) == len(ids) and all(w["success"] and not f["success"] for w, f, _ in got)
    assert all(w["scene"] == f["scene"] or how == "start" for w, f, how in got)
    assert [(w["id"], f["id"]) for w, f, _ in P.pair(rows[::-1])] == [(w["id"], f["id"]) for w, f, _ in got]   # the order does not matter


def trials():
    base = dict(model_kind="vla", success=True, partial_success=1.0, policy="p", frames=300, comparison_id="c", site="Lab X",
                scene="Desk #1", instruction="Pick up the cup.", evaluator_note="", evaluator_id="ev-1")
    odd = [dict(model_kind="llm"), dict(success=False, partial_success=0.8), dict(success=False, partial_success=0.75), dict(frames=59),
           dict(instruction=" "), dict(instruction="mail a@b.c"), dict(evaluator_note="Test"), dict(evaluator_note="a test of grip")]
    return pa.Table.from_pylist([dict(base, episode_index=i, **o) for i, o in enumerate([{}] + odd)])


def test_choosing():
    rows, out = P.robocolosseum_rows(trials(), 15)
    assert [r["src_episode"] for r in rows] == [0, 3, 8], rows
    assert out == Counter(language_model=1, nearly_done=1, short=1, no_instruction=1, at_sign=1, test=1), out
    assert P.scene_label("a", "Desk #1 ") == P.scene_label("a", "desk 1") != P.scene_label("b", "desk 1")
    done = P.done_list()
    assert len(done) == 44
    sid, label = sorted(done)[0]
    x = dict(session=sid, binary_success=0, partial_success=0.0, policy_name="p", duration=200, scene=0, instruction="open it",
             npz_file="n", video_left="l", video_wrist="w")
    rows, out = P.roboarena_rows([dict(x, label=label), dict(x, session="new", label="A"), dict(x, session="new", label="B", video_left=None),
                                  dict(x, session="new", label="C", binary_success=None)], done, 15)
    assert len(rows) == 1 and rows[0]["length"] == 201 and out == Counter(done_by_ivy=1, incomplete=2), (rows, out)


def test_index():
    d = "evaluation_sessions"
    files = [f"{d}/s1/A_pi0/pi0_2025-08-20T10:34:27.27_{k}" for k in ("npz_file.npz", "video_left.mp4", "video_right.mp4", "video_wrist.mp4")]
    files += [f"{d}/s1/B_x/x_2025_08_20_11_01_02_{k}" for k in ("npz_file.npz", "video_left.mp4")] + [f"{d}/s1/metadata.yaml"]
    pol = lambda n: dict(policy_name=n, binary_success=1, partial_success=1.0, duration=99, ip="10.0.0.1")
    meta = dict(evaluator_name="Jane Roe", evaluator_email="j@x.org", evaluation_location="Secret Lab", session_creation_timestamp="2025",
                language_instruction="open the box", preference="A", longform_feedback="Jane says", policies=dict(A=pol("pi0"), B=pol("x")))
    rows = P.index_roboarena([("s1", meta), ("s0", dict(meta, language_instruction="write to j@x.org"))], files)
    text = json.dumps(rows)
    assert not any(w in text for w in ("Jane", "@", "Secret", "10.0.0.1")), text
    a, b = [r for r in rows if r["session"] == "s1"]
    assert a["scene"] == b["scene"] == 0 and a["video_wrist"].endswith("wrist.mp4") and a["instruction"] == "open the box"
    assert all(r["instruction"] == "" and r["scene"] is None for r in rows if r["session"] == "s0")
    assert P.day_of("x_2025-10-17T08:48:05.1_npz") == "20251017" and P.day_of("x_2025_04_29_10_46_23_npz") == "20250429" and P.day_of("x") == ""


def plan(n=60):
    rng = np.random.default_rng(1)
    rows = [run(i, i % 3 == 0, f"p{rng.integers(3)}", f"cmp{i // 2}", f"Lab X|desk {i // 2 % 4}", f"task {i // 2 % 5}", src_episode=i,
                files=dict(data="d", video=["v", 0.0], wrist=[["w", 0.0]])) for i in range(n)]
    return P.make_plan("robocolosseum_franka", rows, Counter(short=2))


def test_plan():
    p = plan()
    units = [u for s in p["shards"] for u in s]
    assert len(units) == p["episodes"] == 40 and [u["episode"] for u in units] == list(range(40))
    assert [u["src_episode"] for u in units] == sorted(u["src_episode"] for u in units)
    by, group = {}, {}
    for u in units:
        by.setdefault(u["extra"]["pair"], []).append(u)
        group.setdefault(u["extra"]["match_group"], []).append(u["success"])
    assert all(sorted(u["success"] for u in v) == [False, True] and len({u["split"] for u in v}) == 1 for v in by.values())
    assert all(np.mean(g) == 0.5 for g in group.values()) and all(g.startswith("robocolosseum_franka/") for g in group)
    # a comparison whose two trials carry different scene labels stays in one group, the win's
    q = P.make_plan("robocolosseum_franka", [dict(run(i, i == 0, scene=f"s{i}", src_episode=i), files={}) for i in range(2)], Counter())
    assert len({u["extra"]["match_group"] for u in q["shards"][0]}) == 1
    text = json.dumps(p)
    assert "Lab X" not in text and "desk" not in text and "evaluator" not in text
    assert p["report"]["shortcuts"]["scene"] == 0.5 and p["report"]["left_out"] == dict(short=2)
    # the shortcut measure itself: a policy that always wins tells everything, a coin nothing
    assert P.tells(["a", "a", "b", "b"], [1, 1, 0, 0]) == 1.0 and P.tells(["a", "b", "a", "b"], [1, 1, 0, 0]) == 0.5


def test_numbers():
    tmp = Path(tempfile.mkdtemp(prefix="opi-num-"))
    n = 31
    fsl = lambda x: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(x, np.float32).reshape(-1)), np.shape(x)[1])
    pose = np.c_[np.linspace(0.3, 0.6, n), np.zeros(n), np.full(n, 0.4), np.zeros((n, 3))]
    grip = np.linspace(0, 1, n)                                            # DROID: 0 open, 1 closed
    pq.write_table(pa.table({"episode_index": [7] * n + [8], "frame_index": list(range(n)) + [0],
                             "observation.state": fsl(np.r_[np.c_[np.zeros((n, 7)), grip], np.ones((1, 8))]),
                             "observation.cartesian_position": fsl(np.r_[pose, np.ones((1, 6))]),
                             "action": fsl(np.r_[np.c_[np.zeros((n, 7)), grip * 1.2], np.ones((1, 8))])}), tmp / "f.parquet")
    u = dict(root=str(tmp), data="f.parquet", src_episode=7, length=n, step=3)
    s, a = P.numbers("robocolosseum_franka", u)
    want = C.droid(pose, grip, np.clip(grip * 1.2, 0, 1), 3)
    assert s.shape == a.shape == (11, 7) and np.allclose(s, want[0], atol=1e-5) and np.allclose(a, want[1], atol=1e-5)
    assert s[0, 6] > s[-1, 6]                                              # stored as open = high, like DROID's
    try:
        P.numbers("robocolosseum_franka", dict(u, length=n + 1))
        raise RuntimeError("a wrong length passed")
    except ValueError:
        pass
    im = P.side_by_side(np.zeros((256, 256, 3), np.uint8), np.full((256, 256, 3), 200, np.uint8))
    assert im.shape == (256, 256, 3) and im[:, :120].max() == 0 and im[:, 136:].min() == 200
    if not hasattr(C, "yam"):
        print("      (no convert.yam in this checkout: the YAM half is skipped)")
        return
    q = np.random.default_rng(0).uniform(0, 1, (n, 14))
    pq.write_table(pa.table({"episode_index": [0] * n, "frame_index": list(range(n)), "observation.state": fsl(q), "action": fsl(q)}), tmp / "y.parquet")
    s, a = P.numbers("robocolosseum_yam", dict(u, data="y.parquet", src_episode=0, step=6))
    assert s.shape == a.shape == (6, 14) and np.allclose(s[:, 0], np.rad2deg(q[::6, 0]), atol=1e-3)
    assert np.allclose(s[:, [6, 13]], q[::6][:, [6, 13]] * 100, atol=1e-3)


def store(tmp, source, eps=24, who=None, val=()):
    """A packed paired store: episodes 2k and 2k + 1 are pair k, two pairs to a scene."""
    two = arms(source)
    make_store(tmp, source, [two(eef_episode(12, success=k % 2 == 0, split="val" if k // 2 in val else "train"), k) for k in range(eps)])
    d = tmp / source / "meta"
    t = pq.read_table(d / "episodes.parquet")
    cols = dict(match_group=[f"{source}/{k // 4:03d}" for k in range(eps)], pair=[k // 2 for k in range(eps)], policy=["p"] * eps)
    if source == "roboarena_paired":
        cols.update(session=[w[0] for w in who] if who else [f"s{k}" for k in range(eps)],
                    policy_label=[w[1] for w in who] if who else ["A"] * eps)
    for c, v in cols.items():
        t = t.append_column(c, pa.array(v))
    pq.write_table(t, d / "episodes.parquet")
    info = json.load(open(d / "info.json"))
    json.dump(dict(info, value_only=True, domain=SOURCES[source].domain), open(d / "info.json", "w"))
    return tmp / source


def arms(source):
    """What turns a one-arm episode into this source's: 14 numbers for YAM (moving joints in degrees, grippers in
    0 ... 100), itself for the others."""
    def yam(e, k):
        rng, n = np.random.default_rng(k), len(e["state"])
        S = np.cumsum(rng.normal(0, 4, (n, 14)), 0)
        S[:, [6, 13]] = np.clip(50 + 5 * S[:, [6, 13]], 0, 100)
        return dict(e, state=S.astype(np.float32), action=np.r_[S[1:], S[-1:]].astype(np.float32), robot="yam")
    return yam if SOURCES[source].embodiment == "yam_bimanual" else lambda e, k: e


def test_spikes_kept():
    """filter_v2.py's spike rule: off on every store that trains the value expert alone (the paired sources and any
    whose info.json says value_only), wins and failures alike, the other rules still on; on for demonstrations and
    for failures that --fail-policy low_q would also train the policy on (droid_fail, armnetbench_fail)."""
    import filter_v2 as Fl
    tmp = Path(tempfile.mkdtemp(prefix="opi-pspike-"))

    def lists(name, flag=None):
        two = arms(name)
        eps = [two(eef_episode(40, success=k % 2 == 0), k) for k in range(6)] + [two(eef_episode(6, success=False), 6)]
        for k in (2, 3):                              # a win and a failure with a jump the arm does not follow
            eps[k]["action"][20, 1] += 5.0 if eps[k]["action"].shape[1] == 7 else 500.0
        make_store(tmp, name, eps)
        p = tmp / name / "meta" / "info.json"
        info = json.load(open(p))
        if flag is not None:
            json.dump(dict(info, value_only=flag), open(p, "w"))
        with redirect_stdout(io.StringIO()):
            rows = {r["episode"]: r for r in Fl.run_source(tmp / name, 1)}
        assert rows[2]["max_spike_sd"] > 8 and rows[3]["max_spike_sd"] > 8 and "short" in rows[6]["reasons"], (name, rows)
        return [k for k, r in rows.items() if "action_spike" in r["reasons"]]
    for name in PAIRED:
        assert lists(name) == [], name
    assert lists("soar", True) == []
    assert lists("droid") == [2, 3] and lists("droid_fail") == [2, 3]
    assert lists("droid_fail", True) == []            # the store's property decides, not its name


def test_store():
    tmp = Path(tempfile.mkdtemp(prefix="opi-pst-"))
    d = store(tmp, "robocolosseum_franka", val=(3,))
    assert P.check_store(d) == dict(pairs=12, groups=6, val=2)
    p = d / "meta" / "episodes.parquet"
    good = pq.read_table(p)
    half = good.filter(pa.array([k != 5 for k in range(24)]))
    assert P.drop_halves(half)["episode"].to_pylist() == [k for k in range(24) if k not in (4, 5)]
    blind = store(Path(tempfile.mkdtemp(prefix="opi-pst-")), "roboarena_paired", who=[(f"s{k}", "A") for k in range(23)] + [(min(P.BLIND), "A")])
    assert P.drop_halves(pq.read_table(blind / "meta" / "episodes.parquet"))["episode"].to_pylist() == list(range(22))
    col = lambda c, v: good.set_column(good.column_names.index(c), c, pa.array(v))
    split = good["split"].to_pylist()
    for name, bad in dict(half=half, split=col("split", ["val"] + split[1:]), win=col("success", [True] * 24),
                          field=good.append_column("evaluator_id", pa.array(["e"] * 24)),
                          address=col("instruction", ["a@b.c"] * 24)).items():
        pq.write_table(bad, p)
        try:
            P.check_store(d)
        except AssertionError:
            continue
        raise RuntimeError(f"check_store passed a store with a broken {name}")


def test_loader():
    from v2_frames import V2Frames, V2Source
    for name in PAIRED:
        s = SOURCES[name]
        assert s.kind == "paired" and s.role == "value" and s.licence.startswith(("Apache-2.0", "MIT")) and s.redistribute
    assert {SOURCES[n].domain for n in PAIRED} == {f"{n.removesuffix('_paired')}_paired" for n in PAIRED}
    for name in PAIRED:
        tmp = Path(tempfile.mkdtemp(prefix="opi-pl-"))
        yam = name == "robocolosseum_yam"
        if yam:                                                          # its statistics are borrowed from this store
            make_store(tmp, "yam_molmoact", [arms(name)(eef_episode(12), 100 + k) for k in range(6)])
        d = store(tmp, name)
        if yam:
            import stats_v2
            json.dump(stats_v2.borrowed(d, tmp), open(d / "meta" / "stats.json", "w"))
        with redirect_stdout(io.StringIO()):
            fr = V2Frames(name, "train", root=tmp, options=opts())
        src = V2Source(fr)
        assert fr.value_only and src.importance_map(0.2, "snap")[0] is None
        seen = {src.get(int(i))["value"]["success"] for i in np.linspace(0, len(fr) - 1, 24)}
        v = src.get(0)["value"]
        assert seen == {True, False} and v["domain"] == SOURCES[name].domain and v["key"] == f"{'yam' if yam else 'franka'}/{name}"
        if yam:                                       # two arms, the arm targets relative, both ranges yam_molmoact's
            a, b = (json.load(open(tmp / n / "meta" / "stats.json")) for n in (name, "yam_molmoact"))
            assert a["stats_from"] == "yam_molmoact" and a["relative"]["keys"][name] == b["relative"]["keys"]["yam_molmoact"]
            x = src.get(0)
            assert x["actions"].shape == (8, 14) and x["state"].shape == (14,) and x["action_dim_mask"].all()
            assert fr.norm_of[0].rel_slots == [k for k in range(14) if k % 7 != 6]
        assert v["value_only"] and not v["bc"] and v["match_group"] == f"{name}/000", v
    # the 44 done rollouts leave here too, also if a store did hold one, and their absence is no problem
    tmp = Path(tempfile.mkdtemp(prefix="opi-pl-"))
    store(tmp, "roboarena_paired", who=[(f"s{k}", "A") for k in range(23)] + [sorted(P.done_list())[0]])
    with redirect_stdout(io.StringIO()):
        fr = V2Frames("roboarena_paired", "train", root=tmp, options=opts())
    assert len(fr.ep_start) == 23 and not [q for q in fr.quality_problems if "roboarena_done" in q], fr.quality_problems


def main():
    only = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else None
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and (only is None or only in n)]
    failed = 0
    for n, f in tests:
        t = time.time()
        try:
            f()
            print(f"PASS  {n}  ({time.time() - t:.1f} s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {n}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - failed} of {len(tests)} passed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
