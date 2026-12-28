# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the HABIT source (habit.py, habit_modal.py) and of the two FR3 arms (convert.fr3), on made-up data; no downloads.

Run from the repo root:
  uv run stages/06-v2-data/test_habit.py              # every test
  uv run stages/06-v2-data/test_habit.py -k tilt      # names holding "tilt" (one name, no comma list)
  OPI_HABIT_META=<folder with info.json, episodes.jsonl, subtasks.jsonl> uv run ... -k real    # the plan of the source's own lists

  registry    id 13, tag, 14 numbers, relative hand poses, two wrists; private; in the mix with a two-arm share and in the gates' list of stores, not in the reasoning mix
  gripper     0 = open in the source, 100 = open in the store, 0 ... 1 and 1 = open as served
  clean_grip  a reading that only repeats a changed command is read between its neighbours
  tilt        a jaw that swings through sideways: the source's angles jump, the store's do not, and the hand is the same
  targets     the measured pose of the next row, whatever the recorded targets say; a jump over 20 cm drops the episode
  filter      the 17 scenarios that leave and the 49 that stay, from the source's own step texts
  recovered   packed, successes, drawn like the others, in no value pool
  texts       a sentence for each scenario, the steps' rows and texts, a missed pedal press
  served      a draw has the task as its instruction and the step as its subtask only
  unchanged   existing stores, mixes, hashes and draws are those of the commit before (BEFORE; skipped without git history)
  backup      hf_backup.py sync refuses the store, in a public and in a private repository
  decoy       the packer in a process of its own with a decoy OPI_DATA: nothing in it is opened, listed or written
  store       that store: numbers, pictures, wrists, steps; nothing personal in it; a second run changes nothing
  losses      an episode, a table or a wrist view that does not decode: packed again, finish stops, --accept-missing goes on
  last        info.json is the last file of finish: a failure on the way leaves none
  sheets      a sheet for each scenario with our text, and a stop when one has nothing packed
  outside     no sheet and no store inside a git repository
  modal       habit_modal.py with a stand-in for modal: no GPU, one downloader, at most four of it, the pilot end to end
  image       only the files that habit_modal.py puts into its image, in a process that cannot see the repo: every function runs, twice, and reads
              the volume again first
  person      steps that the person did (human_steps.py): what counts and what does not, the scenario rule, the filter list and the loader that reads it
  real        the plan of the source's own lists (only with OPI_HABIT_META)
"""
from __future__ import annotations

import ast
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from functools import lru_cache
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bimanual as B  # noqa: E402
import convert as C  # noqa: E402
import habit as H  # noqa: E402
import test_galaxea as TG  # noqa: E402
import test_yam as T  # noqa: E402
from sources import EMBODIMENTS, SOURCES, SPLIT_TAGS, TAGS, TWO_WRISTS, label_problem  # noqa: E402
from test_galaxea import stops, tree, video  # noqa: E402
from test_v2_fixes import episode, make_store  # noqa: E402

GRIPS = [6, 13]
REPO = HERE.parent.parent
BEFORE = "d597214"           # v2 just before this source
E = "fr3_bimanual"


# ---------- made-up recordings ----------
def swing(n, seed=0):
    """state14, both commands: hands on slow curves (metres, radians), a gripper that follows its command over 0.4 s, and the source's false readings."""
    r = np.random.default_rng(seed)
    t = np.arange(n)[:, None] / 10
    S = np.zeros((n, 14))
    for o in (0, 7):
        S[:, o: o + 3] = [0.45, 0.1, 0.4] + 0.1 * np.sin(2 * np.pi * t * r.uniform(0.05, 0.2, 3) + r.uniform(0, 6, 3))
        S[:, o + 3: o + 6] = r.uniform(-0.3, 0.3, 3) + 0.3 * np.sin(2 * np.pi * t * r.uniform(0.05, 0.2, 3) + r.uniform(0, 6, 3))
    cmd = np.zeros((2, n))
    for a in (0, 1):
        for i, f in enumerate(range(20 + 7 * a, n, 45)):
            cmd[a, f:] = (0.8, 0.0)[i % 2]
        true = np.convolve(np.r_[np.zeros(3), cmd[a]], np.ones(4) / 4, "valid")
        S[:, 7 * a + 6] = np.where(np.r_[False, np.diff(cmd[a]) != 0], cmd[a], true)
    return S.astype(np.float32), cmd[0].astype(np.float32), cmd[1].astype(np.float32)


def turns(rpy_deg):
    """Degrees between one row's rotation and the next one's."""
    R = C.rpy_to_matrix(np.radians(rpy_deg))
    return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", R[:-1], R[1:]) - 1) / 2, -1, 1)))


def test_registry():
    import v2_frames as F
    src = SOURCES["habit"]
    assert EMBODIMENTS[src.embodiment] == 13 and src.embodiment == E and len(set(EMBODIMENTS.values())) == len(EMBODIMENTS), "every robot has its own number"
    assert EMBODIMENTS["r1lite_bimanual"] == 12 and [n for n, s in SOURCES.items() if s.embodiment == E] == ["habit"]
    assert (src.repo, src.revision) == ("configinc/HABIT", "bae97d251907743f8fb6db7e70c61d361df4dc1e")
    assert (src.licence, src.redistribute, src.role, src.action, src.fps, src.step, src.horizon) == ("CC BY 4.0", False, "bc", "joint_abs", 10, 2, 8)
    assert H.cameras() == tuple(f"observation.images.{c}_view" for c in ("front", "left_wrist", "right_wrist")) and "habit" in TWO_WRISTS
    assert TAGS["habit"] == SPLIT_TAGS["habit"] == "fr3_two_arms" and [n for n in TAGS if TAGS[n] == "fr3_two_arms"] == ["habit"]
    assert '"fr3_two_arms": "fr3 two arms"' in (HERE.parent / "02-base-vla" / "v2.py").read_text()
    assert C.DIM_MASK[E] == [True] * 14 and C.STATE_ANGLES[E] == [] and E in C.RELATIVE and C.ROTATIONS[E] == (3, 10) and E not in F.WRIST_ROLL
    assert C.GRIPPER_ACTION[E] == C.GRIPPER_STATE[E] == "minmax"
    assert F.MIX_GROUPS["Bimanual"]["habit"] == F.DEFAULT_MIX["habit"] == 0.0145 and F.COOLDOWN_MIX["habit"] > 0.0145 and "habit" not in F.REASON_MIX
    assert F.group_of("habit") == "Bimanual" and not F.is_failure("habit")
    gates = (HERE.parent / "02-base-vla" / "modal" / "v2_gates.py").read_text()
    assert '"habit": "derived/bimanual/habit/stage/datasets/v2/habit"' in gates.split("IN_VOLUME = {")[1].split("}")[0], "finished 28 Dec: the jobs look for it there"
    never = (HERE.parent / "00-set-the-table" / "data" / "hf_backup.py").read_text().split("NOT_BACKED_UP = [")[1].split("]")[0]
    assert '"datasets/v2/habit/*"' in never


# ---------- numbers ----------
def test_gripper():
    from v2_frames import Normaliser, V2Source
    S, c1, c2 = swing(300, 3)
    s, a = C.fr3(S, c1, c2, 2)
    f = np.arange(0, 300, 2)
    assert s.shape == a.shape == (150, 14) and s.dtype == a.dtype == np.float32
    for g, c in zip(GRIPS, (c1, c2)):
        assert np.allclose(s[:, g], 100 * (1 - C.clean_grip(S[:, g], c)[f]), atol=1e-4) and np.allclose(a[:, g], 100 * (1 - c[f + 1]), atol=1e-4), "the window's last command, turned over"
    assert s[0, 6] == a[0, 6] == 100 and abs(a[:, 6].min() - 20) < 1e-3, "0 in the source is open: 100"
    over = S.copy()
    over[:, GRIPS] = over[:, GRIPS] * 1.5 - 0.1                                    # readings a little outside
    x = C.fr3(over, c1 * 1.5, c2 - 0.2, 2)
    assert all(0 <= v[:, GRIPS].min() and v[:, GRIPS].max() <= 100 for v in x)
    flat = C.fr3(S, c1[:, None], c2[:, None], 2)                                   # columns of one number per row
    assert np.array_equal(flat[0], s) and np.array_equal(flat[1], a)
    root = make_store(Path(tempfile.mkdtemp(prefix="opi-fr3-")), "habit", [episode(150, *C.fr3(*swing(300, k), 2), robot=E, fps=10.0, step=2) for k in (3, 4)])
    st = json.loads((root / "habit" / "meta" / "stats.json").read_text())
    N = Normaliser(st, "habit")
    for scaled, raw in ((N.state(s), s), (N.action(a, s), a)):
        g = scaled[:, GRIPS]
        assert 0 <= g.min() < 0.05 and 0.95 < g.max() <= 1 and (np.diff(g[np.argsort(raw[:, 6]), 0]) >= 0).all(), "1 = open"
    src = V2Source(T.frames_of(root, "habit", idle=0), wrist=False)
    for i in range(0, len(src), 7):
        x = src.get(i)
        assert all(0 <= v.min() and v.max() <= 1 for v in (x["state"][GRIPS], x["actions"][:, GRIPS]))


def test_clean_grip():
    true = np.array([0, 0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.8, 0.8, 0.8, 0.5, 0.2, 0, 0])
    cmd = np.array([0, 0, 0.6, 0.6, 1.0, 1.0, 0.9, 0.9, 0.9, 0.9, 0, 0, 0, 0])
    seen = true.copy()
    at = [2, 4, 6, 10]
    seen[at] = cmd[at]                                # what the source holds on a frame where the command changes
    got = C.clean_grip(seen, cmd)
    assert np.allclose(got[[2, 4, 6, 10]], [(0 + 0.25) / 2, (0.25 + 0.55) / 2, (0.55 + 0.8) / 2, (0.8 + 0.2) / 2]) and np.abs(got - true).max() < 0.03
    other = np.setdiff1d(np.arange(len(true)), at)
    assert np.array_equal(got[other], true[other]), "no other frame is touched"
    assert np.array_equal(C.clean_grip(true, cmd), true), "a frame with a changed command and a reading of its own stays"
    assert np.array_equal(C.clean_grip(true, np.zeros(14)), true)
    run = np.linspace(0, 1, 6)                        # the command changes on every frame, up to the last one
    assert np.allclose(C.clean_grip(run, run), 0), "the last good reading holds"
    assert C.clean_grip([1.0], [1.0]).tolist() == [1.0] and C.clean_grip([1.4, -0.2], [0, 0]).tolist() == [1.0, 0.0]
    # through the converter: jaws that shut steadily, with a false reading on the row where the command jumps
    S, c1, c2 = swing(40)
    S[:, 6], c1 = np.interp(np.arange(40), [10, 20], [0, 1]), np.where(np.arange(40) < 12, 0.0, 1.0)
    S[12, 6] = 1.0
    s, _ = C.fr3(S, c1, c2, 2)
    assert abs(s[6, 6] - 80) < 1e-3 and (np.diff(s[:, 6]) <= 1e-4).all(), s[4:9, 6]


def sideways(n=120):
    """A jaw that swings through pointing sideways and shakes a little: in the source's angles the pitch goes past 90 degrees."""
    t = np.linspace(0, 1, n)
    pitch = np.radians(90 + 14 * np.sin(2 * np.pi * 1.5 * t))
    shake = np.radians(2) * np.c_[np.sin(23 * t), np.zeros(n), np.cos(31 * t)]
    R = C.rpy_to_matrix(np.c_[np.zeros(n), pitch, np.zeros(n)]) @ C.rpy_to_matrix(shake)
    S, c1, c2 = swing(n)
    for o in (3, 10):
        S[:, o: o + 3] = C.matrix_to_rpy(R)
    return S, c1, c2, R


def test_tilt():
    S, c1, c2, R = sideways()
    raw = np.degrees(S[::2, 3:6])
    wrapped = lambda x: np.abs((np.diff(x, axis=0) + 180) % 360 - 180).max(1)
    assert (wrapped(raw) > 45).sum() >= 4 and turns(raw).max() < 10, "the source's numbers jump, the hand does not"
    s, a = C.fr3(S, c1, c2, 2)
    for o in (3, 10):
        x = s[:, o: o + 3]
        assert np.abs(np.diff(x, axis=0)).max() < 10 and np.abs(x[:, 1]).max() < 75, "no jump, and far from 90 degrees"
        assert np.abs(a[:, o: o + 3] - x).max() < 10, "and none between a row and its target"
        back = C.rpy_to_matrix(np.radians(x)) @ C.FR3_TILT.T
        assert np.abs(back - R[::2]).max() < 1e-4, "the same hand, seen from a tilted frame"
    assert np.allclose(np.degrees(C.matrix_to_rpy(C.FR3_TILT)), [0, 45, 0])
    down = np.zeros((4, 14))
    assert np.allclose(C.fr3(down, np.zeros(4), np.zeros(4), 2)[0][:, 3:6], [0, 45, 0])
    # what the loader serves: small turns, and its inverse gives the target pose back
    rel = C.relative_target(a, s, C.ROTATIONS[E])
    assert np.abs(rel[:, 3:6]).max() < 10
    again = C.absolute_target(rel, s, C.ROTATIONS[E])
    assert np.abs(C.rpy_to_matrix(np.radians(again[:, 3:6])) - C.rpy_to_matrix(np.radians(a[:, 3:6]))).max() < 1e-4
    assert H.number_problem(S, c1, c2) == "", "a swing through sideways is no jump"


def test_targets():
    S, c1, c2 = swing(101, 5)
    s, a = C.fr3(S, c1, c2, 2)
    arm = [k for k in range(14) if k not in GRIPS]
    assert np.allclose(a[:-1][:, arm], s[1:][:, arm], atol=1e-4) and np.allclose(a[-1, arm], s[-1, arm], atol=1e-4), "the target is the next row's measured pose"
    assert np.allclose(s[:, :3], 100 * S[::2, :3], atol=1e-3) and np.allclose(s[:, 7:10], 100 * S[::2, 7:10], atol=1e-3), "robot0 is the left arm; centimetres"
    # nothing that packs an episode reads the recorded action or target poses
    assert B.COLUMNS["habit"] == ["observation.state", "robot0.action.target_gripper_position", "robot1.action.target_gripper_position"]
    code = (HERE / "habit.py").read_text() + (HERE / "habit_modal.py").read_text()
    assert "target_cartesian" not in code and '"action"]' not in code.replace('columns=["state", "action"]', "")
    eps = {e["src_episode"]: e for e in plan_of(raw_files())}
    store = Path(tempfile.mkdtemp(prefix="opi-habit-jump-")) / "habit"
    H.plan(store, raw_files(), H.pick_sets("S6759,S9876"), False, made_up=True)
    H.check(store, raw_files(), 0)
    u = H.G.read_plan(store)["shards"][0][0]
    import pyarrow.parquet as pq
    t = pq.read_table(raw_files() / u["data"])
    assert np.abs(np.array(t["robot0.action.target_cartesian_position"].to_pylist())[:, :3]).max() > 6.9, "the made-up tables hold the 7 m outliers"
    x = B.numbers("habit", t, 2)
    good = C.fr3(*swing(u["length"], u["src_episode"]), 2)
    assert np.array_equal(x[0], good[0]) and np.array_equal(x[1], good[1]) and eps[u["src_episode"]]["left_out"] == ""

    # the measured pose: 12.5 cm in a frame is one late reading and stays; over 20 cm, or over 45 degrees, the episode leaves
    for d, why in ((0.12, ""), (0.19, ""), (0.23, "pose jumps")):
        for o in (0, 7):
            Y = swing(100)[0]
            Y[50:, o] += d * np.sign(Y[50, o] - Y[49, o])
            assert H.number_problem(Y, c1) == why, (d, o)
    Y = swing(100)[0]
    Y[50:, 12] += np.radians(60)
    assert H.number_problem(Y) == "pose jumps"
    Y[3, 0] = np.nan
    assert H.number_problem(Y) == "bad numbers" and H.number_problem(S, c1, np.r_[c2[:-1], np.nan]) == "bad numbers" and H.number_problem(S[:1], c1[:1]) == ""
    c = H.read_check(store, 0)
    assert c["dropped"] == {str(next(u["episode"] for u in H.G.read_plan(store)["shards"][0] if u["src_episode"] == JUMPS)): "pose jumps"}
    assert not any(f"{JUMPS:06d}" in f for f in H.files(H.G.read_plan(store), 0, "video", store)), "its videos are never fetched"


# ---------- which episodes ----------
def listed(scenario, row, k=0, status="success"):
    """A line of the source's episodes.jsonl, with the fields that must not get anywhere."""
    return dict(episode_index=k, tasks=[row["source_task"]], length=row.get("length", 100), low_level_tasks=row["source_steps"].split(" | "), sid=scenario, task_status=status,
                task_index=0, unit_name=SECRET, input_key=["x", f"recordings/{SECRET}/01"], high_level_instruction=row["source_task"])


SECRET = "station-SECRET-07"
OUT = "S5334 S5657 S6217 S6221 S6557 S6755 S7045 S7237 S7414 S7788 S8102 S8103 S8789 S8971 S9101 S9240 S9347".split()


def test_filter():
    have = H.scenarios()
    gone = [s for s, r in have.items() if H.problem(listed(s, r))]
    assert sorted(gone) == sorted(OUT) and len(have) == 66 and set(have) - set(gone) == set(H.TASKS) and len(H.TASKS) == 49
    assert all(H.problem(listed(s, have[s])) == "gesture decides the target" for s in gone) and all(r["kept"] == (s in H.TASKS) for s, r in have.items())
    n = lambda key, names: sum(have[s][key] for s in names)
    assert (n("episodes", gone), n("episodes", H.TASKS), n("rows", H.TASKS)) == (2323, 8240, 2238408) == (H.LEFT_OUT, H.EPISODES, H.ROWS)
    # it is the step texts that decide: hardly any task text says that the person points
    assert sum(bool(H.GESTURE.search(have[s]["source_task"])) for s in gone) < 5
    kept_by_text = {s for s in H.TASKS if any(H.GESTURE.search(x) for x in have[s]["source_steps"].split(" | "))}
    assert kept_by_text == H.TEXT_SAYS_IT and len(kept_by_text) == 7
    assert H.problem(dict(sid="S1", low_level_tasks=["Pick up the cup."])) == "unknown task"
    assert H.problem(dict(sid="S5780", low_level_tasks=["Fold the towel the person points at."])), "a kept scenario with a new gesture step leaves"
    assert not H.GESTURE.search("take the appointed pointer") and H.GESTURE.search("the box pointed at")
    assert H.pick_sets(pilot=True) == ["S6759", "S9876"] and len(H.pick_sets()) == 49
    assert "S7045" in stops(H.pick_sets, "S9876,S7045")

    def eps(change=lambda e: None, names=("S9876", "S7045")):
        out = [dict(scenario=s, n_rows=have[s]["rows"] if i == 0 else 0, left_out=H.problem(listed(s, have[s])), recovered=i < have[s]["recovered"],
                    source_task=have[s]["source_task"], step_ids=have[s]["step_ids"]) for s in names for i in range(have[s]["episodes"])]
        change(out)
        return out
    H.check_plan(eps(), ["S9876", "S7045"], False)
    H.check_plan(eps(names=have), list(have), True)
    for change in (lambda es: es.pop(), lambda es: es[0].update(source_task="another"), lambda es: es[0].update(step_ids=[1]), lambda es: es[0].update(n_rows=1),
                   lambda es: es[0].update(left_out="gesture decides the target"), lambda es: es[0].update(recovered=not es[0]["recovered"])):
        assert "does not fit" in stops(H.check_plan, eps(change), ["S9876", "S7045"], False)
    assert "8240" in stops(H.check_plan, eps(), ["S9876", "S7045"], True)


def test_recovered():
    import pyarrow.parquet as pq
    from v2_frames import V2Source, is_failure
    root, _, _, _, _, _ = packed()
    p = json.loads((root / "habit" / "meta" / "plan.json").read_text())
    et = {e["src_episode"]: e for e in pq.read_table(root / "habit" / "meta" / "episodes.parquet").to_pylist()}
    assert p["report"]["recovered_kept"] == 1 and et[RECOVERED]["success"] is True and all(e["success"] for e in et.values())
    info = json.loads((root / "habit" / "meta" / "info.json").read_text())
    assert info["failures"] == 0 and info["role"] == "bc" and not info.get("value_only") and not is_failure("habit")
    f = T.frames_of(root, "habit", idle=0)
    s = V2Source(f, wrist=False)
    mine = [i for i in range(len(s)) if int(f.ep[s.row(i)]) == et[RECOVERED]["episode"]]
    assert len(mine) == et[RECOVERED]["n_rows"] > 0
    x = s.get(mine[0], 1)
    assert x["value"]["success"] and not x.get("value_only") and x["actions"].any()


# ---------- texts ----------
def test_texts():
    from common import normalise_instruction
    have = H.scenarios()
    for s, t in H.TASKS.items():
        assert len(t.split()) >= 3 and normalise_instruction(t) == t and not label_problem(t) and t.isascii(), s
        assert all(k in H.STEPS for k in have[s]["step_ids"]), s
        steps = {H.STEPS[k].format(arm="left") for k in have[s]["step_ids"]}
        assert t not in steps, f"{s}: the task is one of its own steps"
    assert len(set(H.TASKS.values())) == 49 and all(have[s]["checked"] for s in H.TASKS) and not any(have[s]["checked"] for s in OUT)
    assert all(t.isascii() and t == t.strip().lower() for t in H.STEPS.values())
    n = 100
    S = np.zeros((n, 14))
    S[:, 0] = np.linspace(0, 0.1, n)                  # the left arm travels
    S[60:, 7] = np.linspace(0, 0.5, 40)               # from here the right one further
    low = np.where(np.arange(n) < 31, 46, np.where(np.arange(n) < 60, 47, 48))
    m = H.marks(low[:, None], S)
    assert m == [[0, 46, 0], [16, 47, 0], [30, 48, 1]], m                          # 31 is between two rows: the step starts on the next one
    assert H.step_texts(m) == ([0, 16, 30], ["clean the left side of the table with the lint roller", "put the lint roller back on the container",
                                             "clean the right side of the table with the lint roller"])
    assert H.step_texts([[0, 16, 0], [9, 17, 0], [12, 17, 1]]) == ([0, 12], ["clean the left side of the table", "clean the right side of the table"]), "one text is one step"
    assert H.marks(np.r_[[5] * 10, [6], [7] * 9], np.zeros((20, 14))) == [[0, 5, 0], [5, 6, 0], [6, 7, 0]]
    assert H.marks(np.r_[[5] * 9, [6], [7] * 10], np.zeros((20, 14))) == [[0, 5, 0], [5, 7, 0]], "a step of one frame between two rows"
    assert H.marks(np.r_[[5] * 19, [6]], np.zeros((20, 14))) == [[0, 5, 0]], "a step that starts after the last row"
    assert H.labels_match([1, 1, 2, 2, 3], [1, 2, 3]) and H.labels_match([1, 1, 2], [1, 1, 2]) and not H.labels_match([1, 1, 3], [1, 2, 3])
    assert H.step_texts([[0, 85, 0]]) == ([0], [""]), "a step that repeats the task says nothing"


# ---------- packing ----------
# S6759 has three steps, S9876 one that repeats the task; S7045 leaves. An episode of 1,000 lies in the source's second folder.
SETS = {"S6759": (998, 999, 1000, 1001), "S9876": (3, 4), "S7045": (7,)}
LENGTH = {998: 96, 999: 80, 1000: 91, 1001: 84, 3: 100, 4: 90, 7: 60}
JUMPS, MISSED, RECOVERED = 999, 1001, 3


@lru_cache(maxsize=1)
def raw_files() -> Path:
    """Made-up files in the source's layout (LeRobot v2.0, a table and a video per camera and episode). Episode 999's left hand jumps 30 cm, 1001 misses a
    pedal press. The left-out episode, 999's videos and the two cameras we never use have no file at all: reading one would fail. Frame k
    of a video shows a brightness that tells the camera and the time."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    raw, have = Path(tempfile.mkdtemp(prefix="opi-habit-raw-")), H.scenarios()
    meta = raw / "full" / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps(dict(
        codebase_version="v2.0", fps=10.0, chunks_size=1000, features={}, data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")))
    text = {k: t for r in have.values() for k, t in zip(r["step_ids"], r["source_steps"].split(" | "))}
    (meta / "subtasks.jsonl").write_text("".join(json.dumps(dict(task_index=k, task=t)) + "\n" for k, t in sorted(text.items())))
    lines = [listed(s, dict(have[s], length=LENGTH[k]), k, "recovered" if k == RECOVERED else "success") for s, ks in SETS.items() for k in ks]
    (meta / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sorted(lines, key=lambda x: x["episode_index"])))
    vec = lambda v: pa.array(np.asarray(v, np.float32).tolist(), pa.list_(pa.float32(), v.shape[1])) if v.ndim == 2 else pa.array(v)
    for s, ks in SETS.items():
        for k in ks if s in H.TASKS else ():
            n, ids = LENGTH[k], have[s]["step_ids"]
            S, c1, c2 = swing(n, k)
            if k == JUMPS:
                S[40:, 0] += 0.3
            cut = np.linspace(0, n, len(ids) + 1).astype(int)
            low = np.repeat(ids, np.diff(cut))
            if k == MISSED:
                low[low == ids[1]] = ids[0]
            wild = np.zeros((n, 6), np.float32)
            wild[::9, 0] = 7.0                        # the source's recorded target poses
            t = {"observation.state": S, "robot0.action.target_gripper_position": c1, "robot1.action.target_gripper_position": c2, "action": np.ones((n, 14)),
                 "robot0.action.target_cartesian_position": wild, "robot1.action.target_cartesian_position": wild,
                 "episode_index": np.full(n, k), "frame_index": np.arange(n), "low_level_task_index": low}
            f = raw / "full" / "data" / f"chunk-{k // 1000:03d}" / f"episode_{k:06d}.parquet"
            f.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({c: vec(v) for c, v in t.items()}), f)
            for j, c in enumerate(H.cameras() if k != JUMPS else ()):
                pics = []
                for i in range(n):
                    im = np.full((90, 160, 3), 50 + 50 * j + i // 2, np.uint8)
                    im[:45] += 20
                    pics.append(im)
                video(raw / "full" / "videos" / f"chunk-{k // 1000:03d}" / c / f"episode_{k:06d}.mp4", pics, 10)
    return raw


def plan_of(raw):
    return H.read_episodes(raw, list(SETS))


@lru_cache(maxsize=1)
def packed():
    """(store root, what the packer printed, what was touched in the decoy, its environment, its folder, the sheets): `habit.py all` in a process of its own,
    workers included."""
    tmp = Path(tempfile.mkdtemp(prefix="opi-habit-")).resolve()
    decoy, log, site, root = tmp / "decoy", tmp / "log.txt", tmp / "site", tmp / "root"
    # a trap that looks like a real data root: a plan, a finished store, filters and raw files that the packer could pick up
    for f, text in {"datasets/v2/habit/meta/plan.json": "{}", "datasets/v2/habit/meta/info.json": "{}", "datasets/v2/habit/reports/shard-0000.json": "{}",
                    "raw/v2/habit/full/meta/info.json": "{}", "derived/v2-quality/filter/habit.csv": "episode\n",
                    "derived/bimanual/habit/stage/datasets/v2/habit/meta/plan.json": "{}", "derived/v2-quality/so100_calib.json": "{}"}.items():
        (decoy / f).parent.mkdir(parents=True, exist_ok=True)
        (decoy / f).write_text(text)
    site.mkdir()
    (site / "sitecustomize.py").write_text(TG.HOOK)
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPI_")}
    env.update(OPI_DATA=str(decoy), DECOY=str(decoy), DECOY_LOG=str(log), PYTHONPATH=str(site))
    before = tree(decoy)
    # the hook sees a reader of the decoy, in the process and in a worker of its own
    (tmp / "probe.py").write_text(
        "import os, multiprocessing as m\nif __name__ == '__main__':\n p = os.environ['DECOY'] + '/datasets/v2/habit/meta/plan.json'\n open(p).close()\n"
        " m.get_context('spawn').Process(target=open, args=(p,)).start()\n")
    subprocess.run([sys.executable, str(tmp / "probe.py")], env=env, check=True)
    assert len({x.split()[0] for x in log.read_text().splitlines()}) == 2, "the hook does not see what it must see"
    log.unlink()
    p = subprocess.run([sys.executable, str(HERE / "habit.py"), "all", "--raw", str(raw_files()), "--root", str(root), "--workers", "2", "--pilot", "--made-up",
                        "--out", str(tmp / "sheets")], env=env, cwd=tmp, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return root, p.stdout + p.stderr, (log.read_text() if log.exists() else "", before, tree(decoy)), env, tmp, tmp / "sheets"


def test_decoy():
    root, _, (touched, before, after), env, tmp, _ = packed()
    assert touched == "", touched[:2000]
    assert before == after and [p.name for p in root.iterdir()] == ["habit"]
    assert sorted(p.name for p in tmp.iterdir()) == ["decoy", "probe.py", "root", "sheets", "site"], "nothing is written beside --root and --out"
    p = subprocess.run([sys.executable, str(HERE / "habit.py"), "plan", "--raw", "/x"], env=env, cwd=tmp, capture_output=True, text=True)
    assert p.returncode == 2 and "--root" in p.stderr, "a store root must be named: there is no default"
    for f in ("habit.py", "habit_modal.py"):
        code = (HERE / f).read_text()
        names = {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Attribute)}
        assert not names & {"data_root", "store_root", "Paths"} and "OPI_DATA" not in code, f


def test_store():
    import pyarrow.parquet as pq
    import wrist_pair
    root, said, _, env, tmp, sheets = packed()
    d = root / "habit"
    plan, info = json.loads((d / "meta" / "plan.json").read_text()), json.loads((d / "meta" / "info.json").read_text())
    assert [{u["extra"]["source_task"] for u in s} for s in plan["shards"]] == [{"S6759"}, {"S9876"}], "one scenario a shard"
    et = pq.read_table(d / "meta" / "episodes.parquet").to_pylist()
    assert [(e["source_task"], e["src_episode"]) for e in et] == [("S6759", 998), ("S6759", 1000), ("S6759", 1001), ("S9876", 3), ("S9876", 4)]
    assert [e["n_rows"] for e in et] == [48, 46, 42, 50, 45] and [e["instruction"] for e in et] == [H.TASKS["S6759"]] * 3 + [H.TASKS["S9876"]] * 2
    three = ["grasp the power cable when it comes through", "pull the power cable to the power strip", "release the power cable when the person holds it"]
    assert et[0]["subtasks"] == et[1]["subtasks"] == three and et[0]["subtask_rows"] == [0, 16, 32] and et[2]["subtasks"] == [] == et[2]["subtask_rows"]
    assert et[3]["subtasks"] == [""] and info["dropped"] == {f"S6759/{JUMPS}": "pose jumps"} and info["no_step_labels"] == [f"S6759/{MISSED}"]
    assert info["embodiment_id"] == 13 and info["redistribute"] is False and info["licence"] == "CC BY 4.0" and info["step_texts"] is True and info["texts_not_checked"] == []
    assert info["episodes"] == 5 and info["accepted_missing"] == {} and info["source_fps"] == [10.0] and info["steps"] == [2]
    for k in range(2):
        t = pq.read_table(d / "data" / f"shard-{k:04d}.parquet")
        S, A, ep, row = np.array(t["state"].to_pylist()), np.array(t["action"].to_pylist()), t["episode"].to_numpy(), t["row"].to_numpy()
        for e in np.unique(ep):
            u = next(x for x in et if x["episode"] == e)
            s, a = C.fr3(*swing(u["length"], u["src_episode"]), 2)
            assert np.allclose(S[ep == e], s, atol=1e-3) and np.allclose(A[ep == e], a, atol=1e-3)
        views = [(d / "frames" / f"shard-{k:04d}.tar", t["jpeg_offset"], t["jpeg_size"])]
        views += [(wrist_pair.paths(d, s, k)[0], *(pq.read_table(wrist_pair.paths(d, s, k)[1])[c] for c in ("wrist_offset", "wrist_size"))) for s in wrist_pair.SIDES]
        for j, (tar, off, size) in enumerate(views):
            for r, im in zip(row, H.G._pictures(tar, off.to_pylist(), size.to_pylist())):
                im = np.asarray(im)
                assert im.shape == (256, 256, 3) and abs(im.mean() - (60 + 50 * j + r)) < 3, (k, j, r, im.mean())
    # none of the source's private fields got into the store, the sheets or the log
    for f in [*d.rglob("*"), *sheets.rglob("*")]:
        assert not f.is_file() or (SECRET.encode() not in f.read_bytes() and b"recordings/" not in f.read_bytes()), f
    assert SECRET not in said and SECRET in (raw_files() / "full" / "meta" / "episodes.jsonl").read_text()
    # a second run finds everything done and writes no shard again; a new plan over packed shards is refused
    keep = {n: v for n, v in tree(d).items() if n.endswith((".tar", "shard-0000.parquet", "shard-0001.parquet"))}
    run = lambda job: subprocess.run([sys.executable, str(HERE / "habit.py"), job, "--raw", str(raw_files()), "--root", str(root), "--pilot", "--made-up"],
                                     env=env, cwd=tmp, capture_output=True, text=True)
    again = run("pack")
    assert again.returncode == 0 and again.stdout.strip() == "" and keep == {n: v for n, v in tree(d).items() if n in keep}, again.stdout + again.stderr
    p = run("plan")
    assert p.returncode != 0 and "packed shards" in p.stderr
    # a repaired text needs finish only
    new = Path(tempfile.mkdtemp(prefix="opi-habit-text-"))
    shutil.copytree(root, new / "root")
    with mock.patch.dict(H.TASKS, S6759="hand the power cable over"), mock.patch.dict(H.STEPS, {70: "take the cable"}):
        T.quiet(H.finish, new / "root", False)
    x = pq.read_table(new / "root" / "habit" / "meta" / "episodes.parquet").to_pylist()[0]
    assert x["instruction"] == "hand the power cable over" and x["instructions"] == [x["instruction"]] and x["subtasks"] == ["take the cable", *three[1:]]


def test_served():
    """14C-2's path for steps that people wrote, on this store: the step is the subtask and never the task."""
    from v2_frames import V2Mix, V2Source
    root, *_ = packed()
    f = T.frames_of(root, "habit", idle=0)
    s = V2Source(f, wrist=False)
    assert f.robot_steps and f.info["embodiment"] == E
    seen = collections.defaultdict(set)
    for i in range(len(s)):
        x, k = s.get(i, i + 1), s.row(i)
        e, r = int(f.ep[k]), int(f.stored_row[k])
        task = f.instructions[e][0]
        assert x["instruction"] == task in (H.TASKS["S6759"], H.TASKS["S9876"]) and x["embodiment"] == "fr3_two_arms", (e, r, x["instruction"])
        seen[task].add(x["reason"] and x["reason"]["subtask"])
        assert x["reason"] is None or x["reason"] == dict(role="task", subtask=x["reason"]["subtask"], subtask_only=True)
        assert s.outline(i, i + 1)["reason"] == x["reason"] and x["value"]["task"] == s.get(i)["value"]["task"]
    steps = {H.STEPS[k] for k in (70, 71, 72)}
    assert seen == {H.TASKS["S6759"]: steps | {None}, H.TASKS["S9876"]: {None}}, seen      # None: the episode with a missed press, and a step that repeats the task
    assert not steps & set(f.shown_texts())
    wrist = V2Source(f, wrist=True).get(0, 1)
    assert wrist["has_wrist"] and wrist["wrist_left_image"].mean() < wrist["wrist_right_image"].mean()
    mix = V2Mix({"habit": s}, {"habit": 1.0})
    assert {mix.get(i, i)["reason"] and mix.get(i, i)["reason"]["subtask"] for i in range(0, len(mix), 3)} == steps | {None}


def test_unchanged():
    """The code before this source and the code now, on stores of robots and hands that are in the mix (one of them with declared steps): every row list,
    text, sample, partner, mix, hash and draw. A habit store beside them changes no mix that does not name it, and the default mix by its own share alone."""
    import test_bimanual as TB
    import test_human1m as TM
    import test_step_texts as TS
    import v2_frames as F
    tmp = Path(tempfile.mkdtemp(prefix="opi-habit-old-"))
    root = tmp / "root"
    root.mkdir()
    robots = {"droid": TS.robot(), "agibot": TB.pose_store([TB.pose_episode(60, k) for k in range(3)])}
    robots["yam_abc"] = make_store(tmp / "y", "yam_abc", [T.yam_episode(*T.walk(60, 3 + k), text=("Fold the towel.", TS.TASK)[k % 2]) for k in range(3)])
    for n, r in robots.items():
        (r / n).rename(root / n)
    TS.declare(root, "droid")
    T.quiet(TM.store, root, "human1m_real")
    TS.with_steps(root, "human1m_real", [[0, 4, 20], [0, 9], [3]], [TM.STEPS, ["open the box", "pack the box"], ["wipe the window"]])
    import stats_v2
    T.quiet(stats_v2.human_pose_stats, root)

    names = ["droid", "agibot", "yam_abc", "human1m_real"]
    mix = lambda w=None: T.quiet(F.build_mix, "train", types.SimpleNamespace(data_root=None, video_all=1, reasoning=0, pad_mask=1), latents=object(), root=root, bridge=False, weights=w)
    alone, default = mix(TS.without_new_stores()), mix()
    shutil.copytree(packed()[0] / "habit", root / "habit")
    beside, joined = mix(TS.without_new_stores()), mix()
    assert set(alone.names) == set(beside.names) == set(names) and json.dumps(alone.contents(), sort_keys=True) == json.dumps(beside.contents(), sort_keys=True)
    assert [alone.locate(i) for i in range(0, len(alone), 7)] == [beside.locate(i) for i in range(0, len(beside), 7)]
    # in the default mix it draws, in the two-arm group and in no other's place
    assert set(default.names) == set(names) and set(joined.names) == {*names, "habit"} and {n: joined.contents()["rows"][n] for n in names} == default.contents()["rows"]
    two = ("agibot", "yam_abc")
    assert all(abs(joined.share[n] - default.share[n]) < 1e-3 for n in ("droid", "human1m_real")), (joined.share, default.share)
    assert abs(sum(joined.share[n] for n in (*two, "habit")) - sum(default.share[n] for n in two)) < 1e-3
    assert abs(joined.share["habit"] / joined.share["yam_abc"] - 0.0145 / 0.098325) < 1e-3
    shutil.rmtree(root / "habit")

    got = subprocess.run(["git", "-C", str(REPO), "archive", BEFORE, "stages"], capture_output=True)
    if got.returncode:
        print(f"  the comparison with {BEFORE} is skipped: that commit is not in this checkout", flush=True)
        return
    (tmp / "old").mkdir()
    subprocess.run(["tar", "-x", "-C", str(tmp / "old")], input=got.stdout, check=True)
    (tmp / "dump.py").write_text(TS.DUMP)

    def run(code, name):
        p = subprocess.run([sys.executable, str(tmp / "dump.py"), str(code), str(root), str(tmp / name)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads((tmp / name).read_text())
    old, new = run(tmp / "old", "old.json"), run(REPO, "new.json")
    TS.tables_moved(old, new)
    assert old == new, [k for k in old if old[k] != new.get(k)][:5]
    assert all(any(k.startswith(n + "/") and k.endswith("/sample") for k in new) for n in names) and "mix/0" in new
    print(f"  {len(new):,} outputs identical to {BEFORE}'s", flush=True)


def test_backup():
    import hf_backup as K
    s = lambda private: K.Set("made-up", private, "", [K.Part("datasets/v2")], "", "", "", "", "")
    files = ["datasets/v2/habit/frames/shard-0000.tar", "derived/bimanual/habit/stage/datasets/v2/habit/meta/info.json", "raw/v2/habit/full/meta/info.json",
             "datasets/v2/yam_abc/frames/shard-0000.tar"]
    assert K.not_ours_to_share(s(True), files) == files[:3]
    assert [x.name for x in K.SETS if K.not_ours_to_share(x, [f"{p.path}/x" for p in x.parts])] == [], "a set of today is stopped"
    hub = types.ModuleType("huggingface_hub")
    hub.create_repo = mock.Mock(side_effect=AssertionError("a repository was made"))
    api, said = mock.Mock(), []
    for private in (False, True):
        with (mock.patch.dict(sys.modules, huggingface_hub=hub), mock.patch.object(K, "private_used_bytes", lambda: (0, [])), mock.patch.object(K, "say", said.append),
              mock.patch.object(K, "plan_set", lambda api, s, root, rehash: ({f: (1, 1) for f in files}, {}, {}, files, None, False))):
            try:
                K.cmd_sync(api, [s(private)], Path("/nowhere"), types.SimpleNamespace(private_limit_gb=100, rehash=False))
            except SystemExit:
                pass
        assert not api.mock_calls and any("STOPPED: 3 files" in x and "redistribute=False" in x for x in said), said
        said.clear()


def fresh(prefix="opi-habit-lost-"):
    """(raw, store) of their own: a copy of the made-up files, planned."""
    raw, root = Path(tempfile.mkdtemp(prefix=prefix)) / "raw", Path(tempfile.mkdtemp(prefix=prefix))
    shutil.copytree(raw_files(), raw)
    H.plan(root / "habit", raw, H.pick_sets(pilot=True), False, made_up=True)
    return raw, root / "habit"


def test_losses():
    raw, store = fresh()
    root, gone, lost_table = store.parent, "S9876/4", "S9876/3"

    def pack(k):
        H.check(store, raw, k)
        return T.quiet(H.pack, store, raw, k, 1)
    meta = lambda: sorted(p.name for p in (store / "meta").iterdir())
    front, left = (raw / "full" / "videos" / "chunk-000" / c / "episode_000004.mp4" for c in H.cameras()[:2])
    table = raw / "full" / "data" / "chunk-000" / "episode_000003.parquet"
    good = {f: f.read_bytes() for f in (front, left, table)}
    assert H.todo(store) == [0, 1] and "2 of 2 shards are not packed" in stops(H.finish, root, False)
    assert pack(0)["lost"] == {} and H.todo(store) == [1] and "1 of 2 shards are not packed: 1 (S9876)" in stops(H.finish, root, False) and meta() == ["plan.json"]

    # the front video ends early: a loss, not a done shard, and nothing is finished
    TG.cut_video(front, 40, 60)
    r = pack(1)
    assert list(r["lost"]) == [gone] and r["lost"][gone].startswith("not packed: ") and (r["episodes"], r["planned"]) == (1, 2), r
    assert H.packed(store, 1) and H.todo(store) == [1]
    said = stops(H.finish, root, False)
    assert "4 of 5 planned episodes are packed" in said and f"--accept-missing {gone}" in said and meta() == ["plan.json"], said
    assert "not 8240" in stops(H.finish, root, True, gone) and meta() == ["plan.json"], "the real store holds the whole plan"
    for wrong in ("S9876/7", f"{gone},S1/1"):
        assert "not in the plan" in stops(H.finish, root, False, wrong) and "not in the plan" in stops(H.todo, store, None, wrong)
    assert H.todo(store, accept=gone) == []
    done = T.quiet(H.finish, root, False, gone)
    info = json.loads((store / "meta" / "info.json").read_text())
    assert done["packed"] == info["episodes"] == 4 and list(info["accepted_missing"]) == [gone] and list(info["dropped"]) == [f"S6759/{JUMPS}"]

    # a table that arrives damaged is a loss too, and no pose that nobody looked at is packed; the next run packs all of the shard
    front.write_bytes(good[front])
    table.write_bytes(good[table][:200])
    r = pack(1)
    assert list(r["lost"]) == [lost_table] and r["episodes"] == 1 and H.read_check(store, 1)["dropped"] == {} and H.todo(store) == [1], r
    assert not any("000003" in f for f in H.files(H.G.read_plan(store), 1, "video", store)) and lost_table in stops(H.finish, root, False)

    # a left wrist video that ends early: only a wrist view is missing
    table.write_bytes(good[table])
    TG.cut_video(left, 40, 110)
    half = store / "frames" / "shard-0001.tar.tmp7"
    half.write_bytes(b"x")
    r = pack(1)
    assert r["episodes"] == 2 and r["lost"][gone].startswith("no wrist view: left ") and not half.exists(), r
    assert "5 of 5 planned episodes are packed, and 1 of them lack a wrist view" in stops(H.finish, root, False) and H.todo(store) == [1]
    left.write_bytes(good[left])
    before = (store / "frames" / "shard-0001.tar").stat().st_mtime_ns
    assert pack(1)["lost"] == {} and (store / "frames" / "shard-0001.tar").stat().st_mtime_ns == before and H.todo(store) == []
    assert T.quiet(H.finish, root, False)["packed"] == 5 and json.loads((store / "meta" / "info.json").read_text())["accepted_missing"] == {}

    # a shard whose check says that many episodes jump is looked at by a person first
    c = H.read_check(store, 1)
    with mock.patch.object(H, "read_check", lambda s, k: dict(c, dropped={str(i): "pose jumps" for i in range(6)})):
        assert "were dropped for their numbers" in stops(H.check_packed, store, H.G.read_plan(store), False)


def test_last():
    """No list or statistic is put into meta/ before all of them are right, and info.json comes last."""
    import stats_v2
    import yam
    raw, store = fresh("opi-habit-last-")
    for k in (0, 1):
        H.check(store, raw, k)
        T.quiet(H.pack, store, raw, k, 1)
    names = lambda: sorted(p.name for p in (store / "meta").iterdir())
    for where, what in ((stats_v2, "build"), (yam, "wrist_info")):
        with mock.patch.object(where, what, side_effect=RuntimeError("no")):
            try:
                T.quiet(H.finish, store.parent, False)
            except RuntimeError:
                assert names() == ["plan.json"], (what, names())
                continue
        raise AssertionError(what)
    turned = lambda s, k: dict(rows=1, gripper=[0, 10000.0], gripper_targets_open=0.7, pitch_over_75=0.0)
    for num, why in ((turned(0, 0), "not of 0 ... 100"), (dict(turned(0, 0), gripper=[0, 100], pitch_over_75=0.07), "tilt"),
                     (dict(turned(0, 0), gripper=[0, 100]), "the shards hold 1 rows")):
        with mock.patch.object(H, "numbers_of", lambda *a: num):
            assert why in stops(T.quiet, H.finish, store.parent, False) and names() == ["plan.json"]
    order, replace = [], os.replace

    def watch(a, b):
        if Path(b).parent == (store / "meta").resolve():
            order.append(Path(b).name)
            assert Path(b).name == "info.json" or not (store / "meta" / "info.json").exists()
        replace(a, b)
    for _ in range(2):                                # the first time, and over a finished store
        order.clear()
        with mock.patch.object(os, "replace", watch):
            T.quiet(H.finish, store.parent, False)
        assert order[-1] == "info.json" and set(order) == {"episodes.parquet", "info.json", "stats.json", "wrist_pair.json"}, order
    assert names() == sorted([*order, "plan.json"]) and json.loads((store / "meta" / "info.json").read_text())["episodes"] == 5


def test_sheets():
    from PIL import Image
    root, _, _, _, _, out = packed()
    assert sorted(p.name for p in out.iterdir()) == ["S6759.jpg", "S6759.txt", "S9876.jpg", "S9876.txt", "index.csv"]
    text = (out / "S6759.txt").read_text()
    assert H.TASKS["S6759"] in text and H.scenarios()["S6759"]["source_task"] in text and "pull the power cable" in text and f"episode {JUMPS}" not in text
    im = Image.open(out / "S6759.jpg")
    assert im.width == 1200 and im.height == 96 + 3 * 422 and np.asarray(im.convert("L"))[:32, :700].min() < 60, "our text is written on it"
    index = H.sheet_index(H.pick_sets()).splitlines()
    assert len(index) == 50 and index[0].endswith("text_fits") and sum(",1," in x for x in index[1:]) == 49 and all(any(t in x for x in index) for t in H.TASKS.values())
    # one for each of the 49, and a stop when one of them has nothing packed
    plan = dict(shards=[[dict(extra=dict(source_task=s))] for s in H.TASKS])
    with mock.patch.object(H.G, "read_plan", lambda store: plan), mock.patch.object(H, "packed", lambda store, k: True):
        assert H.shown(Path("/x"), H.pick_sets()) == H.pick_sets() and len(H.pick_sets()) == 49
    with mock.patch.object(H.G, "read_plan", lambda store: plan), mock.patch.object(H, "packed", lambda store, k: k != 5):
        assert "no sheet yet, nothing is packed of: " + list(H.TASKS)[5] in stops(H.shown, Path("/x"), H.pick_sets())
    unchecked = {s: dict(r, checked=0) for s, r in H.scenarios().items()}
    with mock.patch.object(H, "scenarios", lambda: unchecked):
        assert "TEXT NOT CHECKED YET" in H.sheet(root / "habit", "S9876")[1][0]


def test_outside():
    tmp = Path(tempfile.mkdtemp(prefix="opi-habit-out-")).resolve()
    repo, tree_ = tmp / "repo", tmp / "worktree"
    (repo / ".git").mkdir(parents=True)
    tree_.mkdir()
    (tree_ / ".git").write_text("gitdir: elsewhere\n")                             # a worktree has a file there
    root = packed()[0]
    for where in (repo / "outputs" / "x", tree_ / "x", REPO / "outputs" / "x"):
        for opts in (["--root", str(root), "--out", str(where)], ["--root", str(where), "--out", str(tmp / "ok")]):
            p = subprocess.run([sys.executable, str(HERE / "habit.py"), "sheets", *opts], capture_output=True, text=True)
            assert p.returncode != 0 and "inside the repository" in p.stderr and not where.exists() and not (tmp / "ok").exists(), (where, p.stderr)


def test_modal():
    """habit_modal.py with a stand-in for modal whose functions run here, and a download that copies files."""
    import importlib
    raw, seen, order = raw_files(), {}, []

    class Fn:
        def __init__(self, f):
            self.f = f

        def remote(self, *a):
            return self.f(*a)

        def starmap(self, jobs, return_exceptions=False, order_outputs=True):
            return [self.f(*j) for j in jobs]

    def function(**kw):
        def wrap(f):
            seen[f.__name__] = kw
            return Fn(f)
        return wrap
    entry = lambda *a, **k: a[0] if a and callable(a[0]) else (lambda f: f)
    stub = mock.MagicMock()
    stub.App.return_value = types.SimpleNamespace(function=function, local_entrypoint=entry)
    stub.is_local.return_value = False
    with mock.patch.dict(sys.modules, modal=stub):
        sys.modules.pop("bimanual_modal", None)
        BM = importlib.import_module("bimanual_modal")
        seen.clear()
        M = importlib.import_module("habit_modal")
        # who reads the Hub, and how many at once
        assert [n for n, kw in seen.items() if kw.get("secrets")] == ["fetch"] and seen["fetch"]["max_containers"] == M.HF_WORKERS == 4 and seen["fetch"]["retries"] == 1
        assert not any("gpu" in kw for kw in seen.values()) and all(kw.get("timeout") for kw in seen.values())
        assert all(list(kw.get("volumes", {}).values()) == [M.vol] for kw in seen.values()), "_code() reloads the volume, so it must be mounted"
        code = (HERE / "habit_modal.py").read_text()
        assert "gpu=" not in code and "ThreadPool" not in code and "concurrent" not in code and "upload" not in code.split('"""', 2)[2]
        users = {f.name for f in ast.walk(ast.parse(code)) if isinstance(f, ast.FunctionDef) for n in ast.walk(f) if isinstance(n, ast.Name) and n.id in ("_save", "_get", "HfApi")}
        assert users == {"fetch", "download"}, users
        assert "NEVER start two" in code and "none beside another packer" in code
        for many, fine in (("1", True), ("4", True), ("5", False), ("0", False)):
            with mock.patch.dict(os.environ, OPI_HABIT_DOWNLOADS=many):
                space = {"__name__": "x", "__file__": str(HERE / "habit_modal.py")}
                try:
                    exec(compile(code, "habit_modal.py", "exec"), space)
                except ValueError:
                    assert not fine, many
                    continue
                assert fine and space["HF_WORKERS"] == int(many), many
        tmp = Path(tempfile.mkdtemp(prefix="opi-habit-modal-"))
        busy = []

        def save(source, name, root):
            assert source == "habit" and not busy and name.startswith("full/") and not any(c in name for c in H.NEVER)
            busy.append(name)
            order.append(name)
            (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw / name, Path(root) / name)
            busy.clear()
        with (mock.patch.object(BM, "_save", save), mock.patch.object(M, "WORK", str(tmp / "vol")), mock.patch.object(M, "RAW", str(tmp / "raw")),
              mock.patch.object(M, "WORKERS", 1), mock.patch.object(H, "check_plan", lambda eps, names, whole: None)):
            inside = REPO / "outputs" / "sheets"
            assert "inside the repository" in stops(M.pilot, str(inside)) and "inside the repository" in stops(M.sheets, str(inside), "", True)
            assert not order and not inside.exists() and not (tmp / "vol").exists(), "refused before anything was read"
            assert "--pilot" in stops(M.plan, "S9876", False), "a plan of some scenarios goes to the pilot's store"
            T.quiet(M.pilot, str(tmp / "out"))
            first = list(order)
            # the same with a video that arrives damaged: its shard has failed, nothing is finished, and the next run packs that shard alone
            head = f"full/videos/chunk-000/{H.cameras()[0]}/episode_000004.mp4"

            def damaged(source, name, root):
                save(source, name, root)
                if name == head:
                    TG.cut_video(Path(root) / name, 40, 60)
            with mock.patch.object(M, "WORK", str(tmp / "vol2")), mock.patch.object(BM, "_save", damaged):
                assert "some shards failed" in stops(T.quiet, M.pilot, str(tmp / "out2"))
                store = M._root(True) / "habit"
                assert not (tmp / "out2").exists() and not (store / "meta" / "info.json").exists() and H.todo(store) == [1]
                assert T.quiet(M._shards, "", True, "S9876/4") == 0 and "S9876/4" in stops(T.quiet, M.finish, True)
                order.clear()
                BM._save = save
                T.quiet(M.shards, "", True)
                assert order and all("chunk-000" in n for n in order) and H.todo(store) == []
                T.quiet(M.finish, True)
                assert json.loads((store / "meta" / "info.json").read_text())["episodes"] == 5
    sys.modules.pop("bimanual_modal", None)
    pilot = tmp / "vol" / "habit-pilot" / "stage" / "datasets" / "v2" / "habit"
    assert [p.name for p in (tmp / "vol").iterdir()] == ["habit-pilot"] and (pilot / "meta" / "info.json").exists()
    assert sorted(p.name for p in (tmp / "out").iterdir()) == ["S6759.jpg", "S6759.txt", "S9876.jpg", "S9876.txt", "index.csv", "stats.json"]
    stats = json.loads((tmp / "out" / "stats.json").read_text())
    assert stats["packed"] == 5 and stats["scenarios"] == 2 and 0 <= stats["gripper"][0] < stats["gripper"][1] == 100 and stats["gripper_targets_open"] > 0.4
    assert not any((tmp / "raw").iterdir()), "the downloads are deleted after each shard"
    # each file once: three lists, a table for each planned episode, three videos for each one that stays
    assert len(first) == len(set(first)) == 3 + 6 + 3 * 5 and not any(f"{JUMPS:06d}.mp4" in n for n in first)


IN_IMAGE = r'''
"""One warm container: habit_modal.py's own functions, one after the other. The volume is out of sight before each call and only reload() brings it back."""
import contextlib, fcntl, importlib, io, json, os, shutil, sys, types
from pathlib import Path

image, raw, repo = (Path(a) for a in sys.argv[1:])
mount, committed, seen, now, reloads = image / "data", image / "committed", {}, [], []


def open_files():
    for fd in os.listdir("/dev/fd"):
        with contextlib.suppress(OSError):
            yield os.readlink(f"/proc/self/fd/{fd}") if sys.platform == "linux" else fcntl.fcntl(int(fd), fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0").decode()


class Volume:
    def reload(self):
        assert self in seen["open-pi-habit"][now[-1]].get("volumes", {}).values(), f"{now[-1]} does not mount the volume"
        left = [p for p in open_files() if p.startswith((str(mount), str(committed)))]
        assert not left, f"{now[-1]}: there are open files preventing the operation: {left}"
        if committed.exists():
            committed.rename(mount)
        reloads.append(now[-1])

    def commit(self):
        pass


class Any:                                       # Image, Secret: whatever is asked of them
    def __getattr__(self, name):
        return lambda *a, **kw: self


class App:
    def __init__(self, name):
        self.seen = seen.setdefault(name, {})

    def function(self, **kw):
        return lambda f: self.seen.update({f.__name__: kw}) or f

    def local_entrypoint(self):
        return lambda f: f


volume = Volume()
sys.modules["modal"] = types.SimpleNamespace(App=App, Image=Any(), Secret=Any(), is_local=lambda: False, Volume=types.SimpleNamespace(from_name=lambda *a, **kw: volume))
sys.path.insert(0, str(image / "root"))
import habit_modal as M
assert not any(Path(p).resolve().is_relative_to(repo) for p in sys.path if p), sys.path
M.CODE, M.WORK, M.RAW, M.WORKERS = str(image) + M.CODE, str(mount) + M.WORK.removeprefix(M.DATA), str(image / "tmp"), 1


def call(f, *a):
    if mount.exists():
        mount.rename(committed)
    now.append(f.__name__)
    n = len(reloads)
    with contextlib.redirect_stdout(io.StringIO()):
        out = f(*a)
    assert len(reloads) == n + 1, f"{f.__name__} read the volume {len(reloads) - n} times"
    return out


def save(source, name, root):
    (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(raw / name, Path(root) / name)


if __name__ == "__main__":
    sys.path.insert(0, M.CODE)
    import bimanual_modal, habit
    sys.path.remove(M.CODE)
    bimanual_modal._save, habit.check_plan = save, lambda eps, names, whole: None
    call(M.fetch, "plan", 0, True)
    ks = call(M.names_remote, "shards", "", True)
    for k in ks:
        assert "error" not in call(M.fetch, "pack", k, True), k
    for _ in range(2):                           # the second time as in a container that has done it before
        assert call(M.names_remote, "shards", "", True) == []
        stats = call(M.finish_remote, True, "")
        names = call(M.names_remote, "sheets", "", True)
        jpegs = [call(M.sheet_remote, s, True)[0][:2] for s in names]
        index = call(M.index_remote, names)
        lists = call(M.screen_remote, True)
        assert sorted(lists) == ["habit.csv", "scenarios.csv", "summary.txt"] and len(lists["habit.csv"].splitlines()) == 6, lists
    assert set(reloads) == set(seen["open-pi-habit"]), "a function was not run"
    files = {n: str(Path(m.__file__).resolve()) for n, m in list(sys.modules.items()) if getattr(m, "__file__", None)}
    assert not [f for f in files.values() if f.startswith(str(repo))], files
    print(json.dumps(dict(shards=len(ks), packed=stats["packed"], names=names, jpegs=[j.hex() for j in jpegs], index=len(index.splitlines()),
                          modules=sorted(n for n, f in files.items() if f.startswith(str(image))))))
'''


def test_image():
    """A container has what the image definition ships and nothing else of the repo. So the definition is read with a stand-in for modal, those files alone are
    laid out as in the image, and an isolated Python (-I: no PYTHONPATH, no current folder) runs every function there, finish and its imports included."""
    code, shipped, pips = (HERE / "habit_modal.py").read_text(), [], []

    class Image:
        def debian_slim(self, **kw):
            assert kw == {"python_version": "3.12"}
            return self

        def pip_install(self, *names):
            pips.extend(names)
            return self

        def env(self, kw):
            return self

        def add_local_dir(self, src, dst, ignore):
            shipped.extend((f, f"{dst}/{f.relative_to(src)}") for f in sorted(Path(src).rglob("*")) if f.is_file() and not ignore(f.relative_to(src)))
            return self

        def add_local_file(self, src, dst):
            shipped.append((Path(src), dst))
            return self
    stub = mock.MagicMock(Image=Image())
    stub.is_local.return_value = True
    with mock.patch.dict(sys.modules, modal=stub):
        exec(compile(code, "habit_modal.py", "exec"), {"__name__": "x", "__file__": str(HERE / "habit_modal.py")})
    # this test's own packages are ones of the image, so an import that works below works there too
    here = json.loads(next(x for x in Path(__file__).read_text().splitlines() if x.startswith("# dependencies = ")).split(" = ", 1)[1])
    assert set(here) <= set(pips), set(here) - set(pips)
    tmp = Path(tempfile.mkdtemp(prefix="opi-habit-image-")).resolve()
    for src, dst in [*shipped, (HERE / "habit_modal.py", "/root/habit_modal.py")]:           # Modal itself puts the file it runs into /root
        to = tmp / "image" / dst.lstrip("/")
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, to)
    (tmp / "run.py").write_text(IN_IMAGE)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPI_", "PYTHON"))}
    p = subprocess.run([sys.executable, "-I", str(tmp / "run.py"), str(tmp / "image"), str(raw_files().resolve()), str(REPO)], env=env, cwd=tmp, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    out = json.loads(p.stdout.splitlines()[-1])
    assert out["shards"] == 2 and out["packed"] == 5 and out["names"] == ["S6759", "S9876"] and out["jpegs"] == ["ffd8"] * 2 and out["index"] == 3, out
    assert {"habit", "habit_modal", "bimanual_modal", "v2_frames", "stats_v2", "pack_v2", "common", "fast_record", "wrong_text", "fd_lru", "loader", "latents"} <= set(out["modules"]), out
    print(f"  {len(shipped)} files in the image, {len(out['modules'])} of our modules imported from there", flush=True)


def arms(n, left=0.0, right=0.0, grip=100.0):
    """A step's state (= its targets): each hand goes this many centimetres along x, both grippers at grip."""
    S = np.zeros((n, 14), np.float32)
    S[:, 0], S[:, 7] = np.linspace(0, left, n), np.linspace(0, right, n)
    S[:, GRIPS] = grip
    return S


def test_person():
    import filter_v2 as Fl
    import human_steps as P
    from load_options import LoadOptions
    from v2_frames import V2Frames
    put, n = "put an item into the mailer box", 30
    one = lambda S, text=put, A=None: P.judge(S, S if A is None else A, 0, len(S), text)
    assert one(arms(n)) == "human" and one(arms(n, 3, 4)) == "human", "both hands open and near-still on a text of handling"
    assert one(arms(n, 0, 10.1)) == one(arms(n, 40, 0)) == "open_moved", "open hands that push a lid or spread flaps are the robot's work"
    assert one(arms(n, grip=95)) == "" and one(arms(n, grip=95.1)) == "human"
    held, asked = arms(n), arms(n)
    held[12, 13], asked[12, 6] = 60, 60
    assert one(held) == "" and one(arms(n), A=asked) == "", "one row of a shut gripper, measured or commanded, on either hand"
    for t in ("", None, "release the box", "lift both hands away from the flaps", "putty"):
        assert one(arms(n), t) == "", t
    steps = {t.format(arm="left") for t in H.STEPS.values() if t}
    free = {t for t in steps if not P.VERBS.match(t)}
    assert free and all(t.startswith(("release ", "lift both hands")) for t in free), free
    back = np.r_[arms(10, 30), arms(10, 30)[::-1]]
    assert one(back) == "open_moved", "a hand that returns to where it began has moved"
    # an episode: the robot's step, two of the person's side by side, the robot's, the person's
    S = np.concatenate([arms(20, 30, grip=20), arms(20), arms(10), arms(20, 30, grip=20), arms(10)])
    rows, texts = [0, 20, 40, 50, 70], [put] * 5
    got = P.screen(S, S, rows, texts)
    assert got == dict(steps=5, human=3, open_moved=0, skip=[20, 50, 70, 80]) and P.skipped(got["skip"]) == 40, got
    assert P.screen(S, S, None, None)["skip"] == P.screen(S, S, [], [])["skip"] == [], "an episode without step labels"

    # filter_v2.py on a store: A has one episode with a person's step and two clean ones; the person does most of B; one episode of C is all the person's
    work = lambda n, k: np.r_[arms(n // 2, 30 + k, 5, grip=100), arms(n - n // 2, 20, 30 + k, grip=10)]
    mixed = np.concatenate([work(40, 0), arms(20), work(40, 1)])
    eps = [("A", mixed, [0, 40, 60]), ("A", work(80, 2), [0]), ("A", work(80, 3), [0, 40]),
           ("B", np.concatenate([arms(60), work(20, 4)]), [0, 60]), ("B", work(20, 5), [0]),
           ("C", arms(40), [0]), ("C", work(80, 6), [0]), ("C", work(80, 7), None)]
    store = lambda: make_store(Path(tempfile.mkdtemp(prefix="opi-habit-person-")), "habit", [episode(len(s), s, np.r_[s[1:], s[-1:]], robot=E, fps=10.0, step=2) for _, s, _ in eps])

    def label(root):
        import pyarrow as pa
        import pyarrow.parquet as pq
        f = root / "habit" / "meta" / "episodes.parquet"
        t = pq.read_table(f).append_column("source_task", pa.array([s for s, _, _ in eps]))
        t = t.append_column("subtask_rows", pa.array([r for *_, r in eps], pa.list_(pa.int32())))
        pq.write_table(t.append_column("subtasks", pa.array([None if r is None else [put] * len(r) for *_, r in eps], pa.list_(pa.string()))), f)
        return root
    root = label(store())
    found = T.quiet(Fl.run_source, root / "habit", 1)
    human = [P.REASON in x["reasons"] for x in sorted(found, key=lambda x: x["episode"])]
    assert human == [False, False, False, True, True, True, False, False], human
    lines = {x["scenario"]: x for x in P.table(found)}
    assert [lines[s]["verdict"] for s in "ABC"] == ["drop steps", "drop scenario", "drop steps"] and [lines[s]["rows_dropped"] for s in "ABC"] == [20, 100, 40], lines
    lists = root / "lists"
    Fl.write_lists(lists, "habit", found)
    text, summ = Fl.summarise({"habit": found})
    assert summ["habit"]["reasons"]["human_done"] == 3 and "human" in text.splitlines()[0]
    read = Fl.read_lists(lists, "habit")
    assert read[0]["skip_rows"] == [40, 60] and all(not read[e]["skip_rows"] for e in range(1, 8)) and read[3]["reasons"][-1] == "human_done" and not read[3]["keep"]

    # the loader: only this rule's reasons, so that the made-up pictures and arms do not decide
    plain = [dict(x, reasons=[r for r in x["reasons"] if r == P.REASON], trim_start=0, trim_end=0) for x in found]
    Fl.write_lists(lists, "habit", plain)
    load = lambda **kw: T.quiet(V2Frames, "habit", "train", root=root, options=LoadOptions(idle=0, **kw))
    f = load(filter_dir=str(lists))
    drawn = lambda f, e: set(range(f.ep_len[e])) if f.sample_rows is None else set(f.stored_row[f.sample_rows[f.ep[f.sample_rows] == e]].tolist())
    assert set(f.ep_len) == {0, 1, 2, 6, 7} and f.ep_len[0] == 100, "the episode keeps its length"
    assert drawn(f, 0) == set(range(100)) - set(range(40 - f.horizon + 1, 60)), "no chunk reaches into the person's step"
    assert drawn(f, 1) == set(range(80))
    f = load(filter_dir=str(lists), filter_ignore=("human_done",))
    assert set(f.ep_len) == set(range(8)) and drawn(f, 0) == set(range(100))
    # with the ends trimmed the packed rows still count
    Fl.write_lists(lists, "habit", [dict(x, trim_start=5 if x["episode"] == 0 else 0) for x in plain])
    f = load(filter_dir=str(lists), trim=True)
    assert f.ep_len[0] == 95 and drawn(f, 0) == set(range(5, 100)) - set(range(40 - f.horizon + 1, 60))
    # a list from before this column: read as it was, and nothing is skipped
    p = lists / "habit.csv"
    p.write_text("\n".join(x.rsplit(",", 1)[0] for x in p.read_text().splitlines()) + "\n")
    assert "skip_rows" not in p.read_text() and all(r["skip_rows"] == [] for r in Fl.read_lists(lists, "habit").values())
    assert drawn(load(filter_dir=str(lists)), 0) == set(range(100))
    # another source is not screened, whatever its steps say
    assert P.SCREENED == ("habit",)


def test_real():
    raw = os.environ.get("OPI_HABIT_META")
    if not raw:
        print("  skipped: OPI_HABIT_META is not set", flush=True)
        return
    tmp = Path(tempfile.mkdtemp(prefix="opi-habit-meta-"))
    (tmp / "full").mkdir()
    (tmp / "full" / "meta").symlink_to(Path(raw).resolve())
    rep = H.plan(tmp / "root" / "habit", tmp, H.pick_sets(), True)
    assert (rep["episodes"], rep["rows"], rep["scenarios"], rep["recovered_kept"]) == (8240, 2238408, 49, 595) and rep["left_out"] == {"gesture decides the target": 2323}
    assert sorted(rep["left_out_scenarios"]) == sorted(OUT) and rep["files"] == 32960
    p = H.G.read_plan(tmp / "root" / "habit")
    text = (tmp / "root" / "habit" / "meta" / "plan.json").read_text()
    lines = [json.loads(x) for x in (Path(raw) / "episodes.jsonl").read_text().splitlines()]
    assert not any(x["unit_name"] in text or x["input_key"][1] in text for x in lines[::50]) and all(len({u["extra"]["source_task"] for u in s}) == 1 for s in p["shards"])
    print(f"  {rep['shards']} shards, {rep['hours']} h", flush=True)


if __name__ == "__main__":
    T.main.__globals__.update({k: v for k, v in globals().items() if k.startswith("test_")})
    for k in [k for k in vars(T) if k.startswith("test_") and k not in globals()]:
        delattr(T, k)
    T.main()
