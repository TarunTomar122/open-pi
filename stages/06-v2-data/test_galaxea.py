# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the Galaxea source (galaxea.py, galaxea_modal.py) and of the R1 Lite robot, on made-up data; no downloads.

Run from the repo root:
  uv run stages/06-v2-data/test_galaxea.py              # every test
  uv run stages/06-v2-data/test_galaxea.py -k gripper   # names holding "gripper" (one name, no comma list)
  OPI_GALAXEA_TABLES=<folder with subsets/<set>/meta and data> uv run ... -k real    # the rules on the source's own tables

  registry    id 12, tag, 14 numbers, relative arm targets, two wrists; private everywhere; in the mix with a two-arm share and in the gates' list of stores
  gripper     packed and scaled grippers stay in 0 ... 1, state and action, any converter mix-up is caught
  drops       every rule of plan_set on an episode made to break it, and none on a good one
  misfiled    an episode with another task's steps is left out; paraphrases, few words and tiny sets are not
  lists       the two CSV files: 7,012 kept, 331 left out, 312 of them for their commands; check_plan refuses any other plan
  real        plan_set on the source's own tables gives the two files (only with OPI_GALAXEA_TABLES)
  texts       a task sentence for each set, step labels, the hand that does not move
  gaps        no drawn chunk, TD partner's or mixed draw's included, reaches into skip_rows
  decoy       the packer in a process of its own with a decoy OPI_DATA: nothing in it is opened, listed or written
  store       that store: numbers, pictures, wrists, split, gaps and served steps, one set a shard; a second run changes nothing
  videos      a video file that does not fit its episodes stops the plan and is named whole, --allow-odd-videos goes on
  losses      an episode or a wrist view that does not decode: the shard is packed again, finish stops, --accept-missing goes on
  outside     no sheet and no store inside a git repository, whatever git ignores, through a link or not
  backup      hf_backup.py refuses a set with a file of a source that may not be passed on; no set of today has one
  redirect    the Hub's relative redirects of small files are followed, and only the Hub gets the token
  sync        the picture-against-joints measure finds a shift it was given
  modal       the Modal job with a stand-in for modal: one function reads the Hub, at most 4 at once, one file at a time; no GPU,
              no upload, the second head camera never fetched; the pilot runs through into a store of its own; a set with a damaged
              video is a failed one until it is packed again
"""
from __future__ import annotations

import ast
import csv
import hashlib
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
import galaxea as G  # noqa: E402
import test_yam as T  # noqa: E402
from sources import EMBODIMENTS, SOURCES, SPLIT_TAGS, TAGS, TWO_WRISTS, label_problem  # noqa: E402
from test_v2_fixes import episode, make_store  # noqa: E402

GRIPS = [6, 13]
ZH = {"grab": "双手抓取杯子@Grab the cup with both hands", "left": "左手推门@Push the door with the left hand.", "bad": "unqualified", "ok": "qualified",
      "idle": "双手静止@Both hands stay still", "null": "null"}


def swing(n, seed=0, lead=2):
    """A good made-up recording of n native frames: every joint swings, the command runs `lead` frames ahead. Radians, 0 ... 100."""
    r = np.random.default_rng(seed)
    t = np.arange(n + lead)[:, None] / 15
    Q = 0.5 * np.sin(2 * np.pi * t * r.uniform(0.1, 0.25, 12) + r.uniform(0, 6, 12)) + r.uniform(-0.5, 0.5, 12)
    g = 50 + 49 * np.sin(2 * np.pi * t * r.uniform(0.1, 0.3, 2))
    d = {"observation.state.left_arm": Q[:n, :6], "observation.state.right_arm": Q[:n, 6:], "action.left_arm": Q[lead:, :6], "action.right_arm": Q[lead:, 6:],
         "observation.state.left_gripper": g[:n, :1], "observation.state.right_gripper": g[:n, 1:],
         "action.left_gripper": g[lead:, :1], "action.right_gripper": g[lead:, 1:],
         "observation.state.chassis": np.zeros((n, 6)), "observation.state.torso": np.zeros((n, 4)),
         "action.chassis.velocities": np.zeros((n, 3)), "action.torso.velocities": np.zeros((n, 6))}
    return {k: v.astype(np.float64).copy() for k, v in d.items()}


def labels(n, step=None, quality=None):
    """tasks.parquet's strings and the three label columns: step and quality are {first frame: key of ZH}."""
    tasks = {0: "Pour Water 20250614", **{i + 1: v for i, v in enumerate(ZH.values())}}
    at = {k: i + 1 for i, k in enumerate(ZH)}
    lab, q = np.full(n, at["grab"]), np.full(n, at["ok"])
    for x, marks in ((lab, step or {}), (q, quality or {})):
        for f in sorted(marks):
            x[f:] = at[marks[f]]
    return tasks, dict(task_index=lab, quality_index=q, coarse_task_index=np.zeros(n, np.int64))


def table(eps):
    """The columns of a set from [(recording, label columns)]."""
    out = {}
    for e, (d, lab) in enumerate(eps):
        n = len(d["action.left_arm"])
        for c, v in {**d, **lab, "episode_index": np.full(n, e), "frame_index": np.arange(n)}.items():
            out.setdefault(c, []).append(v)
    return {c: np.concatenate(v) for c, v in out.items()}


def plan_of(d, lab=None, name="Made_Up", n_episode=0):
    n = len(d["action.left_arm"])
    tasks, base = labels(n)
    t = table([(d, lab[1] if lab else base)])
    t["episode_index"] += n_episode
    return G.plan_set(name, t, tasks)[0]


# ---------- the robot ----------
def test_registry():
    import v2_frames as F
    src = SOURCES["galaxea"]
    assert EMBODIMENTS[src.embodiment] == 12 and sorted(EMBODIMENTS.values()).count(12) == 1 and src.embodiment == "r1lite_bimanual"
    assert (src.licence, src.redistribute, src.action, src.fps, src.step, src.horizon) == ("CC BY-NC-SA 4.0", False, "joint_abs", 15, 3, 8)
    assert TAGS["galaxea"] == SPLIT_TAGS["galaxea"] == "r1lite" and "galaxea" in TWO_WRISTS and len(B.WRIST_KEYS["galaxea"]) == 2
    e = "r1lite_bimanual"
    assert C.DIM_MASK[e] == [True] * 14 and C.STATE_ANGLES[e] == [] and e in C.RELATIVE and e not in C.ROTATIONS
    assert C.GRIPPER_ACTION[e] == C.GRIPPER_STATE[e] == "minmax" and F.WRIST_ROLL[e] == (5, 12)
    assert '"r1lite": "r1 lite two arms"' in (HERE.parent / "02-base-vla" / "v2.py").read_text()
    assert '"datasets/v2/galaxea/*"' in (HERE.parent / "00-set-the-table" / "data" / "hf_backup.py").read_text().split("NOT_BACKED_UP = [")[1].split("]")[0]
    # one split tag, one scale: another source under this one has to borrow galaxea's statistics
    assert not [n for n, s in SOURCES.items() if n != "galaxea" and SPLIT_TAGS.get(n, TAGS.get(n)) == "r1lite" and s.stats_from != "galaxea"]
    assert F.MIX_GROUPS["Bimanual"]["galaxea"] == F.DEFAULT_MIX["galaxea"] == 0.0145 and F.COOLDOWN_MIX["galaxea"] > 0.0145 and "galaxea" not in F.REASON_MIX
    assert F.group_of("galaxea") == "Bimanual" and not F.is_failure("galaxea")
    gates = (HERE.parent / "02-base-vla" / "modal" / "v2_gates.py").read_text()
    assert '"galaxea": "derived/bimanual/galaxea/stage/datasets/v2/galaxea"' in gates.split("IN_VOLUME = {")[1].split("}")[0]


def test_gripper():
    """Through the converter, a store's statistics and the loader's scaling: 0 ... 1, and 1 is open."""
    from v2_frames import Normaliser, V2Source
    d = swing(300, 3)
    cols = [d[c] for c in B.COLUMNS["galaxea"]]
    s, a = C.r1lite(*cols, 3)
    f = np.arange(0, 300, 3)
    assert s.shape == a.shape == (100, 14) and s.dtype == a.dtype == np.float32
    assert np.allclose(s[:, :6], np.degrees(d["observation.state.left_arm"][f]), atol=1e-4) and np.allclose(s[:, 7:13], np.degrees(d["observation.state.right_arm"][f]), atol=1e-4)
    assert np.allclose(a[:, :6], np.degrees(d["action.left_arm"][f + 2]), atol=1e-4), "the target is the window's last command"
    assert np.allclose(s[:, GRIPS], np.c_[d["observation.state.left_gripper"][f], d["observation.state.right_gripper"][f]], atol=1e-4), "the grippers were scaled"
    assert np.allclose(a[:, GRIPS], np.c_[d["action.left_gripper"][f + 2], d["action.right_gripper"][f + 2]], atol=1e-4)
    flat = C.r1lite(*[c[:, 0] if c.shape[1] == 1 else c for c in cols], 3)         # a source with plain gripper columns
    assert np.array_equal(flat[0], s) and np.array_equal(flat[1], a)
    over = [c * 1.5 - 10 if c.shape[1] == 1 else c for c in cols]                  # readings a little outside
    assert all(x[:, GRIPS].min() == 0 and x[:, GRIPS].max() == 100 for x in C.r1lite(*over, 3))

    root = make_store(Path(tempfile.mkdtemp(prefix="opi-r1-")), "galaxea", [episode(100, s, a, robot="r1lite_bimanual", fps=15.0, step=3),
                                                                           episode(100, s[::-1], a[::-1], robot="r1lite_bimanual", fps=15.0, step=3)])
    st = json.loads((root / "galaxea" / "meta" / "stats.json").read_text())
    N = Normaliser(st, "galaxea")
    for what, scaled, raw in (("state", N.state(s), s), ("action", N.action(a, s), a)):
        g = scaled[:, GRIPS]
        assert 0 <= g.min() < 0.05 and 0.95 < g.max() <= 1, (what, g.min(), g.max())
        assert (np.diff(g[np.argsort(raw[:, 6]), 0]) >= 0).all(), "1 = open"
        hot = N.action(raw * np.where(np.arange(14) % 7 == 6, 100, 1), s) if what == "action" else N.state(raw * np.where(np.arange(14) % 7 == 6, 100, 1))
        assert hot[:, GRIPS].max() <= 1, "even grippers of 0 ... 10000 are clipped, so finish() looks at the statistics too"
    assert all(max(st["keys"]["galaxea"][x]["p99"][k] for k in GRIPS) <= 100 for x in ("state", "action"))
    back = N.action_inverse(N.action(a, s), s)
    inside = (a[:, GRIPS] >= N.a_lo[GRIPS]) & (a[:, GRIPS] <= N.a_hi[GRIPS])
    assert np.allclose(back[:, GRIPS][inside], a[:, GRIPS][inside], atol=1e-2)
    src = V2Source(T.frames_of(root, "galaxea"), wrist=False)
    for i in range(0, len(src), 7):
        x = src.get(i)
        for v in (x["state"][GRIPS], x["actions"][:, GRIPS]):
            assert 0 <= v.min() and v.max() <= 1, (i, v)
        assert np.abs(np.asarray(x["actions"])).max() <= 1.5 + 1e-6
    # yam() on the same numbers is the mistake this converter is for: grippers of 0 ... 10000
    assert C.yam(np.concatenate(cols[:4], 1), np.concatenate(cols[4:], 1), 3)[0][:, GRIPS].max() > 5000


# ---------- which episodes ----------
def test_drops():
    n = 300
    good = plan_of(swing(n))
    assert good["left_out"] == "" and good["skip_rows"] == [] and good["n_rows"] == 100 and good["task"] == "pour the water" and 1 <= good["lag"] <= 3, good
    for lead, why in ((9, ""), (14, "commands out of time"), (0, "")):
        assert plan_of(swing(n, lead=lead))["left_out"] == why, lead

    def broken(change, **kw):
        d = swing(n)
        change(d)
        return plan_of(d, **kw)["left_out"]

    def off(d):                                       # as in Pour_Water_20250806_011: one joint's command is another number
        d["action.right_arm"][:, 2] += 0.6
    assert broken(off) == "commands do not match the joints"

    def late(d):                                      # the command follows the joints
        for a in ("left_arm", "right_arm"):
            d[f"action.{a}"] = np.r_[np.repeat(d[f"observation.state.{a}"][:1], 6, 0), d[f"observation.state.{a}"][:-6]]
    assert broken(late) == "commands out of time"

    def jump(d):
        d["observation.state.left_arm"][100:, 0] += 0.5
        d["action.left_arm"][98:, 0] += 0.5
    assert broken(jump) == "joint jump"

    def still(d):
        for c in d:
            if c.endswith("_arm"):
                d[c][:] = d[c][:1] * 0
    assert broken(still) == "no motion"

    def stuck(d):                                     # the joints stand for 1.3 s and the command goes on, a little
        for a in ("left_arm", "right_arm"):
            d[f"observation.state.{a}"][100:120] = d[f"observation.state.{a}"][100]
            d[f"observation.state.{a}"][120:] += d[f"observation.state.{a}"][119] - d[f"observation.state.{a}"][120]
            d[f"action.{a}"][120:] = np.r_[d[f"observation.state.{a}"][122:], np.repeat(d[f"observation.state.{a}"][-1:], 2, 0)]
    assert broken(stuck) == "frozen joints"

    def nan(d):
        d["observation.state.left_arm"][5, 1] = np.nan
    assert broken(nan) == "not finite"
    assert broken(lambda d: None, name="Pack_Medicines_Into_Medicine_Box_20250707_005", n_episode=50) == "listed by upstream as dirty"
    assert broken(lambda d: None, name="Pack_Medicines_Into_Medicine_Box_20250707_005", n_episode=51) == ""
    tasks, lab = labels(n)
    t = table([(swing(n), lab)])
    t["frame_index"][50:] += 1
    assert G.plan_set("x", t, tasks)[0]["left_out"] == "frames not regular"

    # rows: a row touched by one bad frame is skipped as a whole, and an episode with no free run of 8 rows is left out
    e = plan_of(swing(n), labels(n, quality={31: "bad", 47: "ok"}))
    assert e["left_out"] == "" and e["skip_rows"] == [10, 16] and e["parts"]["unqualified"] == 6, e
    d = swing(n)
    d["observation.state.chassis"][90:120, 3:] = 0.1
    d["observation.state.torso"][200:, 1] = np.radians(3)
    e = plan_of(d)
    assert e["skip_rows"][:2] == [30, 40] and e["skip_rows"][2] <= 200 // 3 <= e["skip_rows"][3] and e["parts"]["moving"] >= 12, e
    assert plan_of(swing(n), labels(n, step={150: "idle"}))["skip_rows"] == [50, 100]
    marks = {f: "bad" if i % 2 == 0 else "ok" for i, f in enumerate(range(18, n, 12))}
    assert plan_of(swing(n), labels(n, quality=marks))["left_out"] == "no trainable chunk"
    # a last row of one or two frames counts
    assert plan_of(swing(298))["n_rows"] == 100 and plan_of(swing(298), labels(298, quality={297: "bad"}))["skip_rows"] == [99, 100]


def test_misfiled():
    task = "connect the router cables"
    say = [["pick up the network cable with the left hand", "insert the ethernet plug into the router with the right hand"],
           ["pick up the network cable with your left hand", "insert the plug of the cable into the router using your right hand"],
           ["coordinate both hands to adjust the network cable", "insert the ethernet plug into the router"],
           ["grab the charger with the right hand", "plug the charger into the socket", task]]
    fridge = ["open the plastic bag with both hands", "put the iced tea in the refrigerator with your right hand", "close the refrigerator door"]
    good = {i: say[i % 4] for i in range(40)}
    assert G.words("Pick up the Cables with your left hand") == {"cable"}
    assert G.misfiled(task, good) == set()
    assert G.misfiled(task, {**good, 40: fridge}) == {40} and G.misfiled(task, {**good, 40: fridge, 41: fridge}) == {40, 41}
    assert G.misfiled(task, {**good, 40: ["carefully seat the ethernet connector inside the router port"]}) == set(), "a paraphrase"
    assert G.misfiled(task, {**good, 40: fridge + say[0]}) == set(), "the set's own steps are there too"
    assert G.misfiled(task, {**good, 40: [task], 41: [], 42: ["shake the right arm"]}) == set(), "nothing to judge by"
    assert G.misfiled("open the food or drink on the table", {i: [f"open the {w} box lid", f"pour the {w} into the plate"] for i, w in
                                                              enumerate(["noodle", "milk", "sugar", "soup", "juice"] * 4)}) == set(), "a set of many things"
    for few in ({0: fridge}, {0: say[0], 1: fridge}, {i: good[i] for i in range(8)} | {8: fridge}):
        assert G.misfiled(task, few) == set(), "too few episodes to tell which one is wrong"
    # through plan_set: its own reason, and a reason that was there before stays
    n, zh = 90, lambda s: "x@" + s
    tasks = {0: "Pour Water 20250614", 1: zh("pour the kettle water into the cup"), 2: "qualified", 3: zh("put the iced tea bottle in the refrigerator drawer")}
    lab = lambda k: dict(task_index=np.full(n, k), quality_index=np.full(n, 2), coarse_task_index=np.zeros(n, np.int64))
    eps = [(swing(n, i), lab(3 if i in (4, 7) else 1)) for i in range(12)]
    eps[7][0]["action.left_arm"][:, 1] += 0.7
    got = {e["src_episode"]: e["left_out"] for e in G.plan_set("x", table(eps), tasks) if e["left_out"]}
    assert got == {4: "steps of another task", 7: "commands do not match the joints"}, got


def test_lists():
    import collections
    s, out = G.sets(), G.left_out()
    why = collections.Counter(w for x in out.values() for w in x.values())
    assert len(s) == 76 and sum(x["episodes"] for x in s.values()) == 7343 and sum(x["kept"] for x in s.values()) == G.EPISODES == 7012
    assert sum(why.values()) == G.LEFT_OUT == 331 and all(x["episodes"] - x["kept"] == len(out.get(n, {})) for n, x in s.items())
    command = {"commands out of time", "commands do not match the joints"}
    assert sum(v for w, v in why.items() if w in command) == 312 and sum(v for w, v in why.items() if w not in command) == 19, why
    assert [(n, e) for n, x in out.items() for e, w in x.items() if w == "steps of another task"] == [(G.PILOT[0], 94)]
    bad = lambda n: sum(w in command for w in out[n].values())
    assert bad("Pour_Water_20250806_011") == 139 and s["Pour_Water_20250806_011"]["episodes"] == 201
    console = next(n for n in s if n.startswith("Bedside_Console"))
    assert bad(console) == s[console]["episodes"] == 109 and s[console]["kept"] == 0
    assert {(n, e) for n, x in out.items() for e, w in x.items() if w == "listed by upstream as dirty"} == G.DIRTY
    assert len(G.pick_sets()) == 75 and console not in G.pick_sets() and len({s[n]["task"] for n in G.pick_sets()}) == 52
    assert G.pick_sets(pilot=True) == list(G.PILOT) == G.pick_sets("Connect_Router_Cables, Storage_Tools_20250802")
    for spec in ("Storage_Tools", "Nothing", console):
        try:
            G.pick_sets(spec)
        except SystemExit:
            continue
        raise AssertionError(spec)

    def plan(name, change=lambda e: None):
        es = [dict(src_episode=i, left_out=out.get(name, {}).get(i, ""), task=s[name]["task"], n_rows=300) for i in range(s[name]["episodes"])]
        change(es)
        return {name: es}
    pour = "Pour_Water_20250806_011"
    G.check_plan({**plan(pour), **plan(G.PILOT[0])}, whole=False)
    first = next(iter(out[pour]))
    for change in (lambda es: es[first].update(left_out=""), lambda es: es[first].update(left_out="joint jump"), lambda es: es.pop(),
                   lambda es: es[0 if 0 not in out[pour] else 1].update(task="pour the tea")):
        try:
            G.check_plan(plan(pour, change), whole=False)
        except SystemExit as e:
            assert pour in str(e)
            continue
        raise AssertionError("a wrong plan passed")
    try:                                              # every set right, the total of rows is not
        G.check_plan({n: plan(n)[n] for n in s}, whole=True)
    except SystemExit as e:
        assert "2324348" in str(e)
    else:
        raise AssertionError("wrong rows passed")


def test_real():
    raw = os.environ.get("OPI_GALAXEA_TABLES")
    if not raw:
        print("  skipped: OPI_GALAXEA_TABLES is not set", flush=True)
        return
    names = sorted(p.name for p in (Path(raw) / "subsets").iterdir())
    for n in names:
        eps = {n: G.plan_episodes(Path(raw), n)}
        G.check_plan(eps, whole=False)
        kept = [e for e in eps[n] if not e["left_out"]]
        print(f"  {n}: {len(eps[n])} episodes, {len(kept)} kept, {sum(e['n_rows'] for e in kept)} rows, skipped {sum(b - a for e in kept for a, b in zip(e['skip_rows'][::2], e['skip_rows'][1::2]))}", flush=True)
        if kept:
            p = G.make_plan(eps)
            assert all(any(f"/{c}/" in f for c in G.cameras()) or "/data/" in f for f in G.files(p, range(len(p["shards"]))))
    assert names


def test_texts():
    from common import normalise_instruction
    for n, s in G.sets().items():
        assert s["task"] in G.TASKS.values() and len(s["task"].split()) >= 3 and normalise_instruction(s["task"]) == s["task"] and not label_problem(s["task"]), n
    assert G.task_text("Pour Water 20250614") == "pour the water" and G.task_text("Turn 0n The Food Pot") == "open and close the food pot lids"
    st = lambda raw: G.step_text(raw, "TASK")
    assert st(ZH["left"]) == "push the door with the left hand" and st("null") == st(ZH["idle"]) == "TASK"
    assert st("躯干前倾，右手抓杯子@The torso leans forward, then use the right hand to grab the cup") == "grab the cup"
    assert st("底盘后退@Move the chassis backward") == "TASK"
    assert G.wrong_hand("push with the left hand", 0.1, 2) and not G.wrong_hand("push with the left hand", 1.5, 2) and not G.wrong_hand("push it", 0.1, 2)
    n = 300
    e = plan_of(swing(n), labels(n, step={150: "left", 156: "grab"}))                    # a step under a second: its neighbour's text
    assert e["subtask_rows"] == [0] and e["subtasks"] == ["grab the cup with both hands"], e
    e = plan_of(swing(n), labels(n, step={99: "null", 108: "idle", 117: "left"}))        # two in a row: both have the next real step's
    assert e["subtask_rows"] == [0, 33] and e["subtasks"] == ["grab the cup with both hands", "push the door with the left hand"], e
    e = plan_of(swing(n), labels(n, step={150: "left", 285: "null", 294: "grab"}))      # two at the end: the last real step's
    assert e["subtask_rows"] == [0, 50] and e["subtasks"] == ["grab the cup with both hands", "push the door with the left hand"], e
    d = swing(n)
    for c in ("observation.state.left_arm", "action.left_arm"):
        d[c][150:] = d[c][150]
    e = plan_of(d, labels(n, step={150: "left"}))
    assert e["wrong_hand"] == 1 and e["subtasks"] == ["grab the cup with both hands", "pour the water"] and e["subtask_rows"] == [0, 50], e


# ---------- gaps ----------
def gap_store(patterns, n=60, seed=0):
    """A store whose episodes have these skip_rows. The first joint is 80 degrees and more inside a skipped row and under 40 outside, so a
    served target says where it comes from."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    r, eps = np.random.default_rng(seed), []
    for i, p in enumerate(patterns):
        S = np.cumsum(r.normal(0, 2.0, (n, 14)), 0).clip(-30, 30)
        S[:, GRIPS] = r.uniform(0, 100, (n, 2))
        A = np.r_[S[1:], S[-1:]] + r.normal(0, 1, (n, 14))
        A[:, GRIPS] = A[:, GRIPS].clip(0, 100)
        for a, b in zip(p[::2], p[1::2]):
            A[a:b, 0] = 90
        eps.append(episode(n, S, A, robot="r1lite_bimanual", fps=15.0, step=3, text="pour the water" if i % 2 else "make the tea"))
    root = make_store(Path(tempfile.mkdtemp(prefix="opi-gap-")), "galaxea", eps)
    f = root / "galaxea" / "meta" / "episodes.parquet"
    t = pq.read_table(f)
    pq.write_table(t.append_column("skip_rows", pa.array(patterns, pa.list_(pa.int64()))), f)
    return root


def test_gaps():
    from v2_frames import V2Mix, V2Source
    H, n, r = G.HORIZON, 60, np.random.default_rng(1)
    patterns = [[], [20, 30], [0, 5], [55, 60], [10, 11], [10, 14, 22, 23, 40, 41], [8, 9, 17, 18], [0, 60]]
    for _ in range(40):                               # and any others: 1 to 4 gaps of 1 to 9 rows
        x = np.zeros(n, bool)
        for _ in range(r.integers(1, 5)):
            a = int(r.integers(0, n))
            x[a: a + int(r.integers(1, 10))] = True
        patterns.append([int(v) for ab in G.runs(x) for v in ab])
    root = gap_store(patterns, n)
    bad = np.zeros((len(patterns), n), bool)
    for e, p in enumerate(patterns):
        for a, b in zip(p[::2], p[1::2]):
            bad[e, a:b] = True
    f = T.frames_of(root, "galaxea", idle=0)
    drawn = np.zeros_like(bad)
    drawn[f.ep[f.sample_rows], f.stored_row[f.sample_rows]] = True
    want = np.array([[not bad[e, i: i + H].any() for i in range(n)] for e in range(len(patterns))])
    assert np.array_equal(drawn, want), "exactly the chunks that touch no gap are drawn"
    assert want.any(1).sum() < len(patterns) and drawn[1, 12] and not drawn[1, 13:30].any() and drawn[1, 30]
    # what is served: the targets themselves, for every draw, its TD partner and every index of a mix
    s = V2Source(f, wrist=False)
    st = json.loads((root / "galaxea" / "meta" / "stats.json").read_text())
    from v2_frames import Normaliser
    N = Normaliser(st, "galaxea")
    top = float(N.rel[1][0])                          # the 99th percentile of target minus state: the marks lie beyond every other target

    def clean(i, x):
        k = int(s.rows[i])
        e, row = int(f.ep[k]), int(f.stored_row[k])
        assert not bad[e, row: row + H].any(), (e, row, patterns[e])
        raw = N.action_inverse(np.asarray(x["actions"])[:, :14], f.state[k])
        m = min(H, n - row)
        assert np.abs(raw[:m, 0] - np.clip(f.action[k: k + m, 0], f.state[k, 0] + float(N.rel[0][0]) - 60, f.state[k, 0] + top + 60)).max() < 0.05
        assert (f.action[k: k + m, 0] < 80).all(), "a target from inside a gap"
        return row
    seen = [clean(i, s.get(i)) for i in range(len(s))]
    assert len(seen) == want.sum()
    mix = V2Mix({"galaxea": s}, {"galaxea": 1.0})
    for i in np.random.default_rng(2).integers(0, len(mix), 400).tolist():
        k = int(s.rows[mix.locate(i)[1]])
        assert not bad[f.ep[k], f.stored_row[k]: f.stored_row[k] + H].any()
    # the same store without the column draws chunks across gaps: the test can fail
    import pyarrow.parquet as pq
    p = root / "galaxea" / "meta" / "episodes.parquet"
    pq.write_table(pq.read_table(p).drop_columns(["skip_rows"]), p)
    g = T.frames_of(root, "galaxea", idle=0)
    k = np.arange(len(g.ep)) if g.sample_rows is None else g.sample_rows
    assert any(bad[g.ep[i], g.stored_row[i]: g.stored_row[i] + H].any() for i in k)


# ---------- packing ----------
def video(path, pics, fps=15):
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=fps)
    s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = 160, 90, "yuv420p"
    s.codec_context.options = {"crf": "8"}
    for f in pics:
        c.mux(s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
    c.mux(s.encode())
    c.close()


SETS = {"Pour_Water_20250614_001": (120, 97, 90), "Make_Tea_20250701_002": (100, 110)}


@lru_cache(maxsize=1)
def raw_sets() -> Path:
    """Two made-up sets in the source's layout (LeRobot v3.0, several episodes to a video). In the first set, episode 1's commands do not
    match and episode 0 has rows of poor quality. As in the source, meta/episodes can name the wrong table file. Frame k of episode e shows a brightness that tells camera, episode and time."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    raw = Path(tempfile.mkdtemp(prefix="opi-galaxea-raw-"))
    for i, (name, lens) in enumerate(SETS.items()):
        base, eps = raw / "subsets" / name, []
        for e, n in enumerate(lens):
            d = swing(n, 10 * i + e)
            tasks, lab = labels(n, step={45: "left"}, quality={54: "bad", 78: "ok"} if (i, e) == (0, 0) else None)
            if (i, e) == (0, 1):
                d["action.left_arm"][:, 1] += 0.7
            eps.append((d, lab))
        tasks[0] = name.replace("_", " ").rsplit(" ", 1)[0]
        t = table(eps)
        vec = lambda v: pa.array(v.tolist(), pa.list_(pa.float32(), v.shape[1])) if v.ndim == 2 else pa.array(v)
        (base / "data" / "chunk-000").mkdir(parents=True)
        t, last = pa.table({c: vec(v) for c, v in t.items()}), sum(lens[:-1])       # the last episode is in a second file, and meta/episodes says the first
        pq.write_table(t.slice(0, last), base / "data" / "chunk-000" / "file-000.parquet")
        pq.write_table(t.slice(last), base / "data" / "chunk-000" / "file-001.parquet")
        (base / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
        pq.write_table(pa.table({"task_index": list(tasks), "__index_level_0__": list(tasks.values())}), base / "meta" / "tasks.parquet")
        at, cams = np.r_[0, np.cumsum(lens)], [*G.cameras(), *G.NEVER]
        cols = {"episode_index": list(range(len(lens))), "tasks": [[tasks[0]]] * len(lens), "length": list(lens), "data/chunk_index": [0] * len(lens),
                "data/file_index": [0] * len(lens), "dataset_from_index": at[:-1].tolist(), "dataset_to_index": at[1:].tolist()}
        for c in cams:
            cols |= {f"videos/{c}/chunk_index": [0] * len(lens), f"videos/{c}/file_index": [0] * len(lens),
                     f"videos/{c}/from_timestamp": (at[:-1] / 15).tolist(), f"videos/{c}/to_timestamp": (at[1:] / 15).tolist()}
        pq.write_table(pa.table(cols), base / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        (base / "meta" / "info.json").write_text(json.dumps(dict(
            codebase_version="v3.0", fps=15, features={}, data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")))
        for j, c in enumerate(G.cameras()):           # the second head camera has no file at all: reading it would fail
            pics = []
            for n in lens:
                for k in range(n):
                    im = np.full((90, 160, 3), 50 + 50 * j + k // 3, np.uint8)
                    im[:45] += 20
                    pics.append(im)
            video(base / "videos" / c / "chunk-000" / "file-000.mp4", pics)
    return raw


HOOK = '''
import os, sys
_decoy, _log = os.environ["DECOY"], os.environ["DECOY_LOG"]
def _hook(event, args):
    if event.split(".")[0] in ("open", "os", "shutil", "tempfile", "pathlib", "glob"):
        for a in args:
            if isinstance(a, bytes):
                a = os.fsdecode(a)
            if isinstance(a, (str, os.PathLike)) and os.path.abspath(os.fspath(a)).startswith(_decoy):
                fd = os.open(_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
                os.write(fd, f"{os.getpid()} {event} {os.fspath(a)}\\n".encode())
                os.close(fd)
sys.addaudithook(_hook)
'''


def tree(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "", p.stat().st_mtime_ns) for p in sorted(d.rglob("*"))}


@lru_cache(maxsize=1)
def packed():
    """(store root, what the packer printed, what was touched in the decoy): `galaxea.py all` in a process of its own, workers included."""
    tmp = Path(tempfile.mkdtemp(prefix="opi-galaxea-"))
    decoy, log, site, root = tmp / "decoy", tmp / "log.txt", tmp / "site", tmp / "root"
    # a trap that looks like a real data root: a plan, a finished store, filters and raw files that the packer could pick up
    for f, text in {"datasets/v2/galaxea/meta/plan.json": "{}", "datasets/v2/galaxea/meta/info.json": "{}", "datasets/v2/galaxea/reports/shard-0000.json": "{}",
                    "raw/v2/galaxea/subsets/x/meta/info.json": "{}", "derived/v2-quality/filter/galaxea.csv": "episode\n",
                    "derived/v2-quality/so100_calib.json": "{}"}.items():
        (decoy / f).parent.mkdir(parents=True, exist_ok=True)
        (decoy / f).write_text(text)
    site.mkdir()
    (site / "sitecustomize.py").write_text(HOOK)
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPI_")}
    env.update(OPI_DATA=str(decoy), DECOY=str(decoy.resolve()), DECOY_LOG=str(log), PYTHONPATH=str(site))
    before = tree(decoy)
    # the hook sees a reader of the decoy, in the process and in a worker of its own
    probe = ("import os, sys, multiprocessing as m\nif __name__ == '__main__':\n p = os.environ['DECOY'] + '/datasets/v2/galaxea/meta/plan.json'\n open(p).close()\n"
             " m.get_context('spawn').Process(target=open, args=(p,)).start()\n")
    (tmp / "probe.py").write_text(probe)
    subprocess.run([sys.executable, str(tmp / "probe.py")], env=env, check=True)
    assert len({x.split()[0] for x in log.read_text().splitlines()}) == 2, "the hook does not see what it must see"
    log.unlink()
    p = subprocess.run([sys.executable, str(HERE / "galaxea.py"), "all", "--raw", str(raw_sets()), "--root", str(root), "--workers", "2", "--made-up"],
                       env=env, cwd=tmp, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    after = tree(decoy)
    return root, p.stdout, (log.read_text() if log.exists() else "", before, after), env, tmp


def test_decoy():
    root, said, (touched, before, after), env, tmp = packed()
    assert touched == "", touched[:2000]
    assert before == after and set(p.name for p in root.iterdir()) == {"galaxea"}
    p = subprocess.run([sys.executable, str(HERE / "galaxea.py"), "plan", "--raw", "/x"], env=env, cwd=tmp, capture_output=True, text=True)
    assert p.returncode == 2 and "--root" in p.stderr, "a store root must be named: there is no default"
    for f in ("galaxea.py", "galaxea_modal.py"):
        code = (HERE / f).read_text()
        names = {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Attribute)}
        assert not names & {"data_root", "store_root", "Paths"} and "OPI_DATA" not in code.split('"""', 2)[2], f


def test_store():
    import pyarrow.parquet as pq
    import pack_v2
    root, said, _, env, tmp = packed()
    d = root / "galaxea"
    plan, info = json.loads((d / "meta" / "plan.json").read_text()), json.loads((d / "meta" / "info.json").read_text())
    assert [{u["extra"]["source_task"] for u in s} for s in plan["shards"]] == [{n} for n in sorted(SETS)], "one set a shard"
    assert plan["report"]["left_out"] == {"commands do not match the joints": 1} and plan["report"]["rows_skipped"] == 8
    assert plan["report"]["table_file_put_right"] == 2 and plan["report"]["odd_video_times"] == {}
    et = pq.read_table(d / "meta" / "episodes.parquet").to_pylist()
    assert [(e["source_task"], e["src_episode"]) for e in et] == [("Make_Tea_20250701_002", 0), ("Make_Tea_20250701_002", 1), ("Pour_Water_20250614_001", 0), ("Pour_Water_20250614_001", 2)]
    assert [e["n_rows"] for e in et] == [34, 37, 40, 30] and [e["skip_rows"] for e in et] == [[], [], [18, 26], []], "packed whole, the gap marked"
    assert et[2]["instruction"] == "pour the water" and et[2]["subtasks"] == ["grab the cup with both hands", "push the door with the left hand"] and et[2]["subtask_rows"] == [0, 15]
    assert all(e["split"] == pack_v2.split_of(f"galaxea/{e['source_task']}/{e['src_episode']}") for e in et)
    assert info["embodiment_id"] == 12 and info["redistribute"] is False and info["licence"] == "CC BY-NC-SA 4.0" and info["step_texts"] is True
    for k, name in enumerate(sorted(SETS)):
        t = pq.read_table(d / "data" / f"shard-{k:04d}.parquet")
        S, A, ep, row = np.array(t["state"].to_pylist()), np.array(t["action"].to_pylist()), t["episode"].to_numpy(), t["row"].to_numpy()
        for e in np.unique(ep):
            u = et[int(e)]
            rec = swing(u["length"], 10 * list(SETS).index(name) + u["src_episode"])
            s, a = C.r1lite(*[rec[c].astype(np.float32) for c in B.COLUMNS["galaxea"]], 3)
            assert np.allclose(S[ep == e], s, atol=1e-3) and np.allclose(A[ep == e], a, atol=1e-3)
        assert 0 <= S[:, GRIPS].min() and 50 < S[:, GRIPS].max() <= 100 and A[:, GRIPS].max() <= 100
        import wrist_pair
        for j, (tar, off, size) in enumerate([(d / "frames" / f"shard-{k:04d}.tar", t["jpeg_offset"], t["jpeg_size"])] + [
                (wrist_pair.paths(d, s, k)[0], *(pq.read_table(wrist_pair.paths(d, s, k)[1])[c] for c in ("wrist_offset", "wrist_size"))) for s in wrist_pair.SIDES]):
            for r, im in zip(row, G._pictures(tar, off.to_pylist(), size.to_pylist())):
                im = np.asarray(im)
                assert im.shape == (256, 256, 3) and abs(im.mean() - (60 + 50 * j + r)) < 3, (name, j, r, im.mean())
        rev = json.loads(G.review_path(d, k).read_text())
        assert rev["near_blank"] == dict(head=0, left=0, left_missing=0, right=0, right_missing=0) and len(rev["episodes"]) == 2
        assert (d / "reports" / f"sheet-{k:04d}.png").read_bytes()[:4] == b"\x89PNG"
    st = json.loads((d / "meta" / "stats.json").read_text())
    assert max(st["keys"]["galaxea"]["state"]["p99"][k] for k in GRIPS) <= 100 and "SKIPPED" in said
    # the loader on it
    f = T.frames_of(root, "galaxea", idle=0)
    full = np.concatenate([np.arange(len(f.ep)) if f.sample_rows is None else f.sample_rows])
    assert not any(int(f.ep[k]) == 2 and 11 <= int(f.stored_row[k]) < 26 for k in full) and any(int(f.ep[k]) == 2 for k in full)
    # its steps are declared: a draw has the step of its row, and none where the source said nothing about the arms
    from v2_frames import V2Source
    s = V2Source(f, wrist=False)
    pour = {int(f.stored_row[s.row(i)]): s.get(i, 1) for i in range(len(s)) if int(f.ep[s.row(i)]) == 2}
    assert f.robot_steps and all(x["instruction"] == "pour the water" and x["reason"] == dict(
        role="task", subtask="grab the cup with both hands" if r < 15 else "push the door with the left hand", subtask_only=True) for r, x in pour.items()), pour.keys()
    # a second run finds everything done and writes no shard again; a new plan over packed shards is refused
    keep = {n: v for n, v in tree(d).items() if n.endswith((".tar", "shard-0000.parquet", "shard-0001.parquet"))}
    run = lambda job: subprocess.run([sys.executable, str(HERE / "galaxea.py"), job, "--raw", str(raw_sets()), "--root", str(root), "--made-up"],
                                     env=env, cwd=tmp, capture_output=True, text=True)
    again = run("pack")
    assert again.returncode == 0 and again.stdout.strip() == "" and keep == {n: v for n, v in tree(d).items() if n in keep}, again.stdout + again.stderr
    p = run("plan")
    assert p.returncode != 0 and "packed shards" in p.stderr


def stops(f, *a, **kw) -> str:
    try:
        f(*a, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError(f"{f.__name__} did not stop")


def test_videos():
    import pyarrow as pa
    import pyarrow.parquet as pq

    def times(where, lens=(150, 120, 90, 60, 75)):
        """video_times where episode e is said to be in file where[e][0] from where[e][1] seconds on."""
        ds = types.SimpleNamespace(episodes=[dict(episode_index=e, length=n, video={"c": dict(file=(0, f), t0=t0, t1=t0 + n / 15)})
                                             for e, ((f, t0), n) in enumerate(zip(where, lens))])
        ds.video = lambda e, c: (Path(f"file-{ds.episodes[e]['video'][c]['file'][1]}"), 0)
        return G.video_times(ds, ["c"])
    good = [(0, 0), (0, 10), (0, 18), (1, 0), (1, 4)]
    assert times(good) == {}
    # episode 2 is said to be in the other file: a check per episode blamed 3. The file is named, with 2 among its episodes.
    odd = times([(0, 0), (0, 10), (1, 0), (1, 0), (1, 4)])
    assert set(odd) == {"file-1"} and "episodes 2, 3, 4;" in odd["file-1"], odd
    odd = times([(0, 0), (1, 10), (0, 18), (1, 0), (1, 4)])
    assert set(odd) == {"file-0", "file-1"} and "episodes 0, 2;" in odd["file-0"] and "episodes 1, 3, 4;" in odd["file-1"], odd
    odd = times([(0, 0), (0, 10), (1, 9), (1, 0), (1, 4)])                            # it follows on by chance, but out of order
    assert set(odd) == {"file-1"} and "episode 2 comes after episode 4" in odd["file-1"], odd

    raw, root = Path(tempfile.mkdtemp(prefix="opi-odd-")) / "raw", Path(tempfile.mkdtemp(prefix="opi-odd-"))
    shutil.copytree(raw_sets(), raw)
    name, cam = "Pour_Water_20250614_001", G.cameras()[1]
    f = raw / "subsets" / name / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    t = pq.read_table(f).to_pydict()
    t[f"videos/{cam}/from_timestamp"][1] += 0.2                                        # one wrong time in one camera, of a left-out episode
    pq.write_table(pa.table(t), f)
    file = f"subsets/{name}/videos/{cam}/chunk-000/file-000.mp4"
    run = lambda *a: subprocess.run([sys.executable, str(HERE / "galaxea.py"), "plan", "--raw", str(raw), "--root", str(root), "--made-up", *a],
                                    capture_output=True, text=True)
    p = run()
    assert p.returncode != 0 and file in p.stderr and "episodes 0, 1, 2;" in p.stderr and "--allow-odd-videos" in p.stderr and not any(root.iterdir()), p.stderr
    p = run("--allow-odd-videos")
    assert p.returncode == 0 and list(json.loads(p.stdout)["odd_video_times"]) == [file], p.stdout + p.stderr


def cut_video(path: Path, frames: int, shade: int):
    """A video that ends early: what follows in it does not decode."""
    path.unlink()
    im = np.full((90, 160, 3), shade, np.uint8)
    im[:45] += 20
    video(path, [im] * frames)


def test_losses():
    raw, root = Path(tempfile.mkdtemp(prefix="opi-lost-")) / "raw", Path(tempfile.mkdtemp(prefix="opi-lost-"))
    shutil.copytree(raw_sets(), raw)
    store, tea, gone = root / "galaxea", "Make_Tea_20250701_002", "Make_Tea_20250701_002/1"
    G.write_plan(store, G.make_plan({s: G.plan_episodes(raw, s) for s in SETS}))
    head, left = (raw / "subsets" / tea / "videos" / c / "chunk-000" / "file-000.mp4" for c in G.cameras()[:2])
    pack = lambda k: T.quiet(G.pack, store, raw, k, 1)
    meta = lambda: sorted(p.name for p in (store / "meta").iterdir())
    good = {f: f.read_bytes() for f in (head, left)}
    assert pack(1)["lost"] == {} and G.todo(store) == {tea: [0]}
    assert "1 of 2 shards are not packed: 0 (Make_Tea" in stops(G.finish, root, False)

    # the head video ends before episode 1: a loss, not a done shard, and nothing is finished
    cut_video(head, 100, 60)
    r = pack(0)
    assert list(r["lost"]) == [gone] and r["lost"][gone].startswith("not packed: ") and (r["episodes"], r["planned"]) == (1, 2), r
    assert G.packed(store, 0) and G.todo(store) == {tea: [0]} and meta() == ["plan.json"]
    said = stops(G.finish, root, False)
    assert "3 of 4 planned episodes are packed" in said and f"--accept-missing {gone}" in said and meta() == ["plan.json"], said
    assert "not 7012" in stops(G.finish, root, True, gone) and meta() == ["plan.json"], "the real store holds the whole plan"
    for wrong in ("Make_Tea_20250701_002/7", f"{gone},Nothing/1"):
        assert "not in the plan" in stops(G.finish, root, False, wrong) and "not in the plan" in stops(G.todo, store, None, wrong)
    assert G.todo(store, accept=gone) == {}
    done = T.quiet(G.finish, root, False, gone)
    info = json.loads((store / "meta" / "info.json").read_text())
    assert done["packed"] == info["episodes"] == 3 and list(info["accepted_missing"]) == [gone]

    # the next run, with a good head video and a left wrist video that ends early: all of the shard is packed again
    head.write_bytes(good[head])
    cut_video(left, 100, 110)
    tars = [store / "frames" / f"shard-0000.tar.tmp{n}" for n in (7, 4711)] + [store / "data" / "shard-0000.parquet.tmp7"]
    other = store / "frames" / "shard-0001.tar.tmp7"
    for f in (*tars, other):
        f.write_bytes(b"x")
    r = pack(0)
    assert r["episodes"] == 2 and list(r["lost"]) == [gone] and r["lost"][gone].startswith("no wrist view: left "), r
    assert not any(f.exists() for f in tars) and other.exists(), "the half files of this shard go, another shard's stay"
    assert "4 of 4 planned episodes are packed, and 1 of them lack a wrist view" in stops(G.finish, root, False) and G.todo(store) == {tea: [0]}
    assert T.quiet(G.finish, root, False, gone)["packed"] == 4

    # and with everything good: only the wrist views are packed again, and there is nothing to accept
    left.write_bytes(good[left])
    tar = store / "frames" / "shard-0000.tar"
    before = tar.stat().st_mtime_ns
    assert pack(0)["lost"] == {} and tar.stat().st_mtime_ns == before and G.todo(store) == {}
    assert T.quiet(G.finish, root, False)["packed"] == 4 and json.loads((store / "meta" / "info.json").read_text())["accepted_missing"] == {}

    # a shard of which nothing decodes is not packed at all, and the next run tries again
    cut_video(head, 1, 60)
    head.write_bytes(head.read_bytes()[:40])
    for f in (store / "reports").glob("*shard-0000.json"):
        f.unlink()
    try:
        pack(0)
    except ValueError as e:
        assert "no episode of shard 0 decodes" in str(e)
    else:
        raise AssertionError("a shard without episodes passed")
    assert not G.packed(store, 0) and G.todo(store) == {tea: [0]}
    head.write_bytes(good[head])
    assert pack(0)["lost"] == {} and G.todo(store) == {}


def test_outside():
    from private_out import outside_repo
    tmp = Path(tempfile.mkdtemp(prefix="opi-out-")).resolve()
    repo, tree_ = tmp / "repo", tmp / "worktree"
    (repo / ".git").mkdir(parents=True)
    tree_.mkdir()
    (tree_ / ".git").write_text("gitdir: elsewhere\n")                                 # a worktree has a file there
    (repo / ".gitignore").write_text("outputs/\n")
    (tmp / "link").symlink_to(repo)
    assert outside_repo(tmp / "sheets" / "new") == tmp / "sheets" / "new"
    for d in (repo, repo / "docs" / "pilots" / "x", repo / "outputs" / "x", tree_ / "x", tmp / "link" / "x", tmp / "sheets" / ".." / "repo" / "x",
              HERE, HERE.parents[1] / "outputs" / "x"):
        said = stops(outside_repo, d)
        assert "inside the repository" in said and "--out" in said, d
    cwd = os.getcwd()
    try:                                              # a relative one is read from where the command runs
        os.chdir(repo)
        assert "inside the repository" in stops(outside_repo, "sheets")
    finally:
        os.chdir(cwd)
    p = subprocess.run([sys.executable, str(HERE / "galaxea.py"), "sheet", "--root", str(repo / "outputs")], capture_output=True, text=True)
    assert p.returncode != 0 and "--root" in p.stderr and "inside the repository" in p.stderr and sorted(x.name for x in repo.iterdir()) == [".git", ".gitignore"]


def test_backup():
    import hf_backup as H
    assert [s.name for s in H.SETS if H.not_ours_to_share(s, [f"{p.path}/x" for p in s.parts])] == [], "a set of today is stopped"
    s = lambda private: H.Set("made-up", private, "", [H.Part("datasets/v2")], "", "", "", "", "")
    files = ["datasets/v2/galaxea/frames/shard-0000.tar", "derived/bimanual/galaxea/stage/datasets/v2/galaxea/meta/info.json", "raw/v2/soar_fail/x",
             "datasets/v2/yam_abc/frames/shard-0000.tar", "docs/galaxea/x", "datasets/v2/galaxea.md"]
    assert H.not_ours_to_share(s(True), files) == files[:3]
    hub = types.ModuleType("huggingface_hub")
    hub.create_repo = mock.Mock(side_effect=AssertionError("a repository was made"))
    api, said = mock.Mock(), []
    for private in (False, True):
        with (mock.patch.dict(sys.modules, huggingface_hub=hub), mock.patch.object(H, "private_used_bytes", lambda: (0, [])), mock.patch.object(H, "say", said.append),
              mock.patch.object(H, "plan_set", lambda api, s, root, rehash: ({f: (1, 1) for f in files}, {}, {}, files, None, False))):
            try:
                H.cmd_sync(api, [s(private)], Path("/nowhere"), types.SimpleNamespace(private_limit_gb=100, rehash=False))
            except SystemExit:
                pass
        assert not api.mock_calls and any("STOPPED: 3 files" in x and "redistribute=False" in x for x in said), said
        said.clear()


def test_redirect():
    """bimanual_modal._get with a stand-in for requests: the Hub sends small files to a path on itself, large ones to another host."""
    import importlib
    stub, requests, asked = mock.MagicMock(), types.ModuleType("requests"), []
    stub.App.return_value.function = lambda **kw: (lambda f: f)
    stub.App.return_value.local_entrypoint = lambda *a, **kw: (lambda f: f)
    requests.RequestException = type("RequestException", (OSError,), {})
    to = {"small": "/api/resolve-cache/datasets/x/small", "large": "https://files.example/large"}

    def get(url, headers, **kw):
        if not url.startswith("https://"):
            raise requests.RequestException("no scheme")
        asked.append((url, headers))
        name = url.rsplit("/", 1)[1]
        first = "/resolve/" in url
        return types.SimpleNamespace(status_code=307 if first else 200, headers={"location": to[name]} if first else {}, is_redirect=first, raise_for_status=lambda: None)
    requests.get = get
    with mock.patch.dict(sys.modules, modal=stub, requests=requests), mock.patch.dict(os.environ, HF_TOKEN="made-up"), mock.patch("time.sleep", side_effect=AssertionError("it waited")):
        sys.modules.pop("bimanual_modal", None)
        BM = importlib.import_module("bimanual_modal")
        for name, url in (("small", "https://huggingface.co/api/resolve-cache/datasets/x/small"), ("large", to["large"])):
            asked.clear()
            assert BM._get("a/b", "rev", name).status_code == 200
            assert [u for u, _ in asked] == [f"https://huggingface.co/datasets/a/b/resolve/rev/{name}", url]
            assert ("Authorization" in asked[1][1]) == (name == "small")
    sys.modules.pop("bimanual_modal", None)


def test_sync():
    n, r = 200, np.random.default_rng(0)
    speed = np.abs(np.convolve(r.normal(0, 1, 3 * n + 60), np.ones(15) / 15, "same"))
    pos = np.cumsum(speed)
    S = np.zeros((n, 14))
    S[:, 0] = 5 * pos[30: 30 + 3 * n: 3]
    for late in (0, 6, -6):
        shown = pos[30 - late: 30 - late + 3 * n: 3]                     # the picture follows the joint `late` frames after
        x = np.arange(64)[None, None]
        g = 100 + 50 * np.sin((x + 3 * shown[:, None, None]) / 5) * np.ones((1, 64, 1))
        got, fit = G.sync(g, S)
        assert abs(got - late) <= 2 and fit > 0.5, (late, got, fit)
    assert G.sync(np.zeros((60, 8, 8)), S[:60]) == (0.0, 0.0)


def test_modal():
    """galaxea_modal.py with a stand-in for modal whose functions run here, and a download that copies files."""
    import importlib
    raw, seen, order = raw_sets(), {}, []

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
    hub = types.ModuleType("huggingface_hub")
    item = lambda p: types.SimpleNamespace(path=p.relative_to(raw).as_posix(), size=p.stat().st_size)

    class HfApi:
        def list_repo_tree(self, repo, path_in_repo, recursive, repo_type, revision):
            assert repo == SOURCES["galaxea"].repo and revision == SOURCES["galaxea"].revision
            return [item(p) for p in (raw / path_in_repo).rglob("*") if p.is_file()]
    hub.HfApi = HfApi
    with mock.patch.dict(sys.modules, modal=stub, huggingface_hub=hub):
        sys.modules.pop("bimanual_modal", None)
        BM = importlib.import_module("bimanual_modal")
        seen.clear()
        M = importlib.import_module("galaxea_modal")
        # who reads the Hub, and how many at once
        assert [n for n, kw in seen.items() if kw.get("secrets")] == ["fetch"] and seen["fetch"]["max_containers"] == M.HF_WORKERS <= 4
        assert not any("gpu" in kw for kw in seen.values()) and all(kw.get("timeout") for kw in seen.values()) and seen["fetch"]["retries"] == 1
        code = (HERE / "galaxea_modal.py").read_text()
        names = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.FunctionDef)]
        users = {f.name for f in names for n in ast.walk(f) if isinstance(n, ast.Name) and n.id in ("_save", "HfApi", "hf_hub_download", "snapshot_download")}
        assert users <= {"fetch", "download"}, users
        assert "ThreadPool" not in code and "allow_concurrent" not in code and "modal.concurrent" not in code and "upload" not in code.split('"""', 2)[2]
        for many in ("5", "0"):                       # the cap is checked where it is set
            try:
                exec(compile(code.replace("HF_WORKERS = 4 ", f"HF_WORKERS = {many} "), "galaxea_modal.py", "exec"), {"__name__": "x", "__file__": str(HERE / "galaxea_modal.py")})
            except ValueError as e:
                assert "HF_WORKERS" in str(e)
                continue
            raise AssertionError(f"HF_WORKERS = {many} passed")
        tmp = Path(tempfile.mkdtemp(prefix="opi-galaxea-modal-"))
        busy = []

        def save(source, name, root):
            assert source == "galaxea" and not busy and "head_right" not in name
            busy.append(name)
            order.append(name)
            (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw / name, Path(root) / name)
            busy.clear()
        real = G.pick_sets
        pick = lambda spec="", pilot=False, known=None: real(spec, False, known or list(SETS))
        with (mock.patch.object(BM, "_save", save), mock.patch.object(M, "WORK", str(tmp / "vol")), mock.patch.object(M, "RAW", str(tmp / "raw")),
              mock.patch.object(M, "WORKERS", 1), mock.patch.object(G, "pick_sets", pick), mock.patch.object(G, "check_plan", lambda eps, whole: None)):
            inside = HERE.parents[1] / "outputs" / "sheets"
            assert "inside the repository" in stops(M.pilot, str(inside)) and "inside the repository" in stops(M.sheets, str(inside), "", True)
            assert not order and not inside.exists() and not (tmp / "vol").exists(), "refused before anything was read"
            T.quiet(M.pilot, str(tmp / "out"))
            first = list(order)
            # the same with a video that arrives damaged: its set has failed, nothing is finished, and the next run packs that set alone
            tea = "Make_Tea_20250701_002"
            head = f"subsets/{tea}/videos/{G.cameras()[0]}/chunk-000/file-000.mp4"

            def damaged(source, name, root):
                save(source, name, root)
                if name == head:
                    cut_video(Path(root) / name, 100, 60)
            with mock.patch.object(M, "WORK", str(tmp / "vol2")), mock.patch.object(BM, "_save", damaged):
                assert "some sets failed" in stops(T.quiet, M.pilot, str(tmp / "out2"))
                store = M._root(True) / "galaxea"
                assert not (tmp / "out2").exists() and not (store / "meta" / "info.json").exists() and G.todo(store) == {tea: [0]}
                assert "some sets failed" in stops(T.quiet, M.shards, "", True)          # still damaged: still failed
                assert T.quiet(M._shards, "", True, f"{tea}/1") == 0 and f"{tea}/1" in stops(T.quiet, M.finish, True)
                T.quiet(M.finish, True, f"{tea}/1")
                assert list(json.loads((store / "meta" / "info.json").read_text())["accepted_missing"]) == [f"{tea}/1"]
                order.clear()
                BM._save = save
                T.quiet(M.shards, "", True)
                assert order and all(tea in n for n in order) and G.todo(store) == {}
                T.quiet(M.finish, True)
                assert json.loads((store / "meta" / "info.json").read_text())["episodes"] == 4
            order[:] = first
            try:
                M.plan("Pour", False)
            except SystemExit as e:
                assert "--pilot" in str(e)
            else:
                raise AssertionError("a plan of some sets went to the real store")
    pilot = tmp / "vol" / "galaxea-pilot" / "stage" / "datasets" / "v2" / "galaxea"
    assert sorted(p.name for p in (tmp / "vol").iterdir()) == ["galaxea-pilot"] and (pilot / "meta" / "wrist_pair.json").exists()
    assert sorted(p.suffix for p in (tmp / "out").iterdir()) == [".json"] * 3 + [".png"] * 2 + [".txt"] * 2
    assert json.loads((tmp / "out" / "stats.json").read_text())["packed"] == 4
    assert not any((tmp / "raw").iterdir()), "the downloads are deleted after each set"
    plan_reads = [n for n in order if "/videos/" not in n]
    assert len([n for n in order if "/videos/" in n]) == 6 and plan_reads and order.index(next(n for n in order if "/videos/" in n)) >= 8


if __name__ == "__main__":
    T.main.__globals__.update({k: v for k, v in globals().items() if k.startswith("test_")})
    for k in [k for k in vars(T) if k.startswith("test_") and k not in globals()]:
        delattr(T, k)
    T.main()
