# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the steps that people wrote (v2_frames.py: robot_step, info.json's step_texts), on made-up stores.

Run from the repo root:
  uv run stages/06-v2-data/test_step_texts.py              # every test
  uv run stages/06-v2-data/test_step_texts.py -k serve     # names holding "serve"

  serve       a robot store that declares its steps: each row's own step, the task as the instruction, value and partner as they were
  off         without the word, or with another value than true, columns or not: no step anywhere, the same samples
  bad         a store that declares steps it does not have, or rows that do not rise, is refused
  trim        a trimmed episode reads its steps by the packed row
  mix         drawn through V2Mix and the reasoning view; the mix's hash changes with the steps and only then
  unchanged   tracked hands (human1m_real, human1m_studio, egodex) and robots without the word give bit for bit the draws of the code
              before (git commit BEFORE; skipped without git history), sample, outline, texts, mix and hash

What the model sees of it (v2.v2_example): test_v2.py, test_robot_steps.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stats_v2  # noqa: E402
import test_human1m as TM  # noqa: E402
import test_yam as T  # noqa: E402
import v2_frames as F  # noqa: E402
from test_v2_fixes import episode, make_store  # noqa: E402

REPO = HERE.parent.parent
BEFORE = "0dab47e"           # v2 just before robots could declare their steps
TASK = "Pour the water."
ROWS, STEPS = [0, 10, 25, 40], ["pick up the jug", "pour the water", "", "put the jug down"]       # the second is the task again


def table(root, source, change):
    """Rewrite a store's episodes.parquet: change(pyarrow table) -> table."""
    import pyarrow.parquet as pq
    p = Path(root) / source / "meta" / "episodes.parquet"
    pq.write_table(change(pq.read_table(p)), p)


def declare(root, source, value=True):
    p = Path(root) / source / "meta" / "info.json"
    info = json.loads(p.read_text())
    info.pop("step_texts", None)
    p.write_text(json.dumps(info if value is None else dict(info, step_texts=value)))


def with_steps(root, source, rows, texts):
    import pyarrow as pa

    def change(t):
        t = t.drop_columns([c for c in ("subtask_rows", "subtasks") if c in t.column_names])
        return t.append_column("subtask_rows", pa.array(rows, pa.list_(pa.int64()))).append_column("subtasks", pa.array(texts, pa.list_(pa.string())))
    table(root, source, change)


def robot(source="droid", n=60, **kw):
    """A store of four episodes, the first and the last with steps, another task in the second; steps not declared yet."""
    r = np.random.default_rng(5)

    def ep(k, **e):
        S = np.c_[np.cumsum(r.normal(0, 0.01, (n, 3)), 0), r.normal(0, 0.3, (n, 3)), np.clip(r.normal(0.5, 0.4, n), 0, 1)]
        return episode(n, S, np.c_[r.normal(0, 0.02, (n, 6)), S[:, 6] > 0.5], robot="franka", **e)
    root = make_store(Path(tempfile.mkdtemp(prefix="opi-steps-")), source, [ep(k, text=TASK if k != 1 else "Open the drawer.", split="val" if k == 3 else "train") for k in range(4)], **kw)
    with_steps(root, source, [ROWS, [], [], ROWS], [STEPS, [], [], STEPS])
    return root


def same(a, b, but=()):
    assert a.keys() == b.keys()
    for k in a:
        if k in but:
            continue
        x, y = a[k], b[k]
        assert np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y, k


def test_serve():
    root = robot()
    off = F.V2Source(T.frames_of(root, "droid", idle=0), video="zeros", latents=object())
    declare(root, "droid")
    src = F.V2Source(T.frames_of(root, "droid", idle=0), video="zeros", latents=object())
    f = src.f
    assert f.robot_steps and not off.f.robot_steps and len(src) == len(off)
    want = lambda e, r: (None if e != 0 or 10 <= r < 40 else STEPS[0] if r < 10 else STEPS[3])
    seen = set()
    for i in range(len(src)):
        for draw in (None, i * 7 + 1):
            x, k = src.get(i, draw), src.row(i)
            step = want(int(f.ep[k]), int(f.stored_row[k]))
            assert x["reason"] == (None if step is None else dict(role="task", subtask=step, subtask_only=True)), (i, x["reason"])
            assert x["instruction"] in f.instructions[int(f.ep[k])], "the instruction is the task, never the step"
            assert src.outline(i, draw)["reason"] == x["reason"], "DrawCosts must count what is served"
            same(x, off.get(i, draw), but=("reason",))
            assert x["value"] is not None and x["value"]["task"] == off.get(i, draw)["value"]["task"]
            seen.add(step)
        assert src.partner(i) == off.partner(i)
    assert seen == {None, STEPS[0], STEPS[3]}
    assert f.shown_texts() == off.f.shown_texts(), "no step needs an embedding of its own"
    v = T.frames_of(root, "droid", "val", idle=0)
    assert v[(45, 3)]["reason"]["subtask"] == STEPS[3] and v[45]["reason"]["subtask"] == STEPS[3]


def test_off():
    root = robot()
    plain = F.V2Source(T.frames_of(root, "droid", idle=0))
    for value in (None, False, "true", 1, "yes", [True]):
        declare(root, "droid", value)
        s = F.V2Source(T.frames_of(root, "droid", idle=0))
        assert not s.f.robot_steps, value
        for i in range(0, len(s), 9):
            assert s.get(i, i)["reason"] is None and s.outline(i, i)["reason"] is None and s.f.step_at(s.row(i)) == ""
            same(s.get(i, i), plain.get(i, i))
    # stores that train no policy never write a step, whatever they say
    for name in ("droid_fail",):
        d = robot("droid")
        (d / "droid").rename(d / name)
        info = json.loads((d / name / "meta" / "info.json").read_text())
        src = F.SOURCES[name]
        (d / name / "meta" / "info.json").write_text(json.dumps(dict(info, source=name, role=src.role, family=src.key_family, step_texts=True)))
        assert not T.frames_of(d, name, idle=0).robot_steps


def test_bad():
    root = robot()
    declare(root, "droid")
    for rows, texts in (([ROWS[:3], [], [], ROWS], None), ([[0, 10, 10, 40], [], [], ROWS], None), ([[-1, 10, 25, 40], [], [], ROWS], None)):
        with_steps(root, "droid", rows, [STEPS, [], [], STEPS])
        try:
            T.frames_of(root, "droid", idle=0)
        except ValueError as e:
            assert "episode 0" in str(e)
            continue
        raise AssertionError(rows)
    table(root, "droid", lambda t: t.drop_columns(["subtasks"]))
    try:
        T.frames_of(root, "droid", idle=0)
    except ValueError as e:
        assert "step_texts" in str(e)
    else:
        raise AssertionError("steps that are not there were accepted")


def test_trim():
    root = robot()
    declare(root, "droid")
    f = T.frames_of(root, "droid", idle=0)
    f.stored_row = f.stored_row.copy()
    f.stored_row[f.ep == 0] += 35                     # as if 35 rows had been cut off the start
    i = int(np.flatnonzero(f.ep == 0)[0])
    assert f.robot_step(i) is None and f.robot_step(i + 4) is None and f.robot_step(i + 5)["subtask"] == STEPS[3]


def test_mix():
    root = robot()
    load = lambda: F.V2Source(T.frames_of(root, "droid", idle=0))
    before = F.V2Mix({"droid": load()}, {"droid": 1.0})
    declare(root, "droid")
    s = load()
    mix = F.V2Mix({"droid": s}, {"droid": 1.0})
    assert mix.contents()["hash"] != before.contents()["hash"] and mix.contents()["rows"] == before.contents()["rows"]
    assert mix.contents()["hash"] == F.V2Mix({"droid": load()}, {"droid": 1.0}).contents()["hash"]
    got = [mix.get(i, i) for i in range(0, len(mix), 5)]
    assert {x["reason"]["subtask"] for x in got if x["reason"]} == {STEPS[0], STEPS[3]}
    assert [mix.outline(i, i)["reason"] for i in range(0, len(mix), 5)] == [x["reason"] for x in got]
    # a labelled row shows its label in the reasoning view, and the step in the plain one
    lab = [dict(episode_index=0, frame=0, is_task=True, memory_in=None, effort="low", think="the jug is near", subtask="grasp the jug", memory_out=None,
                motion="move left", latest_subtask="grasp the jug", instruction=TASK)]
    view = T.quiet(F.ReasonView, s, lab)
    assert view.get(0, 1)["reason"]["think"] == "the jug is near" and not view.get(0, 1)["reason"].get("subtask_only") and s.get(0, 1)["reason"]["subtask_only"]
    with_steps(root, "droid", [ROWS, [], [], ROWS], [[STEPS[0], STEPS[1], "", "put the jug away"], [], [], STEPS])
    assert F.V2Mix({"droid": load()}, {"droid": 1.0}).contents()["hash"] != mix.contents()["hash"]


DUMP = r'''
import contextlib, hashlib, io, json, sys
from pathlib import Path
import numpy as np
code, root, out = sys.argv[1:4]
sys.path[:0] = [code + "/stages/06-v2-data", code + "/stages/00-set-the-table/data"]
import v2_frames as F
from load_options import LoadOptions
assert Path(F.__file__).resolve().is_relative_to(Path(code).resolve())
def digest(x):
    h = hashlib.sha256()
    def go(v):
        if isinstance(v, dict):
            for k in sorted(v):
                h.update(f"<{k}>".encode())
                go(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(f"[{len(v)}]".encode())
            for y in v:
                go(y)
        elif isinstance(v, (np.ndarray, np.generic)):
            v = np.asarray(v)
            h.update(str((v.dtype, v.shape)).encode() + np.ascontiguousarray(v).tobytes())
        else:
            h.update(repr(v).encode())
    go(x)
    return h.hexdigest()
R, draws = {}, np.random.default_rng(20261227).integers(0, 1 << 40, 24).tolist()
with contextlib.redirect_stdout(io.StringIO()):
    sets = {}
    for d in sorted(p.name for p in Path(root).iterdir()):
        for split in ("train", "val"):
            for idle in (0.0, 1.0):
                try:
                    f = F.V2Frames(d, split, root=root, options=LoadOptions(idle=idle))
                except Exception as e:
                    R[f"{d}/{split}/{idle}"] = type(e).__name__
                    continue
                s = F.V2Source(f, latents=object(), video="frames")
                k0 = f"{d}/{split}/{idle}/"
                R[k0 + "rows"], R[k0 + "texts"] = digest([len(s), s.rows if s.rows is not None else -1]), digest(f.shown_texts())
                for i in range(len(s)):
                    R[f"{k0}{i}/partner"] = s.partner(i)
                    for j, draw in enumerate([None, *(draws if f.human_pose else draws[:2])]):
                        if f.human_pose:
                            R[f"{k0}{i}/{j}/text"] = repr(f.human_text(s.row(i), draw))
                        R[f"{k0}{i}/{j}/outline"] = digest(s.outline(i, draw))
                        if j < 4:
                            R[f"{k0}{i}/{j}/sample"] = digest(s.get(i, draw))
                if split == "train" and not idle:
                    sets[d] = s
    # the shares of 26 December for both codes, so that the mixes compare the code and not the table
    w = dict(droid=0.1653, soar=0.0523, armnetbench=0.003, agibot=0.0442, yam_abc=0.1035, human1m_real=0.065, human1m_studio=0.035, egodex=0.02)
    w = {n: w[n] for n in sets}
    mix = F.V2Mix(sets, w)
    R["mix"] = json.dumps(mix.contents(), sort_keys=True)
    for n, i in enumerate(np.random.default_rng(3).integers(0, len(mix), 500).tolist()):
        R[f"mix/{n}"] = digest([mix.locate(i), mix.partner(i), mix.get(i, draws[n % 24] + n)])
    R["tables"] = [F.DEFAULT_MIX, F.COOLDOWN_MIX, F.MIX_GROUPS]
json.dump(R, open(out, "w"))
'''


NEW_STORES = {"galaxea": "Bimanual", "habit": "Bimanual", "raiden_teleop": "Bimanual", "raiden_paired": "Value pool"}


def without_new_stores() -> dict:
    """The mix without the four stores of 28 December: what a run gave that did not know them."""
    return {n: w for n, w in F.DEFAULT_MIX.items() if n not in NEW_STORES}


def tables_moved(old: dict, new: dict) -> None:
    """Takes the tables of shares out of two dumps and checks what 28 December changed in them, and nothing else: the four new stores came in, every
    other robot source has 0.95 of its share, in both phases, and human video has what it had."""
    (a, ac, ag), (b, bc, bg) = old.pop("tables"), new.pop("tables")
    assert set(b) - set(a) == set(bc) - set(ac) == set(NEW_STORES) and set(a) <= set(b) and set(ac) <= set(bc) and list(ag) == list(bg)
    keep = lambda n: 1.0 if n in ag["Human video"] else 0.95
    for was, now in ((a, b), (ac, bc)):
        assert all(abs(now[n] - keep(n) * x) < 1e-12 for n, x in was.items()) and abs(sum(now.values()) - 1) < 1e-9
        assert all(now[n] > 0 for n in NEW_STORES)
    assert all(set(bg[g]) - set(ag[g]) == {n for n, x in NEW_STORES.items() if x == g} and all(bg[g][n] == b[n] for n in bg[g]) for g in ag)


def test_unchanged():
    got = subprocess.run(["git", "-C", str(REPO), "archive", BEFORE, "stages"], capture_output=True)
    if got.returncode:
        print(f"  skipped: commit {BEFORE} is not in this checkout", flush=True)
        return
    tmp = Path(tempfile.mkdtemp(prefix="opi-steps-old-"))
    (tmp / "old").mkdir()
    subprocess.run(["tar", "-x", "-C", str(tmp / "old")], input=got.stdout, check=True)
    (tmp / "dump.py").write_text(DUMP)
    root, hands = tmp / "root", ("human1m_real", "human1m_studio", "egodex")
    for k, n in enumerate(hands):
        T.quiet(TM.store, root, n)
        # the last clip moves too: its steps name nothing of the task (Human-1M's leave, EgoDex's stay)
        with_steps(root, n, [[0, 4, 20], [0, 9], [3]], [TM.STEPS, ["open the box", "pack the box"], ["wipe the window"]])
        table(root, n, lambda t: t.set_column(t.column_names.index("split"), "split", __import__("pyarrow").array(["train", "train", "train" if k else "val"])))
    T.quiet(stats_v2.human_pose_stats, root)
    (robot() / "droid").rename(root / "droid")        # a robot with the columns and without the word
    y = make_store(tmp / "y", "yam_abc", [T.yam_episode(*T.walk(60, 3 + k), text=("Fold the towel.", TASK)[k % 2]) for k in range(3)])
    with_steps(y, "yam_abc", [[0, 20]] * 3, [["pick up the towel", "fold it"]] * 3)
    (y / "yam_abc").rename(root / "yam_abc")

    def run(code, name):
        p = subprocess.run([sys.executable, str(tmp / "dump.py"), str(code), str(root), str(tmp / name)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads((tmp / name).read_text())
    old, new = run(tmp / "old", "old.json"), run(REPO, "new.json")
    whole = dict(new)
    tables_moved(old, new)
    assert old.keys() == new.keys() and not [k for k in old if old[k] != new[k]], [k for k in old if old[k] != new.get(k)][:5]
    for n in hands:
        texts = [v for k, v in new.items() if k.startswith(n + "/train/0.0/") and k.endswith("/text")]
        assert sum("subtask_only" in v for v in texts) > 200 and sum(v.endswith("None)") for v in texts) > 200, (n, len(texts))
    # the word means nothing on a hands' store, and the comparison sees a robot that has it
    for n in hands:
        declare(root, n)
    assert run(REPO, "said.json") == whole
    declare(root, "droid")
    diff = {k.split("/")[0] for k, v in run(REPO, "on.json").items() if v != whole[k]}
    assert diff == {"droid", "mix"}, diff
    print(f"  {len(new):,} outputs identical to {BEFORE}'s", flush=True)


if __name__ == "__main__":
    T.main.__globals__.update({k: v for k, v in globals().items() if k.startswith("test_")})
    for k in [k for k in vars(T) if k.startswith("test_") and k not in globals()]:
        delattr(T, k)
    T.main()
