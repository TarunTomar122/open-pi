# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "av==19.1.0",
#   "scikit-learn==1.7.2",
# ]
# ///
"""Tests of TRI Raiden (raiden.py, raiden_modal.py, store_manifest.py), on made-up recordings; no downloads and no GPU.
`insulation` and `probe` need the language model's tokenizer.

  uv run stages/06-v2-data/test_raiden.py              # every test
  uv run stages/06-v2-data/test_raiden.py -k tail      # names holding "tail" (one name, no comma list)

  registry    two private stores, one robot tag, the rollouts scaled by the demonstrations' statistics; in the mix, one with a two-arm share, one in the value pool, and in the gates' list
  tail        frozen_tail; in the packed store no picture and no number of a rollout's tail, and every row of a demonstration, still end included
  numbers     joints in degrees and grippers 0 ... 100 from joint_state and joint_action; the 20 end-effector numbers are poison and never read
  wrists      a mark at the top left of each camera's picture is at the top left in the store
  pairs       raiden_pairs.csv: every AUROC near 0.5, even length bins, no start in both splits; the first list and a changed one are refused
  probe       shortcut_probe.py: nothing on an even store with its place and length columns; longer failures are flagged in a store matched by length, and
              only told in one that is not; a note where the validation pairs are too few
  uneven      a rollout lost to a filter list: an error when the mix, $OPI_V2_SOURCES or a view asks for the store, else a warning
  insulation  demonstrations give no value data, rollouts nothing else: no gradient outside the value expert
  manifest    written last; a store without it, or a copy that stopped partway, is refused, and left out with a warning when the mix does not name it
  unchanged   existing stores, mixes, hashes and draws are those of the commit before (BEFORE; skipped without git history), and Raiden stores beside
              them, whole or not, change no default mix
  losses      a damaged video: named, packed again, and no finish without it
  private     nothing personal in a store, a log or a sheet's text; another column is refused
  backup      hf_backup.py sync refuses both stores, in a public and in a private repository
  decoy       the packer in processes of its own with a decoy OPI_DATA: nothing in it is opened, listed or written
  outside     no store and no sheet inside a git repository or worktree
  pilot       two data files, a few episodes of each, no claim about lengths; filter_v2.py runs on it
  stale       a list of pairs that changed after the plan was made stops every step
  modal       raiden_modal.py with a stand-in for modal: no GPU, one downloader, at most two of it, the volume read anew by every function, the pilots end to end;
              and finish in a process that has nothing but the files the image ships
"""
from __future__ import annotations

import ast
import collections
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from contextlib import redirect_stdout
from dataclasses import replace
from functools import lru_cache, wraps
from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE.parent / "02-base-vla"), str(HERE)]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import convert as C  # noqa: E402
import raiden as R  # noqa: E402
import store_manifest as SM  # noqa: E402
import test_yam as T  # noqa: E402
from sources import MANIFEST_LAST, SOURCES, SPLIT_TAGS, TAGS, TWO_WRISTS  # noqa: E402
from test_galaxea import HOOK, stops, tree  # noqa: E402
from test_v2_fixes import clean_env, jpeg, make_store  # noqa: E402

TELEOP, PAIRED = R.TELEOP, R.PAIRED
BEFORE = "3eccd20"                                 # v2 just before this source
SECRET = "SECRET-7731"                             # in every field that must never leave the source
TASKS = ["Place the cup on the saucer.", "Pick up every utensil and sort them into the tray, whatever the kind"]


# ---------- made-up recordings ----------
def swing(n, tail=0, seed=0):
    """Joints and commands of n frames in the source's units, grippers a little past 0 ... 1, then a tail that repeats the last row exactly."""
    r = np.random.default_rng(seed)
    t = np.arange(n + 3)[:, None] / R.FPS
    Q = 0.5 * np.sin(2 * np.pi * t * r.uniform(0.1, 0.3, 14) + r.uniform(0, 6, 14)) + r.uniform(-0.4, 0.4, 14)
    Q[:, list(R.GRIPS)] = 0.5 + 0.53 * np.sin(2 * np.pi * t * r.uniform(0.2, 0.4, 2))
    keep = np.r_[np.arange(n), np.full(tail, n - 1)]
    return Q[:n][keep], Q[3:][keep]


def film(path: Path, eps):
    """eps: [(frames, tail)]. Frame k shows 30 + 50 for each camera before this one + k // 6, 50 more in the top left quarter; a tail is white."""
    import av
    cam = [R.TOP, R.LEFT, R.RIGHT].index(path.parts[-3])
    path.parent.mkdir(parents=True, exist_ok=True)
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=R.FPS)
    s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = 96, 96, "yuv420p"
    s.codec_context.options = {"crf": "6"}
    for n, tail in eps:
        for k in range(n + tail):
            im = np.full((96, 96, 3), 30 + 50 * cam + k // 6, np.uint8)
            im[:48, :48] += 50
            if k >= n:
                im[:] = 255
            c.mux(s.encode(av.VideoFrame.from_ndarray(im, format="rgb24")))
    c.mux(s.encode())
    c.close()


# (frames, tail, task, data file). Of the demonstrations number 2 ends with three equal rows, as a few do in the source.
DEMOS = [(150 + 12 * (k % 4), 0, k % 2, k // 5) for k in range(10)]
# rollouts 2k and 2k + 1 are of one start, a win and a failure of the same length by one policy; 8 and 9 are in no pair
ROLLOUTS = [(156 + 18 * (k // 2 % 3), 30 + 5 * k, k // 2 % 2, k // 4 % 2) for k in range(10)]
POLICIES = ("pi05", "flexpi")


def pair_rows() -> list[dict]:
    out = []
    for k in range(4):
        n, w, t, _ = ROLLOUTS[2 * k]
        out.append(dict(split="val" if k == 3 else "train", start=k, task=R.text(TASKS[t]), win=2 * k, failure=2 * k + 1, win_policy=POLICIES[k % 2],
                        failure_policy=POLICIES[k % 2], win_frames=n, failure_frames=n, win_tail=w, failure_tail=ROLLOUTS[2 * k + 1][1], win_bin=0, failure_bin=0))
    return out


def write_pairs(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


@lru_cache(maxsize=1)
def raw() -> Path:
    """Both sources in the Hub's layout under one folder each, and pairs.csv. The end-effector columns hold NaN and 1e30, and every field about people,
    machines and runs holds SECRET."""
    top = Path(tempfile.mkdtemp(prefix="opi-raiden-raw-"))
    for name, eps in ((TELEOP, DEMOS), (PAIRED, ROLLOUTS)):
        base, meta, at = top / name, collections.defaultdict(list), collections.Counter()
        for f in (0, 1):
            cols = collections.defaultdict(list)
            for e, (n, tail, task, file) in enumerate(eps):
                if file != f:
                    continue
                S, A = swing(n, tail, 100 * (name == PAIRED) + e)
                if (name, e) == (TELEOP, 2):
                    S[-3:], A[-3:] = S[-3], A[-3]
                m = n + tail
                cols["episode_index"] += [e] * m
                cols["frame_index"] += range(m)
                cols["joint_state"] += S.tolist()
                cols["joint_action"] += A.tolist()
                cols["observation.state"] += np.full((m, 20), np.nan).tolist()
                cols["action"] += np.full((m, 20), 1e30).tolist()
                cols["operator"] += [SECRET] * m
                row = {"episode_index": e, "tasks": [TASKS[task]], "length": m, "data/chunk_index": 0, "data/file_index": f, "station": SECRET}
                for c in (R.TOP, R.LEFT, R.RIGHT):
                    row |= {f"videos/{c}/chunk_index": 0, f"videos/{c}/file_index": f, f"videos/{c}/from_timestamp": at[f] / R.FPS}
                if name == PAIRED:
                    ok = e % 2 == 0
                    row |= {"eval/success": ok, "eval/progress": 1.0 if ok else 0.4, "eval/policy_family": POLICIES[e // 2 % 2], "eval/ic_distribution": "a",
                            "eval/ic_id": e // 2} | {f"eval/{c}": SECRET for c in ("checkpoint_path", "note", "run_id", "station", "formal_id")}
                for k, v in row.items():
                    meta[k].append(v)
                at[f] += m
            (base / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(dict(cols)), base / "data" / "chunk-000" / f"file-{f:03d}.parquet")
            for c in (R.TOP, R.LEFT, R.RIGHT):
                film(base / "videos" / c / "chunk-000" / f"file-{f:03d}.mp4", [(n, tail) for n, tail, _, file in eps if file == f])
        (base / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
        pq.write_table(pa.table(dict(meta)), base / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    write_pairs(top / "pairs.csv", pair_rows())
    return top


def run(job, source, root, *more, env=None, cwd=None):
    return subprocess.run([sys.executable, str(HERE / "raiden.py"), job, "--source", source, "--raw", str(raw() / source), "--root", str(root),
                           "--pairs", str(raw() / "pairs.csv"), "--part", *more], env=env, cwd=cwd, capture_output=True, text=True)


@lru_cache(maxsize=1)
def packed():
    """(store root, what the packer printed, the decoy's story): `raiden.py all` for both sources in processes of their own, workers included."""
    tmp = Path(tempfile.mkdtemp(prefix="opi-raiden-"))
    decoy, log, site, root = tmp / "decoy", tmp / "log.txt", tmp / "site", tmp / "root"
    for s in (TELEOP, PAIRED):                       # looks like a real data root: a plan, a finished store and a filter list to pick up
        for f in (f"datasets/v2/{s}/meta/plan.json", f"datasets/v2/{s}/meta/info.json", f"datasets/v2/{s}/{SM.NAME}", f"derived/v2-quality/filter/{s}.csv"):
            (decoy / f).parent.mkdir(parents=True, exist_ok=True)
            (decoy / f).write_text("{}")
    site.mkdir()
    (site / "sitecustomize.py").write_text(HOOK)
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPI_")}
    env.update(OPI_DATA=str(decoy), DECOY=str(decoy.resolve()), DECOY_LOG=str(log), PYTHONPATH=str(site))
    before = tree(decoy)
    (tmp / "probe.py").write_text("import os, multiprocessing as m\nif __name__ == '__main__':\n p = os.environ['DECOY'] + '/datasets/v2/raiden_teleop/meta/plan.json'\n"
                                  " open(p).close()\n m.get_context('spawn').Process(target=open, args=(p,)).start()\n")
    subprocess.run([sys.executable, str(tmp / "probe.py")], env=env, check=True)
    assert len({x.split()[0] for x in log.read_text().splitlines()}) == 2, "the hook does not see what it must see"
    log.unlink()
    said = ""
    for s in (TELEOP, PAIRED):
        p = run("all", s, root, "--workers", "2", env=env, cwd=tmp)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        said += p.stdout + p.stderr
    return root, said, (log.read_text() if log.exists() else "", before, tree(decoy))


def made_up_pairs(f):
    """The test with the made-up list of pairs as the list, as the packer had it."""
    @wraps(f)
    def g():
        with mock.patch.object(R, "PAIRS", raw() / "pairs.csv"):
            f()
    return g


def fresh() -> Path:
    """A copy of the packed stores to damage."""
    root = Path(tempfile.mkdtemp(prefix="opi-raiden-copy-"))
    for s in (TELEOP, PAIRED):
        shutil.copytree(packed()[0] / s, root / s)
    return root


def rows_of(source):
    """[(episode row, state, action)] of a packed store."""
    d = packed()[0] / source
    t = pa.concat_tables([pq.read_table(f) for f in sorted((d / "data").glob("*.parquet"))])
    ep, S, A = t["episode"].to_numpy(), np.array(t["state"].to_pylist()), np.array(t["action"].to_pylist())
    return [(e, S[ep == e["episode"]], A[ep == e["episode"]]) for e in pq.read_table(d / "meta" / "episodes.parquet").to_pylist()]


def pictures(source):
    """[(episode row, view 0 ... 2, [n, 256, 256] of its rows)]"""
    import galaxea as G
    import wrist_pair as WP
    d, out = packed()[0] / source, []
    es = {e["episode"]: e for e in pq.read_table(d / "meta" / "episodes.parquet").to_pylist()}
    for f in sorted((d / "data").glob("*.parquet")):
        k, t = int(f.stem[-4:]), pq.read_table(f)
        views = [(d / "frames" / f"shard-{k:04d}.tar", t["jpeg_offset"], t["jpeg_size"])]
        views += [(tar, *(pq.read_table(table)[c] for c in ("wrist_offset", "wrist_size"))) for tar, table in (WP.paths(d, s, k) for s in WP.SIDES)]
        for j, (tar, off, size) in enumerate(views):
            ims = np.stack([np.asarray(im.convert("L"), float) for im in G._pictures(tar, off.to_pylist(), size.to_pylist())])
            out += [(es[e], j, ims[t["episode"].to_numpy() == e]) for e in np.unique(t["episode"]).tolist()]
    return out


# ---------- the tests ----------
def test_registry():
    import v2 as W
    from v2_frames import BY_HAND_SOURCES, COOLDOWN_MIX, DEFAULT_MIX, MIX_GROUPS, REASON_MIX
    a, b = SOURCES[TELEOP], SOURCES[PAIRED]
    for s in (a, b):
        assert not s.redistribute and s.licence == "CC BY-NC 4.0" and "Non-commercial" in s.attribution and s.embodiment == "yam_bimanual" and s.step == 6
        assert s.camera == R.TOP and TAGS[s.name] == "yam" and SPLIT_TAGS[s.name] == "yam_raiden" and s.name in TWO_WRISTS and s.name in MANIFEST_LAST
        assert s.name not in REASON_MIX
    assert a.role == "bc" and a.domain == "real" and not a.stats_from
    assert (b.kind, b.role, b.domain, b.stats_from) == ("paired", "value", "raiden_paired", TELEOP) and b.domain in W.PAIRED_DOMAINS
    assert TELEOP in BY_HAND_SOURCES and PAIRED not in BY_HAND_SOURCES
    assert MIX_GROUPS["Bimanual"][TELEOP] == DEFAULT_MIX[TELEOP] == 0.0085 < COOLDOWN_MIX[TELEOP]              # a demonstration
    assert MIX_GROUPS["Value pool"][PAIRED] == DEFAULT_MIX[PAIRED] == 0.005 > COOLDOWN_MIX[PAIRED] > 0         # and a value-only source
    listed = (HERE.parent / "02-base-vla" / "modal" / "v2_gates.py").read_text().split("IN_VOLUME = {")[1].split("}")[0]
    assert all(f'"{n}": "derived/raiden/full/stage/datasets/v2/{n}"' in listed for n in (TELEOP, PAIRED))


def test_tail():
    S, A = swing(40)
    assert R.frozen_tail(S, A) == 0
    for k in (1, 30):
        s, a = swing(40, k)
        assert R.frozen_tail(s, a) == k and np.array_equal(s[:-k], S)
        a[-1, 3] += 1e-9                               # the commands move although the joints do not
        assert R.frozen_tail(s, a) == 0
        a[-1, 3] -= 1e-9
        s[10:15] = s[10]                               # a pause in the middle is no tail
        assert R.frozen_tail(s, a) == k
    assert R.frozen_tail(np.zeros((5, 14)), np.zeros((5, 14))) == 4
    # packed: a rollout ends where it froze, and its tail's pictures, which are white, are gone
    for e, s, _ in rows_of(PAIRED):
        n, tail = ROLLOUTS[e["src_episode"]][:2]
        assert (e["length"], e["tail_cut"], len(s)) == (n, tail, len(C.grid(n, 6))), e
    assert all(im.max() < 235 for _, _, im in pictures(PAIRED))
    # demonstrations keep every row, the one that ends with equal rows too
    for e, s, _ in rows_of(TELEOP):
        n = DEMOS[e["src_episode"]][0]
        assert e["length"] == n and len(s) == len(C.grid(n, 6)) and "tail_cut" not in e
    assert R.frozen_tail(*R.joints(raw() / TELEOP / "data/chunk-000/file-000.parquet", 2)) == 2
    # a table that says another tail is refused
    rows, table = R.read_episodes((raw() / PAIRED / "meta").rglob("*.parquet"), PAIRED), pair_rows()
    tails = {e: ROLLOUTS[e][1] for e in range(8)}
    assert R.make_plan(PAIRED, rows, tails, table, whole=False)["report"]["tail_frames"] == [30, 65]
    assert "not what raiden_pairs.csv says" in stops(R.make_plan, PAIRED, rows, {**tails, 3: 44}, table, whole=False)
    odd = [dict(r, win_tail=110, win_frames=r["win_frames"] + r["win_tail"] - 110) if r["win"] == 0 else r for r in table]
    assert "not what raiden_pairs.csv says" in stops(R.make_plan, PAIRED, rows, {**tails, 0: 110}, odd, whole=False), "a tail of no usual length"


def test_numbers():
    for source, offset in ((TELEOP, 0), (PAIRED, 100)):
        eps = DEMOS if source == TELEOP else ROLLOUTS
        for e, s, a in rows_of(source):
            k = e["src_episode"]
            S, A = swing(*eps[k][:2], offset + k)
            if (source, k) == (TELEOP, 2):
                S[-3:], A[-3:] = S[-3], A[-3]
            for x in (S, A):
                x[:, list(R.GRIPS)] = np.clip(x[:, list(R.GRIPS)], 0, 1)
            n = eps[k][0]
            want = C.yam(S[:n], A[:n], 6)
            assert np.isfinite(s).all() and np.isfinite(a).all() and np.allclose(s, want[0], atol=1e-3) and np.allclose(a, want[1], atol=1e-3), (source, k)
            assert 0 <= s[:, list(R.GRIPS)].min() and 90 < s[:, list(R.GRIPS)].max() <= 100
    # what is read: only the named columns, of every table
    asked, read, f = [], pq.read_table, raw() / PAIRED / "data/chunk-000/file-000.parquet"
    poison = pq.read_table(f, columns=["observation.state", "action"])
    assert np.isnan(poison["observation.state"][0].as_py()).all() and max(poison["action"][0].as_py()) > 1e29
    R._table.cache_clear()
    with mock.patch.object(pq, "read_table", lambda *a, columns=None, **kw: asked.append(columns) or read(*a, columns=columns, **kw)):
        R.joints(f, 0)
        R.read_episodes((raw() / PAIRED / "meta").rglob("*.parquet"), PAIRED)
        R.read_episodes((raw() / TELEOP / "meta").rglob("*.parquet"), TELEOP)
    assert asked == [R.JOINT_COLUMNS, R.EPISODE_COLUMNS + R.ROLLOUT_COLUMNS, R.EPISODE_COLUMNS], asked
    assert not {"observation.state", "action"} & {c for x in asked for c in x}
    # numbers that are not finite, or not 14, stop the episode
    tmp = Path(tempfile.mkdtemp(prefix="opi-raiden-bad-"))
    t = read(f)
    for name, bad in (("nan", [[float("nan")] * 14] * len(t)), ("eef", [[0.0] * 20] * len(t))):
        pq.write_table(t.set_column(t.column_names.index("joint_state"), "joint_state", pa.array(bad)), tmp / f"{name}.parquet")
        try:
            R.joints(tmp / f"{name}.parquet", 0)
        except ValueError as e:
            assert "joints of shape" in str(e)
        else:
            raise AssertionError(name)


def test_wrists():
    seen = collections.Counter()
    for source in (TELEOP, PAIRED):
        for e, j, ims in pictures(source):
            a, h = np.arange(len(ims)), ims.shape[1] // 2
            in_ = lambda y, x: ims[:, y * h + 20: (y + 1) * h - 20, x * h + 20: (x + 1) * h - 20].mean((1, 2))
            want = 30 + 50 * j + a
            assert np.abs(in_(0, 0) - want - 50).max() < 4, (source, e["src_episode"], j, "the mark is not at the top left: the picture is turned")
            assert all(np.abs(in_(y, x) - want).max() < 4 for y, x in ((0, 1), (1, 0), (1, 1))), (source, e["src_episode"], j)
            seen[source, j] += 1
    assert set(seen) == {(s, j) for s in (TELEOP, PAIRED) for j in range(3)} and seen[TELEOP, 2] == 10 and seen[PAIRED, 2] == 8, seen


def test_pairs():
    rows = R.pairs()
    eps = R.sides(rows)
    got = R.check_shortcuts(eps)
    assert len(rows) == 135 and len({e["episode"] for e in eps}) == 270 and [sum(r["split"] == s for r in rows) for s in ("train", "val")] == [121, 14]
    assert len({r["start"] for r in rows}) == 128 and all(len({r["split"] for r in rows if r["start"] == k}) == 1 for k in {r["start"] for r in rows})
    for s in ("all", "train"):
        assert all(abs(got[s][f"{k}, episodes"] - 0.5) < 1e-9 for k in ("policy", "task", "start", "policy and task")), got[s]
        assert all(0.45 < v < 0.55 for v in got[s].values()) and abs(got[s]["length, episodes"] - 0.5) < 0.01, got[s]
    assert all(R.TAIL_FRAMES[0] <= e["tail"] <= R.TAIL_FRAMES[1] for e in eps) and {e["policy"] for e in eps} == {"pi05", "vla_foundry", "flexpi", "cosmos3"}
    assert set(rows[0]) == {"split", "start", "task", *(f"{s}_{k}" for s in ("win", "failure") for k in ("policy", "frames", "tail", "bin")), "win", "failure"}
    # the check does see: failures that run longer, a policy that wins more, a pair that is gone, a start that tells
    long = [dict(e, length=e["length"] if e["success"] else int(1.5 * e["length"])) for e in eps]
    assert "length, episodes" in stops(R.check_shortcuts, long)
    better = [dict(e, policy="pi05" if e["success"] and i % 4 == 0 else e["policy"]) for i, e in enumerate(eps)]
    assert "all: policy, episodes" in stops(R.check_shortcuts, better)
    k = next(i for i, r in enumerate(rows) if r["win_bin"] != r["failure_bin"])
    said = stops(R.check_shortcuts, R.sides(rows[:k] + rows[k + 1:]))
    assert "length bin" in said and ("1 more win" in said or "1 more failure" in said), said
    p = subprocess.run([sys.executable, str(HERE / "raiden.py"), "pairs"], capture_output=True, text=True)
    assert p.returncode == 0 and json.loads(p.stdout) == got, p.stderr
    # AUROCs on rows where the answer is known
    assert R.auroc([1, 1, 0, 0], [3, 4, 1, 2]) == 1 and R.auroc([1, 0], [2, 2]) == 0.5 and R.auroc([1, 0, 0], [1, 0, 2]) == 0.5
    # one start with two outcomes only: another start, a half success as a win, a rollout twice
    meta, table = R.read_episodes((raw() / PAIRED / "meta").rglob("*.parquet"), PAIRED), pair_rows()
    tails = {e: ROLLOUTS[e][1] for e in range(10)}
    plan = lambda m, t: R.make_plan(PAIRED, m, tails, t, whole=False)
    assert plan(meta, table)["episodes"] == 8
    assert "not from one start" in stops(plan, [dict(r, **{"eval/ic_id": 9}) if r["episode_index"] == 1 else r for r in meta], table)
    assert "not a full win" in stops(plan, [dict(r, **{"eval/progress": 0.9}) if r["episode_index"] == 0 else r for r in meta], table)
    assert "in two pairs" in stops(plan, meta, [*table, table[0]])


def paired_store(root: Path, longer: float = 1.0, bins: bool | None = True, tasks=9, pairs=(16, 6), least=24) -> Path:
    """raiden_teleop and raiden_paired under root, made up. In a task and split the failures have the wins' lengths, dealt anew, times `longer`.
    least: rows of the shortest win (at 24, twice the length also shows in how many past frames a draw has: a leak of the prefix, flagged as such).
    bins: length bins; False: none, a store that is not matched; None: all in one bin."""
    import stats_v2
    pic, g = [jpeg(100, 20, 1, size=8)], np.random.default_rng(5)
    one = lambda n, k, **kw: T.yam_episode(*T.walk(n, k), frames=pic * n, fps=30.0, step=6, robot="yam_bimanual", **kw)
    make_store(root, TELEOP, [one(60, k, text=f"Task number {k % tasks}.", split="train" if k % 6 else "val") for k in range(18)])
    eps, more = [], collections.defaultdict(list)
    for t in range(tasks):
        for split, m in zip(("train", "val"), pairs):
            long = g.integers(least, least + 36, m)
            for i in range(m):
                p = len(eps) // 2
                for ok, n in ((True, int(long[i])), (False, int(round(longer * long[i - 1])))):
                    eps.append(one(n, len(eps), text=f"Task number {t}.", split=split, success=ok))
                    b = int(np.searchsorted([least + 9, least + 18, least + 27], n))
                    for k, v in dict(match_group=f"{PAIRED}/{p}", pair=p, pair_by="start", policy=POLICIES[0], length_bin=0 if bins is None else b).items():
                        more[k].append(v)
    make_store(root, PAIRED, eps, stats=False)
    d = root / PAIRED
    t = pq.read_table(d / "meta" / "episodes.parquet")
    for k, v in more.items():
        if k != "length_bin" or bins is not False:
            t = t.append_column(k, pa.array(v))
    pq.write_table(t, d / "meta" / "episodes.parquet")
    info = json.loads((d / "meta" / "info.json").read_text())
    (d / "meta" / "info.json").write_text(json.dumps(dict(info, value_only=True, domain=PAIRED)))
    (d / "meta" / "stats.json").write_text(json.dumps(stats_v2.borrowed(d, root)))
    t = pq.read_table(root / TELEOP / "meta" / "episodes.parquet")
    pq.write_table(t.append_column("policy_type", pa.array(["teleoperated"] * len(t))), root / TELEOP / "meta" / "episodes.parquet")
    for s in (TELEOP, PAIRED):
        SM.write(root / s)
    return root


def build(root, split="train", weights=None, args=None):
    import v2_frames as F
    out = io.StringIO()
    with clean_env(), redirect_stdout(out):
        mix = F.build_mix(split, args or types.SimpleNamespace(data_root=None, wrist=0), root=root, bridge=False, weights=weights or {TELEOP: 0.5, PAIRED: 0.5})
    return mix, out.getvalue()


def test_probe():
    """main() on four stores, with its exit code: even; failures twice as long in a store that does not say it is matched by length, as ArmnetBench's are;
    longer failures in one that says so with bins too coarse to see it; and an even one with few validation pairs."""
    import shortcut_probe as P
    import v2_frames as F
    args, said = types.SimpleNamespace(data_root=None, wrist=1), {}
    kept = F.ShardStore.image, SM.TARS, F.WP.ready, F.WP.split_stitched
    lengths = {"episode length", "task + length", "task + both"}
    try:
        P.no_pictures()
        for name, code, kw in (("even", 0, {}), ("natural", 0, dict(longer=2.0, bins=False, least=110)), ("coarse bins", 1, dict(longer=1.5, bins=None, least=110)), ("few", 0, dict(pairs=(16, 1)))):
            root = T.quiet(paired_store, Path(tempfile.mkdtemp(prefix="opi-raiden-probe-")), **kw)
            mixes = {split: build(root, split, args=args)[0] for split in ("train", "val")}
            assert P.matched(mixes["train"]) == P.matched(mixes["train"], "length") == (set() if name == "natural" else {PAIRED}) and not P.matched(mixes["train"], "place")
            rows, probe = [], P.probe
            with (mock.patch.object(F, "build_mix", lambda split, *a, **k: mixes[split]), redirect_stdout(io.StringIO()),
                  mock.patch.object(P, "probe", lambda *a, **k: rows.extend(probe(*a, **k)) or rows),
                  mock.patch.object(sys, "argv", ["shortcut_probe.py", "--draws", "4000", "--out", str(root / "probe.md"), "--", "--lm", "qwen3"])):
                try:
                    P.main()
                except SystemExit as e:
                    got = e.code
            text, won = (root / "probe.md").read_text(), [r for r in rows if r["question"].startswith("win")]
            assert got == code and [r["where"] for r in won] == [PAIRED] and set(P.POSITIONS) <= set(won[0]["auroc"]), (name, got, text)
            said[name] = {k: round(float(v), 3) for k, v in won[0]["auroc"].items()}
            bad = {x.split(": ")[1].rsplit(" ", 1)[0] for x in P.flagged(rows)}
            assert ("0 flagged" in text) == (code == 0), text
            assert ("not judged" in text) == (name == "natural") and (text.count(" ~ |") == 3) == (name == "natural"), text
            if name == "natural":                      # said, and no alarm
                assert not bad and said[name]["episode length"] > 0.8 and said[name]["task + length"] > 0.2 and f"{said[name]['episode length']:.3f} ~" in text, (said, text)
            elif name == "coarse bins":
                assert {"episode length", "task + length"} <= bad <= {*lengths, "past frames", "vlen", "valid steps"}, (bad, said)
            else:
                assert not bad and won[0]["auroc"]["episode length"] < 0.55 and won[0]["auroc"]["position"] < 0.55, (bad, said)
            if name == "few":
                assert "TOO FEW" in text and "scored on 9 validation pairs" in text and "No flag there is no proof" in text and " for task + length" in text, text
            if name == "natural":                      # nothing about columns that are not judged
                assert " for task + length" not in text and " for task + both" not in text, text
    finally:
        F.ShardStore.image, SM.TARS, F.WP.ready, F.WP.split_stitched = kept
    print("  " + json.dumps(said), flush=True)


def test_uneven():
    """One rollout that a filter list takes away: a run that asks for the store stops, any other goes on without it."""
    import v2_frames as F
    root = Path(tempfile.mkdtemp(prefix="opi-raiden-uneven-"))
    T.quiet(paired_store, root / "v2", tasks=2, pairs=(6, 2))
    p = subprocess.run([sys.executable, str(HERE / "filter_v2.py"), "--data", str(root / "v2"), "--out", str(root / "lists"), "--sources", f"{TELEOP},{PAIRED}"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    # the lists are filter_v2.py's; only `keep` is written by hand: everything stays but one training win of the pairs
    for s in (TELEOP, PAIRED):
        with open(root / "lists" / f"{s}.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            gone = s == PAIRED and r["episode"] == "0"
            r.update(keep="no" if gone else "yes", reasons="frozen_video" if gone else "")
        write_pairs(root / "lists" / f"{s}.csv", rows)

    def mix(split="train", weights=None, bridge=False, **env):
        out = io.StringIO()
        with clean_env(OPI_V2_FILTER=str(root / "lists"), OPI_V2_TRIM="off", **env), redirect_stdout(out):
            return F.build_mix(split, types.SimpleNamespace(data_root=None, wrist=0), root=root / "v2", bridge=bridge, weights=weights), out.getvalue()
    for kw in (dict(OPI_V2_MIX=f"{TELEOP}=1"), dict(weights={TELEOP: 1.0}), dict(weights={TELEOP: 1.0, PAIRED: 0.0}), dict(OPI_V2_SOURCES=TELEOP, weights={TELEOP: 1.0})):
        got, said = mix(**kw)
        assert got.names == [TELEOP] and len(got), (kw, said)
        assert (f"WARNING {PAIRED}, which this mix does not name, is left out" in said and "matched one for one" in said) == ("OPI_V2_SOURCES" not in kw), (kw, said)
    both = {TELEOP: 0.5, PAIRED: 0.5}
    for kw in (dict(OPI_V2_MIX=f"{TELEOP}=0.5,{PAIRED}=0.5"), dict(weights=both), dict(OPI_V2_SOURCES=f"{TELEOP},{PAIRED}", weights=both),
               dict(OPI_V2_SOURCES=f"{TELEOP},{PAIRED}", weights={TELEOP: 1.0})):
        try:
            mix(**kw)
        except F.UnevenMatch as e:
            assert isinstance(e, RuntimeError) and f"{PAIRED} (train)" in str(e) and "1 of" in str(e) and "length bin" in str(e), e
        else:
            raise AssertionError((kw, "an uneven store was drawn from"))
    # a view that reads the store asks for it too
    view = replace(SOURCES["yam_abc_mistake"], name="raiden_view", view_of=PAIRED)
    with mock.patch.dict(F.SOURCES, raiden_view=view):
        for kw in (dict(weights={TELEOP: 0.5, "raiden_view": 0.5}), dict(weights={TELEOP: 1.0}, OPI_V2_SOURCES=f"{TELEOP},raiden_view")):
            try:
                mix(**kw)
            except F.UnevenMatch:
                continue
            raise AssertionError((kw, "a view was made of an uneven store"))
    assert mix("val", weights=both)[0].names == [TELEOP, PAIRED], "the validation split lost nothing"
    # failures that run longer in a store that says it is matched
    root = T.quiet(paired_store, Path(tempfile.mkdtemp(prefix="opi-raiden-uneven-")), longer=1.5, tasks=2, pairs=(6, 2))
    for split in ("train", "val"):
        refused(build, "matched one for one", "length bin", root=root, split=split)


def test_insulation():
    import torch
    import train as TR
    import v2 as W
    import vla as V
    from batches import make_prompter
    mix, _ = build(packed()[0], args=types.SimpleNamespace(data_root=None, wrist=1))
    demo, roll, p = mix.sources[TELEOP], mix.sources[PAIRED], make_prompter("qwen3")
    assert all(demo.outline(i)["value"] is None and demo.get(i)["value"] is None for i in range(0, len(demo), 5)) and demo.f.unrated == set(demo.f.success)
    assert not demo.f.value_only and roll.f.value_only and not roll.f.unrated and roll.f.domain == PAIRED
    full = TR.v2_settings(TR.parse_args(["--stage", "2b", "--recipe", "v2", "--wrist", "1"]))
    won = {ok: next(i for i in range(len(roll)) if roll.partner(i) >= 0 and roll.f.success[int(roll.f.ep[roll.row(i)])] == ok) for ok in (True, False)}
    coded = lambda s, i: dict(s.get(i), codes=np.arange(9), reason=None)
    for mode in ("bc", "none", "low_q"):               # whatever happens to other failures
        for ok, i in won.items():
            r = coded(roll, i)
            assert r["value"]["value_only"] and not r["value"]["bc"] and W.policy_role(r["value"], dict(full, fail_policy=mode)) == (False, False)
            ex = W.v2_example(p, r, dict(full, fail_policy=mode), None)
            assert ex["v_has"] and ex["v_success"] == ok and ex["v_domain"] == PAIRED and not np.asarray(ex["action_mask"]).any() and ex["n_codes"] <= 0
        ex = W.v2_example(p, coded(demo, 0), dict(full, fail_policy=mode), None)
        assert not ex["v_has"] and np.asarray(ex["action_mask"]).any() and ex["n_codes"] > 0
    # the two are scaled by the same numbers, so the scale does not tell the outcome
    a, b = (json.loads((packed()[0] / s / "meta" / "stats.json").read_text()) for s in (TELEOP, PAIRED))
    assert b["stats_from"] == TELEOP and b["keys"][PAIRED] == a["keys"][TELEOP] and b["relative"]["keys"][PAIRED] == a["relative"]["keys"][TELEOP]
    # the gradients of a batch of each
    st = W.settings_from_args(dict(history=5, value=True, quality=True, act_dim=32, **W.STAGE5_V2))
    torch.manual_seed(0)
    m = V.build("qwen3", "2b", weights="random", tiny=True, seed=0, v2=st).eval()
    with torch.no_grad():                              # the zero-initialised heads, awake
        for h in (m.v2.value.v_head, m.v2.value.q_head):
            h.weight.normal_(0, 0.5, generator=torch.Generator().manual_seed(1))

    def moved(s, at):
        m.zero_grad(set_to_none=True)
        o = W.Trainer(m, st, quality_start=0).robot_loss(W.collate([W.v2_example(p, coded(s, i), st, None) for i in at]), torch.Generator().manual_seed(1), step=5)
        sum(o[k] for k in ("value_sum", "fast_sum", "flow_sum", "vit_sum", "reason_sum")).backward()
        return o, {n for n, x in m.named_parameters() if x.grad is not None and float(x.grad.abs().max()) > 0}
    o, names = moved(roll, [i for j in won.values() for i in (j, roll.partner(j))])
    assert o["value_n"] == 4 and o["fast_n"] == o["flow_n"] == o["reason_n"] == 0 and names and all(n.startswith("v2.value") for n in names), (o, sorted(names)[:5])
    o, names = moved(demo, [0, demo.partner(0)])
    assert o["value_n"] == 0 and o["fast_n"] > 0 and o["flow_n"] > 0 and names and not any(n.startswith("v2.value") for n in names), sorted(names)[:5]


def refused(f, *words, **kw):
    try:
        T.quiet(f, **kw)
    except RuntimeError as e:
        assert all(w in str(e) for w in words), e
        return
    raise AssertionError(f"not refused: {words}")


@made_up_pairs
def test_manifest():
    import pack_v2
    import stats_v2
    root = packed()[0]
    for s in (TELEOP, PAIRED):
        m = json.loads((root / s / SM.NAME).read_text())
        files = {f.relative_to(root / s).as_posix(): f.stat().st_size for f in (root / s).rglob("*") if f.is_file()}
        files.pop(SM.NAME)
        assert m["files"] == files and m["source"] == s and "Non-commercial" in m["private"] and len(files) > 10
        assert (root / s / SM.NAME).stat().st_mtime_ns >= max((root / s / f).stat().st_mtime_ns for f in files), "something was written after it"
    # copies that stopped partway, or mixed two versions
    for source in (TELEOP, PAIRED):
        for gone in (SM.NAME, "meta/info.json", "meta/stats.json", "frames/shard-0000.tar", "wrist_right/shard-0000.parquet"):
            copy_ = fresh()
            (copy_ / source / gone).unlink()
            refused(build, source, "opy it again", root=copy_)
            mix, said = build(copy_, weights={TELEOP if source == PAIRED else PAIRED: 1.0})          # not asked for: the run goes on without it
            assert mix.names == [TELEOP if source == PAIRED else PAIRED] and f"WARNING {source}" in said and "left out" in said, said
    copy_ = fresh()
    with open(copy_ / TELEOP / "frames" / "shard-0000.tar", "r+b") as f:
        f.truncate(4096)
    refused(build, "frames/shard-0000.tar", root=copy_)
    refused(R.finish, "frames/shard-0000.tar", store=copy_ / PAIRED)                                # nor are its statistics borrowed
    # finish: the manifest is the last file, on the first run and over a finished store, and a failure on the way leaves none
    copy_ = fresh()
    order, replace = [], os.replace
    with mock.patch.object(os, "replace", lambda a, b: (order.append(Path(b).name), replace(a, b))[1]):
        for s in (TELEOP, PAIRED):
            order.clear()
            T.quiet(R.finish, copy_ / s)
            assert order[-1] == "manifest.json" and order.count("manifest.json") == 1 and "stats.json" in order and "info.json" in order, order
    for where, what in ((pack_v2, "finalize"), (stats_v2, "build"), (SM, "write")):
        with mock.patch.object(where, what, side_effect=RuntimeError("no power")):
            refused(R.finish, "no power", store=copy_ / TELEOP)
        assert not (copy_ / TELEOP / SM.NAME).exists(), what
        refused(build, SM.NAME, root=copy_)
    T.quiet(R.finish, copy_ / TELEOP)
    # packing a shard again takes the manifest away first
    (copy_ / TELEOP / "reports" / "shard-0000.json").unlink()
    with mock.patch.object(pack_v2, "pack_shard", side_effect=RuntimeError("stopped")):
        refused(R.pack, "stopped", store=copy_ / TELEOP, raw=raw() / TELEOP, k=0, workers=1)
    assert not (copy_ / TELEOP / SM.NAME).exists()


def test_unchanged():
    import test_step_texts as TS
    import v2_frames as F
    from test_v2_fixes import episode, eef_episode
    tmp = Path(tempfile.mkdtemp(prefix="opi-raiden-old-"))
    root = tmp / "root"
    root.mkdir()
    pairs = lambda n, eps: T.quiet(make_store, root, n, eps)
    pairs("yam_abc", [T.yam_episode(*T.walk(60, 3 + k), text=("Fold the towel.", TS.TASK)[k % 2]) for k in range(3)])
    pairs("droid", [eef_episode(40, text=f"Task {k % 2}.") for k in range(3)])
    pairs("soar", [eef_episode(30, robot="widowx", fps=5.0, step=1, success=k % 2 == 0) for k in range(6)])
    pairs("armnetbench", [episode(40, robot="so101", fps=20.0, step=4) for _ in range(4)])
    d = root / "armnetbench" / "meta" / "episodes.parquet"
    pq.write_table(pq.read_table(d).append_column("policy_type", pa.array(["teleoperated", "act", "act", "act"])), d)
    names = {"yam_abc", "droid", "soar", "armnetbench"}

    def mix(w=None):
        out = io.StringIO()
        with clean_env(), redirect_stdout(out):
            return F.build_mix("train", types.SimpleNamespace(data_root=None), root=root, bridge=False, weights=w), out.getvalue()
    alone, _ = mix(TS.without_new_stores())                      # a mix that does not name the two stores
    default, _ = mix()
    for state in ("whole", "not whole"):
        for s in (TELEOP, PAIRED):
            shutil.copytree(packed()[0] / s, root / s, dirs_exist_ok=True)
            if state == "not whole":
                (root / s / SM.NAME).unlink()
        if state == "whole":                                     # the default mix names both: they draw, each in its own group
            joined, _ = mix()
            assert set(joined.names) == {*names, TELEOP, PAIRED} and {n: joined.contents()["rows"][n] for n in names} == default.contents()["rows"]
            for group in (("droid",), ("yam_abc", TELEOP), ("soar", PAIRED), ("armnetbench",)):
                assert abs(sum(joined.share[n] for n in group) - sum(default.share[n] for n in group if n in names)) < 1e-3, (group, joined.share, default.share)
        else:                                                    # and is refused while one of them is not whole
            refused(mix, SM.NAME)
        beside, said = mix(TS.without_new_stores())
        assert set(alone.names) == set(beside.names) == names and json.dumps(alone.contents(), sort_keys=True) == json.dumps(beside.contents(), sort_keys=True)
        assert [alone.locate(i) for i in range(0, len(alone), 7)] == [beside.locate(i) for i in range(0, len(beside), 7)]
        assert (said.count("which this mix does not name") == 2) == (state == "not whole"), said
    for s in (TELEOP, PAIRED):
        shutil.rmtree(root / s)

    got = subprocess.run(["git", "-C", str(REPO), "archive", BEFORE, "stages"], capture_output=True)
    if got.returncode:
        print(f"  the comparison with {BEFORE} is skipped: that commit is not in this checkout", flush=True)
        return
    (tmp / "old").mkdir()
    subprocess.run(["tar", "-x", "-C", str(tmp / "old")], input=got.stdout, check=True)
    (tmp / "dump.py").write_text(TS.DUMP)

    def run_(code, name):
        p = subprocess.run([sys.executable, str(tmp / "dump.py"), str(code), str(root), str(tmp / name)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads((tmp / name).read_text())
    old, new = run_(tmp / "old", "old.json"), run_(REPO, "new.json")
    TS.tables_moved(old, new)
    assert old == new, [k for k in old if old[k] != new.get(k)][:5]
    assert all(any(k.startswith(n + "/") and k.endswith("/sample") for k in new) for n in names) and "mix/0" in new
    print(f"  {len(new):,} outputs identical to {BEFORE}'s", flush=True)


def test_losses():
    top = Path(tempfile.mkdtemp(prefix="opi-raiden-lost-"))
    shutil.copytree(raw() / TELEOP, top / "raw")
    f = top / "raw" / "videos" / R.RIGHT / "chunk-000" / "file-001.mp4"
    whole = f.read_bytes()
    f.unlink()
    film(f, [(n, t) for n, t, _, file in DEMOS if file == 1][:2])                    # it ends after two of the five episodes
    store = top / "root" / TELEOP
    rows = R.read_episodes((top / "raw" / "meta").rglob("*.parquet"), TELEOP)
    T.quiet(R.write_plan, store, R.make_plan(TELEOP, rows, whole=False))
    rep = T.quiet(R.pack, store, top / "raw", 0, 1)
    assert set(rep["lost"]) == {7, 8, 9} and all("no wrist view" in w for w in rep["lost"].values()) and R.todo(store) == [0], rep
    said = stops(R.finish, store)
    assert "3 episodes are not whole" in said and "match the pairs again" in said and not (store / SM.NAME).exists(), said
    assert "packed shards" in stops(R.write_plan, store, R.make_plan(TELEOP, rows, whole=False))
    f.write_bytes(whole)
    rep = T.quiet(R.pack, store, top / "raw", 0, 1)
    assert rep["lost"] == {} and R.todo(store) == [] and T.quiet(R.finish, store)["episodes"] == 10
    # a pair is never dropped in silence: fewer pairs than the list, or fewer demonstrations, is no whole plan
    assert "not the 135" in stops(R.make_plan, PAIRED, R.read_episodes((raw() / PAIRED / "meta").rglob("*.parquet"), PAIRED), {e: ROLLOUTS[e][1] for e in range(8)}, pair_rows())
    assert "10 demonstrations, not 1800" in stops(R.make_plan, TELEOP, rows)


def test_private():
    root, said, _ = packed()
    assert SECRET in (pq.read_table(next((raw() / PAIRED / "meta").rglob("*.parquet")))["eval/note"][0].as_py())
    for f in root.rglob("*"):
        if f.is_file() and f.suffix != ".parquet":
            assert SECRET.encode() not in f.read_bytes(), f
        elif f.is_file():
            assert SECRET not in str(pq.read_table(f).to_pylist()), f
    assert SECRET not in said
    for s in (TELEOP, PAIRED):
        assert set(pq.read_table(root / s / "meta" / "episodes.parquet").column_names) <= R.STORE_COLUMNS
    never = {"eval/checkpoint_path", "eval/note", "eval/run_id", "eval/station", "eval/formal_id", "eval/model_repo", "eval/policy_run"}
    asked = {*R.EPISODE_COLUMNS, *R.ROLLOUT_COLUMNS, *R.JOINT_COLUMNS}
    assert not never & asked and {c for c in asked if c.startswith("eval/")} == set(R.ROLLOUT_COLUMNS)
    copy_ = fresh()
    plan = json.loads((copy_ / TELEOP / "meta" / "plan.json").read_text())
    plan["shards"][0][0]["extra"]["station"] = "x"
    (copy_ / TELEOP / "meta" / "plan.json").write_text(json.dumps(plan))
    assert "do not belong in a store: ['station']" in stops(T.quiet, R.finish, copy_ / TELEOP) and not (copy_ / TELEOP / SM.NAME).exists()
    text = (HERE / "raiden_pairs.csv").read_text()
    assert "/" not in text and "@" not in text and "20" + "26" not in text.split("\n", 1)[0]


def test_backup():
    import hf_backup as K
    s = lambda private: K.Set("made-up", private, "", [K.Part("datasets/v2")], "", "", "", "", "")
    files = [f"datasets/v2/{TELEOP}/frames/shard-0000.tar", f"datasets/v2/{PAIRED}/meta/episodes.parquet",
             f"derived/raiden/full/stage/datasets/v2/{PAIRED}/meta/info.json", f"derived/raiden/pilot/stage/datasets/v2/{TELEOP}/meta/info.json",
             "datasets/v2/yam_abc/frames/shard-0000.tar"]
    assert K.not_ours_to_share(s(True), files) == files[:4]
    assert [x.name for x in K.SETS if K.not_ours_to_share(x, [f"{p.path}/x" for p in x.parts])] == [], "a set of today is stopped"
    hub = types.ModuleType("huggingface_hub")
    hub.create_repo = mock.Mock(side_effect=AssertionError("a repository was made"))
    api, said = mock.Mock(), []
    for private in (False, True):
        for one in files[:4]:
            with (mock.patch.dict(sys.modules, huggingface_hub=hub), mock.patch.object(K, "private_used_bytes", lambda: (0, [])), mock.patch.object(K, "say", said.append),
                  mock.patch.object(K, "plan_set", lambda api, s, root, rehash: ({one: (1, 1)}, {}, {}, [one], None, False))):
                try:
                    K.cmd_sync(api, [s(private)], Path("/nowhere"), types.SimpleNamespace(private_limit_gb=100, rehash=False))
                except SystemExit:
                    pass
            assert not api.mock_calls and any("STOPPED: 1 file" in x and "redistribute=False" in x for x in said), said
            said.clear()


def test_decoy():
    root, _, (touched, before, after) = packed()
    assert touched == "", touched[:2000]
    assert before == after and {p.name for p in root.iterdir()} == {TELEOP, PAIRED, f"{TELEOP}-sheets", f"{PAIRED}-sheets"}
    for f in ("raiden.py", "raiden_modal.py", "store_manifest.py"):
        code = (HERE / f).read_text()
        names = {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Attribute)}
        assert not names & {"data_root", "store_root", "Paths"} and "OPI_DATA" not in code.split('"""', 2)[2], f
    p = subprocess.run([sys.executable, str(HERE / "raiden.py"), "finish", "--source", TELEOP], capture_output=True, text=True)
    assert p.returncode == 2 and "--root" in p.stderr, "a store root must be named: there is no default"


def test_outside():
    tmp = Path(tempfile.mkdtemp(prefix="opi-raiden-out-")).resolve()
    repo, work = tmp / "repo", tmp / "worktree"
    (repo / ".git").mkdir(parents=True)
    work.mkdir()
    (work / ".git").write_text("gitdir: elsewhere\n")                                # a worktree has a file there
    (tmp / "link").symlink_to(repo)
    for where in (repo / "x", work / "x", tmp / "link" / "x", REPO / "outputs" / "raiden-x"):
        p = run("all", TELEOP, where)
        assert p.returncode != 0 and "inside the repository" in p.stderr and not where.exists(), (where, p.stderr)


@made_up_pairs
def test_pilot():
    root = Path(tempfile.mkdtemp(prefix="opi-raiden-pilot-")).resolve()
    for source, n in ((TELEOP, 8), (PAIRED, 8)):
        p = run("all", source, root, "--pilot")
        assert p.returncode == 0, p.stderr[-3000:]
        plan, t = R.read_plan(root / source), pq.read_table(root / source / "meta" / "episodes.parquet")
        assert plan["pilot"] and not plan["whole"] and len(t) == n and len({u["data"] for s in plan["shards"] for u in s}) == R.PILOT_FILES == 2
        assert json.loads((root / source / SM.NAME).read_text())["pilot"] is True and "length_bin" not in t.column_names
    p = subprocess.run([sys.executable, str(HERE / "filter_v2.py"), "--data", str(root), "--out", str(root / "lists"), "--sources", PAIRED], capture_output=True, text=True)
    assert p.returncode == 0 and len((root / "lists" / f"{PAIRED}.csv").read_text().splitlines()) == 1 + 8, p.stderr[-3000:]
    many = [dict(r, episode_index=e, **{"data/file_index": e // 100}) for e, r in enumerate([R.read_episodes((raw() / TELEOP / "meta").rglob("*.parquet"), TELEOP)[0]] * 1800)]
    rows, _ = R.pilot_part(TELEOP, many, [])
    assert len(rows) == R.PILOT_FILES * R.PILOT_EACH and len({R.data_file(r) for r in rows}) == 2


def test_stale():
    top = Path(tempfile.mkdtemp(prefix="opi-raiden-stale-"))
    listed, rows = write_pairs(top / "pairs.csv", pair_rows()), R.read_episodes((raw() / PAIRED / "meta").rglob("*.parquet"), PAIRED)
    store = top / "root" / PAIRED
    with mock.patch.object(R, "PAIRS", listed):
        plan = R.make_plan(PAIRED, rows, {e: ROLLOUTS[e][1] for e in range(8)}, pair_rows(), whole=False)
        assert plan["pairs_sha256"] == hashlib.sha256(listed.read_bytes()).hexdigest() and "pairs_sha256" not in R.read_plan(packed()[0] / TELEOP)
        R.write_plan(store, plan)
        assert R.read_plan(store)["pairs_sha256"] == plan["pairs_sha256"] and R.todo(store) == [0]
        write_pairs(listed, pair_rows()[::-1])
        for f, kw in ((R.read_plan, {}), (R.todo, {}), (R.finish, {}), (R.pack, dict(raw=raw() / PAIRED, k=0, workers=1))):
            refused(f, "another list of pairs", "pairs.csv", "Remove the store and plan it again", store=store, **kw)
        old = json.loads((store / "meta" / "plan.json").read_text())
        old.pop("pairs_sha256")
        (store / "meta" / "plan.json").write_text(json.dumps(old))                    # a plan from before the hash
        refused(R.read_plan, "another list of pairs", store=store)
    # the command line, on a store that is packed and finished
    copy_ = fresh()
    other = write_pairs(top / "other.csv", pair_rows()[:3])
    for job in ("pack", "finish", "sheet"):
        p = subprocess.run([sys.executable, str(HERE / "raiden.py"), job, "--source", PAIRED, "--raw", str(raw() / PAIRED), "--root", str(copy_), "--pairs", str(other)],
                           capture_output=True, text=True)
        assert p.returncode != 0 and "another list of pairs" in p.stderr, (job, p.stderr[-2000:])
    assert SM.check(copy_ / PAIRED), "a refused job changed the store"


def ship(box: Path) -> set[str]:
    """Copies under `box` what raiden_modal.py's image takes from this machine, by its own add_local calls, to the paths it gives them.
    Returns those paths below /opt/opi."""
    took, image = set(), mock.MagicMock()
    for name in ("debian_slim", "pip_install", "env"):
        getattr(image, name).return_value = image

    def folder(src, to, ignore):
        shutil.copytree(src, f"{box}{to}", ignore=lambda d, names: [n for n in names if ignore(Path(d) / n)])
        took.add(to.removeprefix("/opt/opi/"))
        return image

    def file(src, to):
        Path(f"{box}{to}").parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, f"{box}{to}")
        took.add(to.removeprefix("/opt/opi/"))
        return image
    image.add_local_dir.side_effect, image.add_local_file.side_effect = folder, file
    stub = mock.MagicMock(Image=image)
    stub.is_local.return_value = True
    with mock.patch.dict(sys.modules, modal=stub):
        exec(compile((HERE / "raiden_modal.py").read_text(), "raiden_modal.py", "exec"), {"__name__": "x", "__file__": str(HERE / "raiden_modal.py")})
    return took


def test_modal():
    """raiden_modal.py with a stand-in for modal whose functions run here, and a download that copies files."""
    import importlib
    seen, order, busy = {}, [], []

    class Fn:
        def __init__(self, f):
            self.f = f

        def remote(self, *a):
            return self.f(*a)

        def starmap(self, jobs, return_exceptions=False, order_outputs=True):
            return [self.f(*j) for j in jobs]

    def function(**kw):
        return lambda f: seen.__setitem__(f.__name__, kw) or Fn(f)
    entry = lambda *a, **k: a[0] if a and callable(a[0]) else (lambda f: f)
    stub, hub = mock.MagicMock(), types.ModuleType("huggingface_hub")
    stub.App.return_value = types.SimpleNamespace(function=function, local_entrypoint=entry)
    stub.is_local.return_value = False
    table = "meta/episodes/chunk-000/file-000.parquet"
    hub.HfApi = lambda: types.SimpleNamespace(list_repo_tree=lambda *a, **kw: [types.SimpleNamespace(path=table, size=1), types.SimpleNamespace(path="meta/episodes")])
    with mock.patch.dict(sys.modules, modal=stub, huggingface_hub=hub):
        for name in ("bimanual_modal", "raiden_modal"):
            sys.modules.pop(name, None)
        BM = importlib.import_module("bimanual_modal")
        seen.clear()
        M = importlib.import_module("raiden_modal")
        assert [n for n, kw in seen.items() if kw.get("secrets")] == ["fetch"] and seen["fetch"]["max_containers"] == M.HF_WORKERS == 2
        assert not any("gpu" in kw for kw in seen.values()) and all(kw.get("timeout") for kw in seen.values())
        code = (HERE / "raiden_modal.py").read_text()
        assert "gpu=" not in code and "ThreadPool" not in code and "concurrent" not in code and "upload" not in code.split('"""', 2)[2]
        users = {f.name for f in ast.walk(ast.parse(code)) if isinstance(f, ast.FunctionDef) for n in ast.walk(f) if isinstance(n, ast.Name) and n.id in ("_save", "_get", "HfApi")}
        assert users == {"fetch", "download"}, users
        assert code.count("HF_WORKERS = 2") == 1
        for many, fine in ((1, True), (2, True), (3, False), (0, False)):
            space = {"__name__": "x", "__file__": str(HERE / "raiden_modal.py")}
            try:
                exec(compile(code.replace("HF_WORKERS = 2", f"HF_WORKERS = {many}"), "raiden_modal.py", "exec"), space)
            except ValueError:
                assert not fine, many
                continue
            assert fine and space["HF_WORKERS"] == many, many
        tmp = Path(tempfile.mkdtemp(prefix="opi-raiden-modal-")).resolve()
        # finish and the sheets with nothing but what the image ships, laid out as in the container: /opt/opi/stages/...
        box = tmp / "box"
        assert ship(box) == {"stages/06-v2-data", *(f"stages/{f}" for f in M.OTHERS)}
        assert {"02-base-vla/fast_record.py", "02-base-vla/wrong_text.py", *(f"00-set-the-table/data/{f}.py" for f in ("common", "fd_lru", "loader", "latents"))} == set(M.OTHERS)
        (tmp / "box.py").write_text("import sys\nfor m in ('torch', 'transformers', 'sklearn', 'scipy'):\n sys.modules[m] = None\n"
                                    f"sys.path.insert(0, {str(box) + M.CODE!r})\nfrom pathlib import Path\nimport raiden as R\n"
                                    f"R.PAIRS = Path({str(raw() / 'pairs.csv')!r})\n"
                                    "for s in (R.TELEOP, R.PAIRED):\n R.finish(Path(sys.argv[1]) / s), R.sheet(Path(sys.argv[1]) / s, 0)\n"
                                    "assert not [m.__file__ for m in list(sys.modules.values()) if '/stages/' in str(getattr(m, '__file__', '')) and '/box/opt/opi/' not in m.__file__]\n")
        p = subprocess.run([sys.executable, str(tmp / "box.py"), str(fresh())], capture_output=True, text=True, cwd=tmp)
        assert p.returncode == 0, p.stderr[-3000:]
        # the same without one of them fails, so the test does see a missing file
        (box / "opt/opi/stages" / M.OTHERS[-1]).unlink()
        p = subprocess.run([sys.executable, "-B", str(tmp / "box.py"), str(fresh())], capture_output=True, text=True, cwd=tmp)
        assert p.returncode != 0 and "No module named" in p.stderr, p.stderr[-3000:]
        # every function looks at the volume anew before it does anything else
        for f in ast.parse(code).body:
            if isinstance(f, ast.FunctionDef) and any("app.function" in ast.unparse(d) for d in f.decorator_list):
                body = f.body[1:] if ast.get_docstring(f) else f.body
                assert ast.unparse(body[0]) == "_code()", f.name
        stub.Volume.from_name.return_value.reload.reset_mock()
        M._code()
        stub.Volume.from_name.return_value.reload.assert_called_once_with()

        def save(source, name, root):
            assert not busy and source in (TELEOP, PAIRED)
            busy.append(name)
            order.append((source, name))
            (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw() / source / name, Path(root) / name)
            busy.clear()
        listed = write_pairs(tmp / "pairs.csv", pair_rows())
        with (mock.patch.object(BM, "_save", save), mock.patch.object(M, "WORK", str(tmp / "vol")), mock.patch.object(M, "RAW", str(tmp / "raw")),
              mock.patch.object(M, "WORKERS", 1), mock.patch.object(R, "PAIRS", listed)):
            inside = REPO / "outputs" / "sheets"
            for job in (lambda: M.pilot(TELEOP, str(inside)), lambda: M.sheets(TELEOP, str(inside))):
                assert "inside the repository" in stops(job)
            assert not order and not inside.exists() and not (tmp / "vol").exists(), "refused before anything was read"
            for s in (TELEOP, PAIRED):
                assert "not yet" in stops(M.pack, s), "all of a source before its pilot"
            assert "not yet" in stops(M.pilot, PAIRED, str(tmp / "out")) and not order, "the rollouts before the demonstrations"
            for s in (TELEOP, PAIRED):
                T.quiet(M.pilot, s, str(tmp / "out"))
            first = list(order)
            assert "not yet" in stops(M.pack, PAIRED), "the pilot's demonstrations are no statistics for all rollouts"
            with mock.patch.object(R, "DEMONSTRATIONS", len(DEMOS)):
                for s in (TELEOP, PAIRED):
                    T.quiet(M.pack, s)
            order.clear()
            T.quiet(M.pack, TELEOP)                                                   # everything is there: nothing is read again
            assert order == []
            T.quiet(M.sheets, PAIRED, str(tmp / "out2"))
            # other pairs in the list, and everything of the old ones is packed: said, and not taken for done
            write_pairs(listed, pair_rows()[::-1])
            for job in (lambda: M.pack(PAIRED), lambda: M.pilot(PAIRED, str(tmp / "out3")), lambda: M.sheets(PAIRED, str(tmp / "out3"))):
                refused(job, "another list of pairs")
            T.quiet(M.pack, TELEOP)
            assert order == []
    for name in ("bimanual_modal", "raiden_modal"):
        sys.modules.pop(name, None)
    pilot, full = (tmp / "vol" / k / "stage" / "datasets" / "v2" for k in ("pilot", "full"))
    for s in (TELEOP, PAIRED):
        assert SM.check(pilot / s)["pilot"] is True and SM.check(full / s)["pilot"] is False
    assert build(full)[0].names == [TELEOP, PAIRED] and not any((tmp / "raw").iterdir()), "the downloads are deleted after each job"
    assert sorted(p.name for p in (tmp / "out").iterdir()) == sorted(f"{s}-{x}" for s in (TELEOP, PAIRED) for x in ("0000.png", "0000.txt", "stats.json"))
    assert (tmp / "out2" / f"{PAIRED}-0000.png").read_bytes()[:4] == b"\x89PNG" and "tail cut 30 frames" in (tmp / "out2" / f"{PAIRED}-0000.txt").read_text()
    # a pilot reads the episode table, two data files (for the rollouts' tails and again for the shard) and three videos of each
    count = collections.Counter(s for s, _ in first)
    assert count == {TELEOP: 1 + 2 * 4, PAIRED: 1 + 2 + 2 * 4}, count


if __name__ == "__main__":
    T.main.__globals__.update({k: v for k, v in globals().items() if k.startswith("test_")})
    for k in [k for k in vars(T) if k.startswith("test_") and k not in globals()]:
        delattr(T, k)
    T.main()
