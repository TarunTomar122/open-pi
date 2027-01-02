# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "huggingface_hub==2.8.0"]
# ///
"""so100_v4: download, check and pack SO-100/101 sets of owners that no other store has, from their own repositories on the Hub. Plain CPU work for one
job or a job array; README, "More SO-100/101 owners".

  P="uv run stages/06-v2-data/so100_v4_pack.py --candidates so100_v4_candidates.csv --out-root <work folder>"
  $P --fingerprints [--stores <datasets/v2>]                     once, first: the state fingerprints of every test owner's sets (so100_leaks.py), and with
                                                                 --stores also of the SO-100 stores packed before, whose copies are left out
  $P --pilot 20 --delete-raw                                     20 owners, one set of each
  $P --sheet 60                                                  a contact sheet and the lists of what is done so far
  $P --shard-idx $SLURM_ARRAY_TASK_ID --num-shards 32 --delete-raw     one job of an array
  $P --merge --store <datasets/v2>/so100_v4                      one store out of the packed sets, with its statistics

Each set goes through these steps and is left out at the first that fails (status/<number>.json says why):
  owner      role train, and no test owner (sources.v4_train_rows): the 30 owners of the unseen-arm test and the file's held-out ones
  meta       format, robot, six joints in order, rate, licence tag as it is today (build_manifest.v4_problems), a scene and a gripper camera by name
  text       each episode's own instruction (pack_v2.episode_text); an unusable one leaves its episode out (sources.label_dropped)
  units      degrees or percent by the servo's step (so100_units.py); unsure: out
  copies     one episode that is a recording of a test owner: the whole set is out. One we have already: that episode is out
  pictures   only now the videos, of the two cameras and the first --max-episodes episodes alone; packed at 5 Hz like every store
  cameras    the share of still pixels agrees with the two cameras' names (so100_views.py)

<out-root>/parts/<owner>__<set>/ is a store of one set (frames/, data/, wrist/, meta/), status/ has one file per set, written last, so a job that was
stopped goes on where it was; a set that failed by the network is tried again, one that was left out is not (delete its status file for that).
Downloads go to --raw, by default under $HF_HUB_CACHE if that is set, else <out-root>/raw; proxies and $HF_TOKEN count as for huggingface_hub."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
import build_manifest as M  # noqa: E402
import pack_v2  # noqa: E402
import pack_wrist  # noqa: E402
import so100_leaks as leaks  # noqa: E402
import so100_units  # noqa: E402
import so100_views as views  # noqa: E402
import stats_v2  # noqa: E402
from common import atomic_write_json, write_parquet  # noqa: E402
from lerobot_io import LeRobotSet, column  # noqa: E402
from so100_calib import UNITS_FILE  # noqa: E402
from sources import (SOURCES, UNSEEN_OWNERS, V4_DIR, label_dropped, read_token, source_step, v4_candidates, v4_robot,  # noqa: E402
                     v4_test_owners, v4_train_rows)

SRC = SOURCES["so100_v4"]
MAX_EPISODES, BLOCK = 40, 100          # episode numbers: BLOCK times the set's row in the candidate file, and on from there
NETWORK_TRIES = 6


class Left(Exception):
    """The set is left out, for this reason."""


class NetworkTrouble(Exception):
    """Not the set's fault: another job tries again."""


# ---------- where the files come from ----------
class Hub:
    """The uploaders' own repositories, each at its fixed revision."""

    def __init__(self, raw: Path, delete: bool):
        from huggingface_hub import HfApi
        self.raw, self.delete, self.token = raw, delete, read_token()
        self.api = HfApi(token=self.token or False)

    def _try(self, fn, what: str):
        try:
            return M.retry(fn, NETWORK_TRIES)
        except Exception as e:
            kind = type(e).__name__
            if "NotFound" in kind or "Gated" in kind:
                raise Left(f"repository or file gone or gated ({kind})") from e
            raise NetworkTrouble(f"{what}: {kind}: {str(e)[:200]}") from e

    def look(self, r: dict) -> tuple[list[str], str]:
        """(the files, the licence tags) of a set's repository."""
        info = self._try(lambda: self.api.dataset_info(r["set"], revision=r["revision"] or None), r["set"])
        return [s.rfilename for s in info.siblings], " ".join(t[len("license:"):] for t in (info.tags or []) if t.startswith("license:"))

    def sets_of(self, owner: str) -> list[dict]:
        """Every dataset of an owner that says LeRobot, at its present revision. The Hub's author filter wants the name as its owner spells it, and
        ours are in lower case; its search does not care, so it gives the spelling."""
        named = lambda who: self._try(lambda: list(self.api.list_datasets(author=who, full=True)), who)
        found = named(owner)
        if not found:
            hits = self._try(lambda: [d.id.split("/")[0] for d in self.api.list_datasets(search=owner)], owner)
            found = [d for who in sorted({h for h in hits if h.lower() == owner.lower()}) for d in named(who)]
        return [dict(set=d.id, revision=d.sha or "", owner=d.id.split("/")[0].lower()) for d in found
                if any(t.lower() == "lerobot" for t in (d.tags or [])) or any(s.rfilename == "meta/info.json" for s in (d.siblings or []))]

    def folder(self, r: dict) -> Path:
        return self.raw / r["set"]

    def get(self, r: dict, names) -> Path:
        from huggingface_hub import hf_hub_download
        root, names = self.folder(r), [n for n in names if not (self.folder(r) / n).exists()]
        one = lambda n: self._try(lambda: hf_hub_download(r["set"], n, repo_type="dataset", revision=r["revision"] or None, local_dir=root,
                                                          token=self.token or False), n)
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(one, names))
        return root

    def done(self, r: dict):
        """A finished set's download goes, if --delete-raw asks for it: the folder that `get` made, nothing else."""
        if self.delete and self.folder(r).is_dir():
            shutil.rmtree(self.folder(r))


class Local:
    """Sets that lie in <folder>/<owner>/<set> already (tests, or a machine without the internet). Nothing there is ever deleted."""

    def __init__(self, folder: Path):
        self.raw = folder

    def look(self, r):
        root = self.folder(r)
        if not (root / "meta" / "info.json").exists():
            raise Left("repository or file gone or gated (not in --local)")
        return [str(p.relative_to(root)) for p in sorted(root.rglob("*")) if p.is_file()], r.get("licence", "")

    def sets_of(self, owner):
        return [dict(set=f"{d.name}/{s.name}", revision="", owner=owner) for d in sorted(self.raw.iterdir()) if d.name.lower() == owner
                for s in sorted(d.iterdir()) if (s / "meta" / "info.json").exists()]

    def folder(self, r):
        return self.raw / r["set"]

    def get(self, r, names):
        gone = [n for n in names if not (self.folder(r) / n).exists()]
        if gone:
            raise Left(f"{len(gone)} files missing, first {gone[0]}")
        return self.folder(r)

    def done(self, r):
        pass


# ---------- one set ----------
def part_dir(out: Path, r: dict) -> Path:
    return out / "parts" / r["set"].replace("/", "__")


def status_path(out: Path, r: dict) -> Path:
    return out / "status" / f"{r['at']:05d}.json"


def read_status(out: Path, r: dict) -> dict | None:
    p = status_path(out, r)
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    if (s["set"], s["revision"]) != (r["set"], r["revision"]):
        raise SystemExit(f"{p} is about {s['set']}, row {r['at']} of the candidate file is {r['set']}: another file, so another --out-root")
    return s


def meta_files(files) -> list[str]:
    return [f for f in files if f in ("meta/info.json", "meta/tasks.jsonl", "meta/tasks.parquet", "meta/episodes.jsonl")
            or f.startswith("meta/episodes/") and f.endswith(".parquet")]


def file_of(ds: LeRobotSet, path: Path) -> str:
    return path.relative_to(ds.root).as_posix()


def states(ds: LeRobotSet, ep: int) -> np.ndarray:
    S = np.asarray(column(ds.table(ep, ["observation.state"]), "observation.state"), np.float32)
    if S.ndim != 2 or S.shape[1] != 6:
        raise ValueError(f"episode {ep}: states {S.shape}, not 6 numbers a row")
    return S


def pack_set(r: dict, hub, out: Path, index: leaks.Index, max_episodes: int, workers: int, say: dict):
    """Everything from the repository to the part store; what is known goes into `say` as soon as it is. Left: why the set is out."""
    files, licence = hub.look(r)
    root = hub.get(r, meta_files(files))
    info = json.loads((root / "meta" / "info.json").read_text())
    say.update(robot=info.get("robot_type"), licence=licence, codebase=info.get("codebase_version"), fps=info.get("fps"))
    why = M.v4_problems(info, licence)
    scene, wrist = M.v4_cameras(info)
    say.update(scene=scene, wrist=wrist, row=M.v4_row(dict(r, licence=licence), info, scene, wrist))
    if why:
        raise Left("; ".join(why))
    if not scene or not wrist:
        raise Left("no scene camera" if not scene else "no gripper camera")
    ds = LeRobotSet(root, cameras=(scene, wrist))
    step = source_step(SRC, ds.fps)
    eps = ds.episodes[:max_episodes]
    hub.get(r, sorted({file_of(ds, ds.data_path(e["episode_index"])) for e in eps}))

    texts, units, left, by_ep, rows = pack_v2.task_texts(root), [], Counter(), {}, []
    for e in eps:
        ep = e["episode_index"]
        text = pack_v2.episode_text(ds, e, texts)
        if bad := label_dropped(text, r["set"]):
            left[f"label_{bad}"] += 1
            continue
        by_ep[ep] = states(ds, ep)
        rows.append(dict(set=r["set"], root=str(root), robot=v4_robot(str(info.get("robot_type") or ""), r["set"]), camera=scene, src_episode=ep,
                         length=e["length"], fps=ds.fps, step=step, instructions=[text]))
    say["episodes_left_out"] = left
    if not rows:
        raise Left("no episode with a usable instruction")
    unit, got = so100_units.units(np.concatenate(list(by_ep.values())), np.repeat(list(by_ep), [len(s) for s in by_ep.values()]))
    say.update(units=unit, units_seen=got)
    if unit == "unsure":
        raise Left(f"units unsure: {got['why']}")
    prints = {ep: leaks.hashes(s) for ep, s in by_ep.items()}
    for u in rows:
        copies = index.copies(prints[u["src_episode"]])
        test = [c for c in copies if c[0].startswith("test:")]
        if test:
            raise Left(f"copy of a test recording: episode {u['src_episode']} is {test[0][0]} ({test[0][1]:.0%})")
        if copies:
            left["copy of " + copies[0][0].split(":")[1].split("/")[0]] += 1
        else:
            units.append(u)
    if not units:
        raise Left("every episode is a copy of one we have")

    hub.get(r, sorted({file_of(ds, ds.video(u["src_episode"], c)[0]) for u in units for c in (scene, wrist)}))
    part = part_dir(out, r)
    if part.exists():                                 # a job was stopped in the middle of it
        shutil.rmtree(part)
    for k, u in enumerate(pack_v2._finish_units(SRC, units)):
        u["episode"] = r["at"] * BLOCK + k
    rep = pack_v2.pack_shard(SRC, part, 0, units, workers)
    bad = {b["episode"] for b in rep["bad_episodes"]}
    say["bad_episodes"] = rep["bad_episodes"][:5]
    if len(bad) == len(units):
        raise Left(f"no episode decodes: {rep['bad_episodes'][0]['error']}")
    plan = dict(shards=[units], max_episodes=max_episodes)
    atomic_write_json(part / "meta" / "plan.json", plan)
    pack_v2.finalize(SRC, part, plan)
    jobs = {u["episode"]: dict(source=SRC.name, src_episode=u["src_episode"], length=u["length"], fps=u["fps"], meta=str(root), wrist=str(root), camera=wrist)
            for u in units}
    w = pack_wrist.pack_shard(SRC.name, part, 0, jobs, workers)
    say.update(episodes=len(units) - len(bad), rows=rep["frames"], rows_with_wrist=w["with_wrist"], text=units[0]["instructions"][0],
               texts=len({u["instructions"][0] for u in units}))
    still = look_at(part, say)
    if still != "ok":
        raise Left(still)
    own = leaks.Index()
    for u in units:
        if u["episode"] not in bad:
            own.add(f"train:{SRC.name}/{r['set']}/{u['episode']}", prints[u["src_episode"]])
    own.save(part / "meta" / "fingerprints.npz")


def part_reader(part: Path, which: str):
    """(row -> picture or None) of a part store's scene or wrist camera, its table, its tar open until the process ends its use."""
    from PIL import Image
    t = pq.read_table(part / ("data" if which == "scene" else "wrist") / "shard-0000.parquet")
    off, size = (t[c].to_numpy() for c in (("jpeg_offset", "jpeg_size") if which == "scene" else ("wrist_offset", "wrist_size")))
    f = open(part / ("frames" if which == "scene" else "wrist") / "shard-0000.tar", "rb")

    def read(k: int):
        if off[k] < 0:
            return None
        f.seek(int(off[k]))
        return np.asarray(Image.open(io.BytesIO(f.read(int(size[k])))).convert("RGB"))
    return read, t, f


def look_at(part: Path, say: dict) -> str:
    """The cameras' verdict (so100_views.py), with the two numbers and a thumbnail of each camera for the contact sheet in `say`."""
    (scene, t, f), (wrist, _, g) = part_reader(part, "scene"), part_reader(part, "wrist")
    with f, g:
        S = t["state"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        at = views.moving_pairs(S, t["episode"].to_numpy())
        a, b = views.still_share(scene, at), views.still_share(wrist, at)
        mid = len(t) // 2
        say["thumbnail"] = views.thumbnail(scene(mid), wrist(mid))
    say.update(still_scene=None if a is None else round(a, 3), still_wrist=None if b is None else round(b, 3))
    return views.verdict(a, b)


def one_set(r: dict, hub, out: Path, index: leaks.Index, max_episodes: int, workers: int, sha: str) -> dict:
    t0, say = time.time(), dict(at=r["at"], set=r["set"], revision=r["revision"], owner=r["owner"], candidates=sha, max_episodes=max_episodes)
    try:
        pack_set(r, hub, out, index, max_episodes, workers, say)
        result, why = "packed", ""
    except Left as e:
        result, why = "left out", str(e)
    except (NetworkTrouble, BrokenProcessPool, MemoryError) as e:      # the machine's trouble and not the set's: the next run tries again
        result, why = "error", f"{type(e).__name__}: {e}"
    except Exception as e:                            # the set's own files: broken, or not what its info.json says
        if isinstance(e, OSError) and not isinstance(e, FileNotFoundError) and e.errno in (28, 122, 5):      # no space, over the quota, a failing disk
            raise
        result, why = "left out", f"cannot be read: {type(e).__name__}: {str(e)[:300]}"
    if result != "packed" and part_dir(out, r).exists():
        shutil.rmtree(part_dir(out, r))
    thumb = say.pop("thumbnail", None)
    if thumb:
        p = out / "thumbs" / f"{r['at']:05d}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(thumb)
    if result != "error":
        hub.done(r)
    say.update(result=result, why=why, seconds=round(time.time() - t0, 1))
    status_path(out, r).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(status_path(out, r), say)       # last: the set is done
    print(f"{r['at']:05d} {r['set']}: {result}{': ' + why if why else ''} ({say['seconds']} s)", flush=True)
    return say


def pilot_rows(rows: list[dict], n: int) -> list[dict]:
    """n sets of n owners, evenly spaced over the file."""
    first: dict[str, dict] = {}
    for r in rows:
        first.setdefault(r["owner"], r)
    own = list(first.values())
    return [own[k] for k in sorted(set(np.linspace(0, len(own) - 1, min(n, len(own))).round().astype(int).tolist()))]


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_index(path: Path, test_owners: set[str], without: set[str]) -> leaks.Index:
    """The fingerprint index, which must hold at least one episode of every test owner."""
    if not path.exists():
        raise SystemExit(f"no {path}: make it first (--fingerprints). Without it a copy of a test set could be trained on")
    index = leaks.Index.load(path)
    gone = sorted(test_owners - set(index.owners) - without)
    if gone:
        raise SystemExit(f"{path} has no episode of {len(gone)} test owners: {', '.join(gone)}. Run --fingerprints again, or name those whose sets are "
                         "gone from the Hub in --without-owners")
    return index


# ---------- the index of what must not be copied ----------
def fingerprint_set(r: dict, hub, keep: Path) -> tuple[dict, str]:
    """Every episode of one test set at its own rate, from its tables alone, kept in `keep`. Returns (r, why there is none)."""
    f = keep / f"{r['set'].replace('/', '__')}.npz"
    if f.exists():
        return r, ""
    try:
        files, _ = hub.look(r)
        data = [n for n in files if n.startswith("data/") and n.endswith(".parquet")]
        root = hub.get(r, [*[n for n in files if n == "meta/info.json"], *data])
        index = leaks.Index(owners=[r["owner"]])
        for n in data:
            t = pq.read_table(root / n, columns=["observation.state", "episode_index"])
            S, ep = column(t, "observation.state"), t["episode_index"].to_numpy()
            if S.ndim != 2 or S.shape[1] != 6:
                raise Left("no states of 6 numbers")
            for e in np.unique(ep).tolist():
                index.add(f"test:{r['set']}/{e}", leaks.hashes(S[ep == e]))
        if not len(index):
            raise Left("no episode")
        index.save(f)
        hub.done(r)
        return r, ""
    except NetworkTrouble:
        raise
    except Exception as e:
        hub.done(r)
        return r, str(e) if isinstance(e, Left) else f"{type(e).__name__}: {str(e)[:150]}"


def make_index(rows, hub, out: Path, path: Path, stores: Path | None):
    held = [r for r in rows if r["role"] == "heldout_test"]
    with ThreadPoolExecutor(8) as ex:
        mine = [r for got in ex.map(hub.sets_of, sorted(UNSEEN_OWNERS)) for r in got]
        print(f"fingerprints: {len(mine)} sets of the {len(UNSEEN_OWNERS)} unseen owners, {len(held)} held-out sets of the candidate file", flush=True)
        done = list(ex.map(lambda r: fingerprint_set(r, hub, out / "fingerprints"), mine + held))
    index = leaks.Index()
    for r, why in done:
        if why:
            print(f"  {r['set']}: none ({why})", flush=True)
            continue
        part = leaks.Index.load(out / "fingerprints" / f"{r['set'].replace('/', '__')}.npz")
        index.names += part.names
        index.parts += part.parts
        index.owners = sorted({*index.owners, r["owner"]})
    print(f"fingerprints: {len(index):,} test episodes of {len(index.owners)} owners", flush=True)
    if not stores:
        print("fingerprints: WARNING no --stores: copies of so100_v1 to _v3 and armnetbench episodes are not found, so re-cut copies can enter so100_v4", flush=True)
    for name in ("so100_v1", "so100_v2", "so100_v3", "armnetbench") if stores else ():
        if not (stores / name / "meta" / "episodes.parquet").exists():
            print(f"fingerprints: WARNING {name} is not under {stores}: its copies are not found", flush=True)
            continue
        n = len(index)
        leaks.add_store(index, stores / name)
        print(f"fingerprints: {name}: {len(index) - n:,} episodes", flush=True)
    index.save(path)
    gone = sorted(v4_test_owners(rows) - set(index.owners))
    if gone:
        raise SystemExit(f"wrote {path}, but {len(gone)} test owners have no readable set: {', '.join(gone)}. Look at the lines above; if their sets are "
                         f"gone from the Hub, pass --without-owners {','.join(gone)} from here on")
    print(f"wrote {path}", flush=True)


# ---------- lists and contact sheet ----------
def statuses(out: Path, rows) -> list[tuple[dict, dict]]:
    return [(r, s) for r in rows if (s := read_status(out, r)) is not None]


def write_csv(path: Path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def write_lists(out: Path, done) -> Path:
    """lists/so100_v4_manifest.csv, _cameras.csv and _wrist.csv of the sets looked at so far: what $OPI_SO100_V4_DIR names."""
    folder, man, cams, wrist = out / "lists", [], [], []
    for r, s in done:
        if s["result"] == "error":
            continue
        row = s.get("row") or dict(source="so100_v4", set=r["set"], revision=r["revision"], role=r["role"], licence=r["licence"])
        why = s["why"]
        man.append(dict(row, keep="no" if why else "yes", reason=why, units=s.get("units", "")))
        if s.get("still_scene") is not None or s.get("still_wrist") is not None:
            ok = "yes" if s["result"] == "packed" else "no"
            for key, view in (("scene", "scene"), ("wrist", "wrist")):
                x = dict(source="so100_v4", set=r["set"], camera=s[key], view=view, still=s.get(f"still_{key}"), agrees=ok)
                cams.append(x)
                if view == "wrist" and ok == "yes":
                    wrist.append(x)
    columns = ("source", "set", "camera", "view", "still", "agrees")
    write_csv(folder / "so100_v4_manifest.csv", M.V4_MANIFEST, man)
    write_csv(folder / "so100_v4_cameras.csv", columns, cams)
    write_csv(folder / "so100_v4_wrist.csv", columns, wrist)
    return folder


def summary(done, rows) -> str:
    n = Counter(s["result"] for _, s in done)
    packed = [s for _, s in done if s["result"] == "packed"]
    hours = sum(s["rows"] for s in packed) / 5 / 3600
    lines = [f"so100_v4: {len(done)} of {len(rows)} sets looked at: {n['packed']} packed ({len({s['owner'] for s in packed})} owners, "
             f"{sum(s['episodes'] for s in packed):,} episodes, {hours:.1f} h), {n['left out']} left out, {n['error']} to try again",
             "units: " + (", ".join(f"{k} {v}" for k, v in Counter(s["units"] for s in packed).most_common()) or "none yet")]
    why = Counter(s["why"].split(":")[0].split(";")[0] for _, s in done if s["result"] == "left out")
    lines += [f"  left out, {k}: {v}" for k, v in why.most_common()]
    return "\n".join(lines)


def sheet(out: Path, done, n: int) -> Path:
    """The newest state of up to n sets that got as far as their pictures, evenly spaced."""
    have = [(r, s) for r, s in done if (out / "thumbs" / f"{r['at']:05d}.jpg").exists()]
    if len(have) > n:
        have = [have[k] for k in np.linspace(0, len(have) - 1, n).round().astype(int)]
    items = []
    for r, s in have:
        num = lambda x: "?" if x is None else f"{x:.2f}"
        items.append(((out / "thumbs" / f"{r['at']:05d}.jpg").read_bytes(),
                      [f"{r['at']} {r['set']}", s.get("text", ""), f"{(s.get('scene') or '?').split('.')[-1]} {num(s.get('still_scene'))} | "
                       f"{(s.get('wrist') or '?').split('.')[-1]} {num(s.get('still_wrist'))} still", f"{s.get('units')}, {s.get('episodes')} episodes, "
                       f"{s.get('texts')} texts", s["why"] or "packed"], s["result"] == "packed"))
    path = out / "contact_sheet.jpg"
    print(f"contact sheet of {views.contact_sheet(items, path)} sets (left: scene camera, right: gripper camera; red bar: left out): {path}", flush=True)
    return path


# ---------- one store out of the parts ----------
def tar_body(ends: np.ndarray) -> int:
    """How many bytes of a tar hold its members, without the empty blocks that close it. ends: where each member's data end."""
    return -(-int(ends.max()) // 512) * 512 if len(ends) else 0


def join_shard(store: Path, k: int, parts: list[tuple[Path, set[int]]]) -> dict:
    """Shard k: the parts' tars one after the other, and their tables with the offsets moved along, without the rows of the episodes in each part's set."""
    tar, table, report = pack_v2.shard_paths(store, k)
    wtar, wtable = store / "wrist" / f"shard-{k:04d}.tar", store / "wrist" / f"shard-{k:04d}.parquet"
    for p in (tar, wtar, table, report):
        p.parent.mkdir(parents=True, exist_ok=True)
    data, wrist, reps = [], [], []
    with open(tar, "wb") as f, open(wtar, "wb") as g:
        for part, out_eps in parts:
            d = pq.read_table(part / "data" / "shard-0000.parquet")
            w = pq.read_table(part / "wrist" / "shard-0000.parquet")
            if not (d["episode"].equals(w["episode"]) and d["row"].equals(w["row"])):
                raise SystemExit(f"{part}: its wrist table has other rows than its data")
            for t, src, dst, off, size, into in ((d, part / "frames", f, "jpeg_offset", "jpeg_size", data), (w, part / "wrist", g, "wrist_offset", "wrist_size", wrist)):
                at, o, s = dst.tell(), t[off].to_numpy(), t[size].to_numpy()
                with open(src / "shard-0000.tar", "rb") as h:
                    todo = tar_body((o + s)[o >= 0])
                    while todo:
                        block = h.read(min(todo, 1 << 24))
                        if not block:
                            raise SystemExit(f"{src}/shard-0000.tar is shorter than its table says")
                        dst.write(block)
                        todo -= len(block)
                t = t.set_column(t.column_names.index(off), off, pa.array(np.where(o >= 0, o + at, o), pa.int64()))
                into.append(t.filter(pc.invert(pc.is_in(t["episode"], pa.array(sorted(out_eps), pa.int32())))) if out_eps else t)
            reps.append(json.loads((part / "reports" / "shard-0000.json").read_text()))
        for x in (f, g):
            x.write(b"\0" * 1024)
    d, w = pa.concat_tables(data), pa.concat_tables(wrist)
    write_parquet(d, table)
    write_parquet(w, wtable)
    std, size, woff = d["pixel_std"].to_numpy(), d["jpeg_size"].to_numpy(), w["wrist_offset"].to_numpy()
    eps = np.unique(d["episode"].to_numpy())
    atomic_write_json(report, dict(shard=k, episodes=len(eps), frames=len(d), bad_episodes=[], short_videos=sum(r["short_videos"] for r in reps),
                                   tar_bytes=tar.stat().st_size, jpeg_bytes=int(size.sum()), kb_per_frame=round(float(size.mean()) / 1000, 2),
                                   frames_std_below_2=int((std < 2).sum()), seconds=0, processes=1))
    has = w["episode"].to_numpy()[woff >= 0]
    atomic_write_json(store / "reports" / f"wrist-shard-{k:04d}.json", dict(shard=k, rows=len(w), with_wrist=int((woff >= 0).sum()), episodes=len(eps),
                      episodes_with_wrist=len(np.unique(has)), missing_why={}, tar_bytes=wtar.stat().st_size, seconds=0))
    return dict(rows=len(d))


def copies_among(out: Path, packed, index: leaks.Index) -> tuple[dict[str, set[int]], dict[str, str]]:
    """({set: episodes that leave because an earlier set, the same set or an older store has the recording}, {set: the test recording it copies, so that all
    of it leaves}) over every packed set together; the index may be newer than the one each was packed with."""
    every, where = leaks.Index(), []
    for r, _ in packed:
        own = leaks.Index.load(part_dir(out, r) / "meta" / "fingerprints.npz")
        for name, h in zip(own.names, own.parts):
            every.add(name, h)
            where.append((r["set"], int(name.rsplit("/", 1)[1])))
    place, gone, test = {n: k for k, n in enumerate(every.names)}, {}, {}
    for k, h in enumerate(every.parts):
        for name, share in index.copies(h):
            if name.startswith("test:"):
                test.setdefault(where[k][0], f"{name} ({share:.0%})")
            else:
                gone.setdefault(where[k][0], set()).add(where[k][1])
    for k, h in enumerate(every.parts):
        st, ep = where[k]
        if st in test:
            continue
        for name, _ in every.copies(h):
            j = place[name]
            st2, ep2 = where[j]
            if j < k and st2 not in test and ep2 not in gone.get(st2, ()):
                gone.setdefault(st, set()).add(ep)
                break
    return gone, test


def merge(out: Path, rows, test_owners: set[str], index: leaks.Index, store: Path, sha: str, allow_missing: bool):
    done = statuses(out, rows)
    todo = [r["set"] for r in rows if (s := read_status(out, r)) is None or s["result"] == "error"]
    print(summary(done, rows), flush=True)
    if todo and not allow_missing:
        raise SystemExit(f"{len(todo)} sets are not done, first {todo[0]}: run the array again, or --allow-missing to go without them")
    other = {s["candidates"] for _, s in done} - {sha}
    if other:
        raise SystemExit(f"some sets were packed with another candidate file ({', '.join(sorted(other))}, now {sha}): use another --out-root")
    if store.exists():
        raise SystemExit(f"{store} exists: move it away first")
    packed = [(r, s) for r, s in done if s["result"] == "packed"]
    gone, test = copies_among(out, packed, index)
    for st, name in sorted(test.items()):
        print(f"{st}: left out, a copy of the test recording {name}", flush=True)
    if gone:
        print(f"{sum(map(len, gone.values())):,} episodes of {len(gone)} sets left out: copies of a recording in another set or store", flush=True)
    tmp = store.with_name(store.name + ".tmp")
    if tmp.exists():                                  # an earlier merge that did not end; nothing else has this name
        shutil.rmtree(tmp)
    shards, groups, parts, units, n, kept = [], [], [], [], 0, []
    for r, s in packed:
        part = part_dir(out, r)
        rep = json.loads((part / "reports" / "shard-0000.json").read_text())
        bad = {b["episode"] for b in rep["bad_episodes"]} | gone.get(r["set"], set())
        mine = [u for u in json.loads((part / "meta" / "plan.json").read_text())["shards"][0] if u["episode"] not in bad]
        if r["set"] in test or not mine:
            continue
        kept.append((r, s, len(mine)))
        parts.append((part, gone.get(r["set"], set())))
        units += mine
        n += sum(u["n_rows"] for u in mine)
        if n >= pack_v2.SHARD_FRAMES:
            groups.append(parts)
            shards.append(units)
            parts, units, n = [], [], 0
    if parts:
        groups.append(parts)
        shards.append(units)
    if not shards:
        raise SystemExit("no packed set to merge")
    bad = sorted({u["set"] for x in shards for u in x if u["set"].split("/")[0].lower() in test_owners})
    if bad:
        raise SystemExit(f"test owners among the packed sets: {', '.join(bad)}. Nothing was written")
    for k, g in enumerate(groups):
        got = join_shard(tmp, k, g)
        print(f"so100_v4 shard {k:04d}: {len(g)} sets, {got['rows']:,} rows", flush=True)
    plan = dict(format=pack_v2.FORMAT, source=SRC.name, repo=SRC.repo, revision=SRC.revision, max_episodes=packed[0][1]["max_episodes"], episodes=sum(map(len, shards)),
                shards=shards, report=dict(candidates=sha, sets=len(kept), left_out_as_copies=sum(map(len, gone.values())), left_out_as_test_copies=len(test)))
    atomic_write_json(tmp / "meta" / "plan.json", plan)
    pack_v2.finalize(SRC, tmp, plan)
    lists = write_lists(out, done)
    os.environ[V4_DIR] = str(lists)
    pack_wrist.summarise(SRC.name, tmp)
    atomic_write_json(tmp / "meta" / UNITS_FILE, {r["set"]: s["units"] for r, s, _ in kept})
    write_csv(tmp / "meta" / "so100_v4_sets.csv", ("set", "revision", "licence", "robot", "episodes", "units", "scene", "wrist", "still_scene", "still_wrist"),
              [dict(s, episodes=k) for _, s, k in kept])
    index.only("test").save(tmp / "meta" / leaks.TEST_INDEX)
    stats_v2.build(tmp)
    os.replace(tmp, store)
    print(f"wrote {store}: {len(kept)} sets of {len({r['owner'] for r, _, _ in kept})} owners. Next: text_embed.py for its instructions, so100_calib.py and filter_v2.py "
          f"over all SO-100 stores, and export {V4_DIR}={lists}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="The steps are in the module text.")
    ap.add_argument("--candidates", required=True, help="the candidate file (set, revision, ..., role)")
    ap.add_argument("--out-root", required=True, help="the work folder, the same for every job")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--pilot", type=int, default=0, help="only this many sets, of as many owners")
    ap.add_argument("--max-episodes", type=int, default=MAX_EPISODES, help=f"the first episodes of each set (default {MAX_EPISODES}, at most {BLOCK})")
    ap.add_argument("--workers", type=int, default=2, help="processes that decode one set")
    ap.add_argument("--raw", help="where downloads go; default $HF_HUB_CACHE/open-pi-so100-v4, else <out-root>/raw")
    ap.add_argument("--local", help="read the sets from <folder>/<owner>/<set> and not from the Hub")
    ap.add_argument("--delete-raw", action="store_true", help="delete each set's download once the set is done")
    ap.add_argument("--index", help="the fingerprint index, default <out-root>/fingerprints.npz")
    ap.add_argument("--without-owners", default="", help="test owners whose sets are gone from the Hub, so that the index cannot have them")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--fingerprints", action="store_true", help="make the index and stop")
    what.add_argument("--sheet", type=int, metavar="N", help="a contact sheet of up to N sets and the lists, and stop")
    what.add_argument("--merge", action="store_true", help="make the store and stop")
    ap.add_argument("--stores", help="--fingerprints: datasets/v2 with the SO-100 stores packed before")
    ap.add_argument("--store", help="--merge: the store to write, a folder named so100_v4")
    ap.add_argument("--allow-missing", action="store_true", help="--merge: although some sets are not done")
    a = ap.parse_args(argv)
    if not 0 <= a.shard_idx < a.num_shards or not 1 <= a.max_episodes <= BLOCK or a.pilot < 0:
        ap.error(f"--shard-idx lies in 0 ... --num-shards - 1, --max-episodes in 1 ... {BLOCK}")
    if a.merge and (not a.store or Path(a.store).name != SRC.name):
        ap.error(f"--merge needs --store <...>/{SRC.name}")
    rows, out = v4_candidates(a.candidates), Path(a.out_root).expanduser()
    train, test, sha = v4_train_rows(rows), v4_test_owners(rows), file_sha(a.candidates)
    path = Path(a.index).expanduser() if a.index else out / "fingerprints.npz"
    cache = os.environ.get("HF_HUB_CACHE")
    raw = Path(a.raw).expanduser() if a.raw else Path(cache).expanduser() / "open-pi-so100-v4" if cache else out / "raw"
    hub = lambda: Local(Path(a.local).expanduser()) if a.local else Hub(raw, a.delete_raw)
    if a.fingerprints:
        return make_index(rows, hub(), out, path, Path(a.stores).expanduser() if a.stores else None)
    if a.sheet is not None:
        done = statuses(out, train)
        print(summary(done, train), flush=True)
        print(f"lists: {write_lists(out, done)}", flush=True)
        return sheet(out, done, a.sheet)
    without = {x.strip().lower() for x in a.without_owners.split(",") if x.strip()}
    index = load_index(path, test, without)
    if a.merge:
        return merge(out, train, test, index, Path(a.store).expanduser(), sha, a.allow_missing)
    mine = (pilot_rows(train, a.pilot) if a.pilot else train)[a.shard_idx::a.num_shards]
    print(f"so100_v4: {len(mine)} sets for job {a.shard_idx} of {a.num_shards}, {len(index):,} fingerprints", flush=True)
    source, failed = hub(), 0
    for r in mine:
        was = read_status(out, r)
        if was is None or was["result"] == "error":
            was = one_set(r, source, out, index, a.max_episodes, a.workers, sha)
        failed += was["result"] == "error"
    if failed:
        raise SystemExit(f"{failed} sets failed by the network: run the same command again")


if __name__ == "__main__":
    main()
