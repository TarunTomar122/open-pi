# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "huggingface_hub==2.8.0", "pyyaml==6.0.3"]
# ///
"""RoboArena's failures (roboarena_fail): policy rollouts on DROID's platform that the evaluator
scored binary_success 0, for the value expert only.

Two rules of the README hold here:
  R1  personal data. A session's metadata.yaml names the evaluator by email address and carries
      free-text feedback, the location and timestamps. It is read into memory and never written to
      disk: on arrival only the instruction, binary and partial success, preference, duration and
      policy name are kept (KEEP_SESSION, KEEP_POLICY), and an instruction with an "@" in it leaves
      its episodes out.
  R2  pickles. Each rollout's NPZ holds a pickled object array (one dict per step). It is read with
      SafeUnpickler, which rebuilds builtin containers, scalars and numpy arrays and refuses any
      other class; plain pickle.load and np.load(allow_pickle=True) are never called on a download.

  uv run stages/06-v2-data/roboarena.py fetch --out $OPI_DATA/raw/v2/roboarena_fail [--workers 2]
      the stripped index (index.jsonl: one row per policy episode), then the NPZ and one exterior
      video (left, else right) of every failure; resumable
Packing: pack_v2.py --source roboarena_fail (list_units and pack_episode below).

A step's dict: cartesian_position (6: x, y, z, roll, pitch, yaw, measured), joint_position (7),
gripper_position (1: 0 = open, 1 = closed), action (8: joint velocity or position and the gripper
command, or 7 for a Cartesian policy; the gripper command is the last number either way). The
conversion is DROID's (convert.droid): the measured pose's change over a model step.
"""
from __future__ import annotations

import io
import json
import os
import pickle
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

KEEP_SESSION = ("language_instruction", "preference")
KEEP_POLICY = ("policy_name", "binary_success", "partial_success", "duration")
CAMERAS = ("video_left", "video_right")          # the exterior views, in order of preference


# ---------- R2: pickles ----------
_ALLOWED = {("builtins", n) for n in ("dict", "list", "tuple", "set", "frozenset", "str", "bytes", "bytearray",
                                       "int", "float", "bool", "complex", "slice")}
_ALLOWED |= {("collections", "OrderedDict"), ("numpy", "ndarray"), ("numpy", "dtype"),
             ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
             ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar")}


class SafeUnpickler(pickle.Unpickler):
    """Builtin containers and scalars, and what numpy needs to rebuild arrays; anything else raises
    pickle.UnpicklingError (README, R2)."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name}")


def safe_loads(data: bytes):
    return SafeUnpickler(io.BytesIO(data)).load()


def load_npz(path_or_bytes) -> dict:
    """An .npz as {name: value}: plain arrays read directly, object arrays through SafeUnpickler."""
    from numpy.lib import format as npf
    z = zipfile.ZipFile(path_or_bytes if not isinstance(path_or_bytes, bytes) else io.BytesIO(path_or_bytes))
    out = {}
    for n in z.namelist():
        f = io.BytesIO(z.read(n))
        version = npf.read_magic(f)
        shape, fortran, dtype = (npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0)(f)
        key = n[:-4] if n.endswith(".npy") else n
        if dtype.hasobject:
            out[key] = SafeUnpickler(f).load()
        else:
            out[key] = np.frombuffer(f.read(), dtype).reshape(shape, order="F" if fortran else "C").copy()
    return out


def steps_of(path) -> dict[str, np.ndarray]:
    """One rollout's per-step dicts as arrays: cartesian (L, 6), gripper (L,), grip_cmd (L,)."""
    d = load_npz(path)
    steps = d["data"]
    if isinstance(steps, np.ndarray):
        steps = list(steps.reshape(-1))
    cart = np.array([np.asarray(s["cartesian_position"], np.float64).reshape(6) for s in steps])
    grip = np.array([float(np.asarray(s["gripper_position"], np.float64).reshape(-1)[0]) for s in steps])
    cmd = np.array([float(np.asarray(s["action"], np.float64).reshape(-1)[-1]) for s in steps])
    return dict(cartesian=cart, gripper=grip, grip_cmd=cmd)


# ---------- R1: metadata ----------
def strip_session(meta: dict) -> dict:
    """The fields we keep of a session's metadata.yaml (R1); everything else is dropped here."""
    out = {k: meta.get(k) for k in KEEP_SESSION}
    pol = meta.get("policies") or {}
    out["policies"] = {str(label): {k: v.get(k) for k in KEEP_POLICY} for label, v in pol.items() if isinstance(v, dict)}
    return out


def has_at(obj) -> bool:
    if isinstance(obj, dict):
        return any(has_at(k) or has_at(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(has_at(v) for v in obj)
    return isinstance(obj, str) and "@" in obj


# ---------- fetch ----------
def _api():
    from huggingface_hub import HfApi
    from sources import read_token
    return HfApi(token=read_token())


def _get_bytes(api, repo: str, revision: str, path: str) -> bytes:
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers, get_session
    url = hf_hub_url(repo, path, repo_type="dataset", revision=revision)
    for attempt in range(6):
        try:
            r = get_session().get(url, headers=build_hf_headers(token=api.token), timeout=60)
            r.raise_for_status()
            return r.content
        except Exception:
            if attempt == 5:
                raise
            time.sleep(10 * (attempt + 1))


def build_index(src, out: Path, workers: int) -> list[dict]:
    """index.jsonl: one row per policy episode with the kept metadata and the files on the Hub."""
    import yaml
    path = out / "index.jsonl"
    if path.exists():
        return [json.loads(x) for x in open(path) if x.strip()]
    api = _api()
    files = {}
    for f in api.list_repo_tree(src.repo, repo_type="dataset", revision=src.revision, recursive=True,
                                path_in_repo="evaluation_sessions"):
        if getattr(f, "size", None) is not None:
            files[f.path] = f.size
    sessions: dict[str, dict] = {}
    for p in files:
        parts = p.split("/")
        if len(parts) == 3 and parts[2] == "metadata.yaml":
            sessions.setdefault(parts[1], {})["meta"] = p
        elif len(parts) == 4:
            label, policy_dir = parts[2].split("_", 1) if "_" in parts[2] else (parts[2], "")
            ep = sessions.setdefault(parts[1], {}).setdefault("eps", {}).setdefault(label, {"dir": parts[2]})
            for kind in ("npz_file", "video_left", "video_right", "video_wrist"):
                if parts[3].endswith(f"_{kind}.npz" if kind == "npz_file" else f"_{kind}.mp4"):
                    ep[kind] = p
                    ep[kind + "_bytes"] = files[p]

    def one(sid):
        meta = yaml.safe_load(_get_bytes(api, src.repo, src.revision, sessions[sid]["meta"]))   # in memory only
        return sid, strip_session(meta or {})

    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for sid, m in pool.map(one, sorted(s for s in sessions if "meta" in sessions[s])):
            for label, pol in m["policies"].items():
                ep = sessions[sid].get("eps", {}).get(label, {})
                rows.append(dict(session=sid, label=label, instruction=m["language_instruction"] or "",
                                 preference=m["preference"], **pol,
                                 **{k: ep.get(k) for k in ("npz_file", "video_left", "video_right", "video_wrist",
                                                           "npz_file_bytes", "video_left_bytes", "video_right_bytes",
                                                           "video_wrist_bytes")}))
    if has_at([{k: v for k, v in r.items() if k not in ("npz_file", "video_left", "video_right", "video_wrist")} for r in rows]):
        bad = sum(1 for r in rows if has_at(r["instruction"]))
        print(f"roboarena: {bad} episodes have an '@' in their instruction; they are left out", flush=True)
        rows = [r for r in rows if not has_at(r["instruction"])]
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, path)
    return rows


def failures(rows: list[dict]) -> list[dict]:
    """Failed episodes with an NPZ and an exterior video, each with the camera chosen."""
    out = []
    for r in rows:
        if r.get("binary_success") not in (0, False) or not r.get("npz_file"):
            continue
        cam = next((c for c in CAMERAS if r.get(c)), None)
        if cam:
            out.append(dict(r, camera=cam))
    return out


def fetch(src, out: Path, workers: int = 2):
    from huggingface_hub import hf_hub_download
    rows = build_index(src, out, workers)
    fails = failures(rows)
    want = [(r["npz_file"], r["npz_file_bytes"]) for r in fails] + [(r[r["camera"]], r[r["camera"] + "_bytes"]) for r in fails]
    todo = [(p, n) for p, n in want if not ((out / p).exists() and (out / p).stat().st_size == n)]
    total = sum(n for _, n in want)
    print(f"roboarena: {len(rows)} policy episodes, {len(fails)} failures with an exterior video; "
          f"{total / 1e9:.1f} GB in {len(want)} files, {len(todo)} to fetch", flush=True)

    def get(item):
        p, n = item
        for attempt in range(6):
            try:
                hf_hub_download(src.repo, p, repo_type="dataset", revision=src.revision, local_dir=out, token=_api().token)
                return 0
            except Exception:
                if attempt == 5:
                    return 1
                time.sleep(15 * (attempt + 1))

    with ThreadPoolExecutor(workers) as pool:
        bad = sum(pool.map(get, todo))
    if bad:
        raise SystemExit(f"roboarena: {bad} files failed; run again to resume")
    missing = [p for p, n in want if not ((out / p).exists() and (out / p).stat().st_size == n)]
    if missing:
        raise SystemExit(f"roboarena: {len(missing)} files missing or of the wrong size; run again")
    (out / ".fetched").write_text(json.dumps(dict(repo=src.repo, revision=src.revision, episodes=len(fails), files=len(want),
                                                  bytes=total, finished=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(f"roboarena: complete, {len(fails)} failures", flush=True)


# ---------- packing ----------
def list_units(src, raw: Path, max_episodes: int | None) -> tuple[list[dict], dict]:
    sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
    from common import normalise_instruction
    root = raw / src.name
    rows = [json.loads(x) for x in open(root / "index.jsonl") if x.strip()]
    fails = failures(rows)
    report = dict(listed=len(rows), failures=len(fails), left_out={})
    units = []
    for r in fails:
        npz = root / r["npz_file"]
        text = normalise_instruction(r["instruction"])
        if not npz.exists() or not (root / r[r["camera"]]).exists():
            report["left_out"]["not_downloaded"] = report["left_out"].get("not_downloaded", 0) + 1
            continue
        if not text:
            report["left_out"]["no_instruction"] = report["left_out"].get("no_instruction", 0) + 1
            continue
        try:
            n = len(steps_of(npz)["cartesian"])
        except Exception:
            report["left_out"]["bad_npz"] = report["left_out"].get("bad_npz", 0) + 1
            continue
        if n < 2:
            report["left_out"]["too_short"] = report["left_out"].get("too_short", 0) + 1
            continue
        units.append(dict(set="", root=str(root), robot="franka_droid", camera=r["camera"],
                          src_episode=len(units), length=n, fps=src.fps, step=src.step, instructions=[text],
                          success=False, npz=r["npz_file"], video=r[r["camera"]],
                          extra=dict(session=r["session"], policy_label=r["label"], policy_name=r["policy_name"] or "",
                                     preference=str(r["preference"] or ""), duration=float(r["duration"] or 0),
                                     binary_success=int(r["binary_success"] or 0),
                                     partial_success=float(r["partial_success"] or 0.0))))
        if max_episodes and len(units) >= max_episodes:
            break
    return units, report


def video_frames(path: Path) -> int:
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        return int(s.frames) if s.frames else sum(1 for _ in c.decode(s))


def pack_episode(src, u) -> dict:
    import convert
    from pack_v2 import encode_frames
    from sources import IMAGE_SIZE
    root = Path(u["root"])
    try:
        st = steps_of(root / u["npz"])
        L, step = u["length"], u["step"]
        state, action = convert.droid(st["cartesian"], st["gripper"], st["grip_cmd"], step)
        frames = convert.grid(L, step)
        imgs = decode_index(root / u["video"], L, frames)
    except Exception as e:
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = encode_frames(imgs)
    return dict(episode=u["episode"], frames=frames, state=state, action=action, jpegs=jpegs, std=std,
                short=int(imgs.short))


class _Frames(list):
    short = 0


def decode_index(path: Path, n_steps: int, keep) -> _Frames:
    """The video's frames by order, matched to the NPZ's steps: frame k of n_frames stands for step
    round(k * n_steps / n_frames) when the counts differ by a little (a recorder that dropped or added
    a frame); a gap of more than 2% raises. Returns the frames of `keep`, resized to 256 x 256."""
    import av
    from lerobot_io import _resize
    from sources import IMAGE_SIZE
    n = video_frames(path)
    if abs(n - n_steps) > max(2, 0.02 * n_steps):
        raise ValueError(f"{path.name}: {n} video frames for {n_steps} steps")
    pick = [min(n - 1, int(round(int(k) * n / n_steps))) for k in keep]
    want = set(pick)
    got = {}
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        for j, fr in enumerate(c.decode(s)):
            if j in want:
                got[j] = _resize(fr.to_ndarray(format="rgb24"), IMAGE_SIZE)
            if j >= max(want):
                break
    if want - set(got):
        raise ValueError(f"{path.name}: frames {sorted(want - set(got))[:5]} not decoded")
    out = _Frames(got[j] for j in pick)
    out.short = int(n != n_steps)
    return out


def main():
    import argparse
    from sources import SOURCES
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["fetch"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--nice", type=int, default=19)
    a = ap.parse_args()
    try:
        os.nice(max(0, a.nice - os.nice(0)))
    except OSError:
        pass
    fetch(SOURCES["roboarena_fail"], Path(a.out).expanduser(), a.workers)


if __name__ == "__main__":
    main()
