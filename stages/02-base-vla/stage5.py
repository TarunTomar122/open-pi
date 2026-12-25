"""Stage 5: practice in the simulator, as filtered imitation (docs/evaluation.md, rules R4 and R8).

tools/sim_practice/rollout.py writes one .npz per practice episode. This file turns them into training
data and mixes that with Bridge. Only three kinds of steps are used, never a failed attempt:
  demo      clean scripted demonstrations that won
  auto      episodes the policy won alone
  takeover  the scripted expert's steps of an episode where it took over from the failing policy and won
each cut 1 second (5 steps) after the success that lasts to the end. The training target is `command`,
the action that was sent, not a relabelled one.

  python stage5.py pack --raw <rollout.py's --out> --out <root>/demos --round 0
  python stage5.py pack --raw <...> --out <root>/round-01 --round 1
  python stage5.py check <root>
train.py --practice-root <root> reads every packed folder in it. Everything here comes from the simulator:
sim_data is true in each info.json, the folders carry a PRIVATE note, and the value-check, held-out and
test tasks and the dev layouts are refused.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from torch.utils.data import Sampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "00-set-the-table" / "data"))
import practice_tasks as P  # noqa: E402
from common import normalise_instruction  # noqa: E402
from loader import FUTURE, delta_chunk  # noqa: E402

AFTER = 5                 # steps kept after the lasting success (1 s at 5 Hz)
SHORTEST = 4              # a shorter piece teaches nothing
KINDS = ("demo", "auto", "takeover")
VERSION = 1
PRIVATE_NOTE = ("Made in the simulator (sim_data): practice episodes with ManiSkill objects, or weights trained on them. "
                "Private storage only: never in the public repository, on the site or in a public Hugging Face repository.\n")


# ---------- Which steps to learn from ----------
def segment(meta: dict, success: np.ndarray, actor: np.ndarray):
    """(kind, first step, last step + 1) of what an episode teaches, or (reason, None, None)."""
    task, n = meta["task"], len(actor)
    if P.REGISTRY.get(task, {}).get("cls") != P.PRACTICE:
        raise ValueError(f"{task} is not a practice task: nothing may be trained on it")
    if int(meta["layout"]) < P.ROLLOUT_START:
        raise ValueError(f"{task} layout {meta['layout']} is a dev or test layout")
    if meta["policy"] not in ("clean", "2b") or meta.get("background") == "test photo":
        raise ValueError(f"{task} {meta['layout']}: a {meta['policy']} episode is not stage-5 data")
    if len(success) != n + 1:
        raise ValueError(f"{task} {meta['layout']}: {len(success)} success flags for {n} steps")
    if not success[-1]:
        return "failed", None, None
    lost = np.flatnonzero(~success)
    end = min(n, int(lost[-1]) + 1 + AFTER)          # success[k] is the state after k steps
    if meta["policy"] == "clean":
        return "demo", 0, end
    ours = np.flatnonzero(actor == 0)
    if len(ours) == n:
        return "auto", 0, end
    start = int(np.flatnonzero(actor == 1)[0])
    if (actor[start:] != 1).any():
        raise ValueError(f"{task} {meta['layout']}: the policy acts again after a takeover")
    return ("takeover", start, end) if end - start >= SHORTEST else ("too short", None, None)


def pack(raw: Path, out: Path, rnd: int) -> dict:
    """The good pieces of rollout.py's episodes as one folder: the JPEG bytes in frames.bin, the rest in index.npz."""
    if (out / "info.json").exists():
        raise SystemExit(f"{out} is packed already")
    files = sorted(f for sub in ("clean", "2b") for f in (raw / sub).glob("*/*.npz"))
    if not files:
        raise SystemExit(f"no episodes under {raw}")
    out.mkdir(parents=True, exist_ok=True)
    eps, seen, why = [], Counter(), Counter()
    cols = {k: [] for k in ("state", "command", "offset", "size")}
    at = 0
    with open(out / "frames.bin", "wb") as blob:
        for f in files:
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            kind, a, b = segment(meta, z["success"], z["actor"])
            seen[meta["task"]] += 1
            why[kind] += 1
            if a is None:
                continue
            ends = np.cumsum(z["jpeg_size"], dtype=np.int64)
            first = int(ends[a] - z["jpeg_size"][a])
            blob.write(z["jpeg"][first:int(ends[b - 1])].tobytes())
            size = z["jpeg_size"][a:b].astype(np.int64)
            cols["offset"].append(at + np.r_[0, np.cumsum(size)[:-1]])
            cols["size"].append(size)
            cols["state"].append(z["state"][a:b])
            cols["command"].append(z["command"][a:b])
            at += int(size.sum())
            eps.append(dict(task=meta["task"], instruction=normalise_instruction(meta["instruction"]), kind=kind, round=rnd,
                            layout=int(meta["layout"]), steps=int(b - a)))
    if not eps:
        raise SystemExit(f"no episode under {raw} was won")
    np.savez(out / "index.npz", length=np.array([e["steps"] for e in eps], np.int32),
             **{k: np.concatenate(v).astype(np.float32 if k in ("state", "command") else np.int64) for k, v in cols.items()})
    (out / "episodes.json").write_text(json.dumps(eps) + "\n")
    (out / "PRIVATE").write_text(PRIVATE_NOTE)
    info = dict(version=VERSION, sim_data=True, round=rnd, episodes_read=len(files), outcomes=dict(why), kept=len(eps),
                steps=int(sum(e["steps"] for e in eps)), kept_by_task=dict(Counter(e["task"] for e in eps)), read_by_task=dict(seen))
    tmp = out / "info.tmp"
    tmp.write_text(json.dumps(info, indent=1) + "\n")
    os.replace(tmp, out / "info.json")                # last: a folder without it is not complete
    return info


# ---------- Training data ----------
class PracticeFrames:
    """The steps of the packed folders under root as samples like BridgeFrames', normalised with Bridge's
    statistics (norm: a loader.Normaliser). Episode numbers are negative, so no Bridge label or latent
    can match them. rounds: the newest rounds to use, None for all (demonstrations always stay)."""

    def __init__(self, root, norm, still_pad=True, chunk_len=8, rounds=None):
        self.norm, self.still_pad, self.chunk_len = norm, still_pad, chunk_len
        dirs = sorted(d for d in Path(root).iterdir() if (d / "info.json").exists())
        infos = [json.loads((d / "info.json").read_text()) for d in dirs]
        played = sorted({i["round"] for i in infos if i["round"] > 0})
        use = {0} | set(played if rounds is None else played[-rounds:] if rounds else [])
        self.dirs = [d for d, i in zip(dirs, infos) if i["round"] in use]
        if not self.dirs or any(not i["sim_data"] or i["version"] != VERSION for i in infos):
            raise SystemExit(f"--practice-root: no packed practice data under {root}")
        self.episodes, parts, length = [], {k: [] for k in ("state", "command", "offset", "size", "file")}, []
        for n, d in enumerate(self.dirs):
            z = np.load(d / "index.npz")
            self.episodes += json.loads((d / "episodes.json").read_text())
            length.append(z["length"])
            for k in ("state", "command", "offset", "size"):
                parts[k].append(z[k])
            parts["file"].append(np.full(len(z["size"]), n, np.int16))
        self.state, self.action, self.offset, self.size, self.file = (np.concatenate(parts[k]) for k in
                                                                      ("state", "command", "offset", "size", "file"))
        length = np.concatenate(length).astype(np.int64)
        start = np.r_[0, np.cumsum(length)[:-1]]
        self.of = np.repeat(np.arange(len(length)), length)              # per row: its episode in self.episodes
        self.row_start, self.row_len = np.repeat(start, length), np.repeat(length, length).astype(np.int32)
        self.frame = (np.arange(len(self.of)) - self.row_start).astype(np.int32)
        self.ep = -1 - self.of
        if len(self.of) != len(self.action) or len(length) != len(self.episodes) or not np.isfinite(self.action).all():
            raise SystemExit(f"the packed practice data under {root} is broken")
        for e in self.episodes:                      # again at training time: rule R4
            if P.REGISTRY.get(e["task"], {}).get("cls") != P.PRACTICE or e["layout"] < P.ROLLOUT_START or e["kind"] not in KINDS:
                raise SystemExit(f"{e['task']} layout {e['layout']} ({e['kind']}) may not be trained on")
        self._fds, self._pid = {}, None

    def __len__(self):
        return len(self.of)

    def image(self, i):
        from PIL import Image
        if self._pid != os.getpid():
            self._fds, self._pid = {}, os.getpid()
        n = int(self.file[i])
        if n not in self._fds:
            self._fds[n] = os.open(self.dirs[n] / "frames.bin", os.O_RDONLY)
        data = os.pread(self._fds[n], int(self.size[i]), int(self.offset[i]))
        return np.array(Image.open(io.BytesIO(data)).convert("RGB"))

    def chunk(self, i):
        """Row i's normalised action chunk, as loader.BridgeFrames makes it."""
        s, L, j = int(self.row_start[i]), int(self.row_len[i]), int(self.frame[i])
        return self.norm.action(delta_chunk(self.action, s, L, j, self.chunk_len, self.still_pad)).astype(np.float32)

    def __getitem__(self, i):
        L, j = int(self.row_len[i]), int(self.frame[i])
        return dict(image=self.image(i), state=self.norm.state7(self.state[i]).astype(np.float32), actions=self.chunk(i),
                    action_mask=np.arange(j, j + self.chunk_len) < L, instruction=self.episodes[self.of[i]]["instruction"],
                    text_row=-1, subtask="", subtask_src="none", future_frames=np.minimum(np.array([j + k for k in FUTURE]), L - 1),
                    episode=int(self.ep[i]), frame=j)

    def weights(self, demos: bool) -> np.ndarray:
        """How often each row of one pool is drawn: a task's share grows with the square root of its steps, so
        a task that is rarely won still counts, but its few episodes are not repeated without end. The tasks of stage 5's
        own families count twice against the first eight, and a takeover's steps twice against a win of the policy alone."""
        demo = np.array([e["kind"] == "demo" for e in self.episodes])[self.of]
        task = np.unique([e["task"] for e in self.episodes], return_inverse=True)[1][self.of]
        w = (demo == demos).astype(np.float64)
        n = np.bincount(task, w)
        w = w / np.sqrt(np.maximum(n[task], 1))
        w *= np.array([(2.0 if e["task"] in P.STAGE5_TASKS else 1.0) * (2.0 if e["kind"] == "takeover" else 1.0) for e in self.episodes])[self.of]
        return w / w.sum() if w.sum() else w

    def summary(self) -> str:
        c, s = Counter(e["kind"] for e in self.episodes), Counter()
        for e in self.episodes:
            s[e["kind"]] += e["steps"]
        return (f"{len(self):,} steps of {len(self.episodes):,} episodes (" + ", ".join(f"{k} {c[k]:,} episodes, {s[k]:,} steps" for k in KINDS if c[k])
                + f") from {', '.join(d.name for d in self.dirs)}; {len({e['task'] for e in self.episodes})} tasks")


class MixedFrames:
    """Bridge's rows, then the practice rows, as one list for batches.RobotSamples."""

    def __init__(self, bridge, practice):
        self.bridge, self.practice, self.n = bridge, practice, len(bridge)

    def __len__(self):
        return self.n + len(self.practice)

    def __getitem__(self, i):
        return self.bridge[i] if i < self.n else self.practice[i - self.n]


class MixedCodes:
    """The FAST codes of the same list: Bridge's precomputed ones, the practice rows' encoded while loading."""

    def __init__(self, codes, practice, fast):
        self.codes, self.practice, self.fast, self.n = codes, practice, fast, len(codes)

    def __len__(self):
        return self.n + len(self.practice)

    def __getitem__(self, i):
        return self.codes[i] if i < self.n else self.fast.encode(self.practice.chunk(i - self.n))


class MixOrder(Sampler):
    """The robot draws of stage 5. Of every 100 draws, in an order of their own, `share` are practice rows and the
    rest follow `bridge(start)`, an endless order of Bridge rows that can start at any draw. A practice draw is a
    demonstration with probability `demos` (always, while there is no round yet). It can start at any draw."""

    def __init__(self, bridge, practice, first_row, share, demos, seed, start=0):
        self.bridge, self.first, self.k, self.seed, self.start = bridge, first_row, int(round(100 * share)), seed, int(start)
        if not 0 < self.k < 100:
            raise SystemExit("--practice-share must lie between 0.01 and 0.99")
        self.cdf = [np.cumsum(practice.weights(d)) for d in (True, False)]
        have = [c[-1] > 0 for c in self.cdf]
        self.demos = float(demos) if all(have) else float(have[0])

    def side(self, b):
        return np.random.default_rng((self.seed, 51, b)).permutation(100) < self.k      # True: a practice draw

    def rows(self, b):
        """The practice rows of block b."""
        rng = np.random.default_rng((self.seed, 52, b))
        which, u = rng.random(self.k) >= self.demos, rng.random(self.k)
        return [self.first + min(int(np.searchsorted(c, x * c[-1], side="right")), len(c) - 1) for c, x in
                ((self.cdf[int(w)], x) for w, x in zip(which, u))]

    def __iter__(self):
        b, at = divmod(self.start, 100)
        done = int(self.side(b)[:at].sum())
        bridge = iter(self.bridge(b * (100 - self.k) + at - done))
        while True:
            rows = self.rows(b)
            for p in self.side(b)[at:]:
                if p:
                    yield rows[done]
                    done += 1
                else:
                    yield int(next(bridge))
            b, at, done = b + 1, 0, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--round", type=int, required=True, help="0: the demonstrations")
    c = sub.add_parser("check")
    c.add_argument("root")
    a = ap.parse_args()
    if a.cmd == "pack":
        print(json.dumps(pack(a.raw, a.out, a.round)))
    else:
        class Same:                       # no statistics needed to look at the data
            action = state7 = staticmethod(lambda x: np.asarray(x, np.float32))
        f = PracticeFrames(a.root, Same)
        for i in np.linspace(0, len(f) - 1, 50).astype(int):
            assert f[int(i)]["image"].shape == (256, 256, 3)
        print(f.summary())


if __name__ == "__main__":
    main()
