"""Stage 5: practice in the simulator, as filtered imitation (docs/evaluation.md, rules R4 and R8).

tools/sim_practice/rollout.py writes one .npz per practice episode. This file turns them into training
data and mixes that with Bridge. Only three kinds of steps are used, never a failed attempt:
  demo      clean scripted demonstrations that won
  auto      episodes the policy won alone
  takeover  the scripted expert's steps of an episode where it took over from the failing policy and won
  guided    direct mode: a win of the policy that was steered until the grasp: its wrist angle (rollout.py --guide-turn)
            or its hand's x and y (--guide-reach). Practice only: never in a dev check or the test
each cut 1 second (5 steps) after the success that lasts to the end. The training target is `command`,
the action that was sent, not a relabelled one.

  python stage5.py pack --raw <rollout.py's --out> --out <root>/demos --round 0
  python stage5.py pack --raw <...> --out <root>/round-01 --round 1
  python stage5.py check <root>
  python stage5.py flags --ckpt FILE            # train.py's flags for a round from this checkpoint (stage5_driver.py)
train.py --practice-root <root> reads every packed folder in it, in a v1 run (MixedFrames, MixOrder) and in a run-v2 one
(PracticeSource, MixedSource, MixPairs), with Bridge alone or the whole v2 loader beside it (V2.md, section 5m). Everything here comes from the simulator:
sim_data is true in each info.json, the folders carry a PRIVATE note, and the value-check, held-out and
test tasks and the dev layouts are refused.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from torch.utils.data import Sampler

HERE = Path(__file__).resolve().parent      # stages/02-base-vla
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "00-set-the-table" / "data"))
import practice_tasks as P  # noqa: E402
sys.path.insert(0, str(HERE.parents[1] / "tools" / "sim_practice"))
import direct_states as D  # noqa: E402  (the direct side run: the test tasks from non-standard start states)
from common import normalise_instruction  # noqa: E402
from loader import FUTURE, delta_chunk  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

DIRECT_LO, DIRECT_HI = 100000, 200000      # rollout.py --direct: practice states only (dev ones start at 200000)
AFTER = 5                 # steps kept after the lasting success (1 s at 5 Hz)
SHORTEST = 4              # a shorter piece teaches nothing
TURN_STREAM = 89          # TurnShare's random stream, apart from v2_frames.TurnDraws' (83)
KINDS = ("demo", "auto", "takeover", "guided")
BIG_TURN = np.deg2rad(45)
EGG_EASY = np.deg2rad(15)     # eggplant starts turned more than this (the +45 side) win far more often: the rest get a pool of their own
VERSION = 1
PRIVATE_NOTE = ("Made in the simulator (sim_data): practice episodes with ManiSkill objects, or weights trained on them. "
                "Private storage only: never in the public repository, on the site or in a public Hugging Face repository.\n")


# ---------- Which steps to learn from ----------
def segment(meta: dict, success: np.ndarray, actor: np.ndarray, keep_tail=()):
    """(kind, first step, last step + 1) of what an episode teaches, or (reason, None, None).
    keep_tail: direct-mode tasks whose wins are kept to the last step instead of 1 s after the lasting success. A win
    is a task condition that holds at the last step, so its tail is the arm doing no harm after the success; stack loses
    14.6% of its test tries to a stack knocked over after success (27 Dec), and a cut win never shows the arm staying clear."""
    task, n = meta["task"], len(actor)
    if meta.get("direct"):
        direct_ok(task, int(meta["layout"]), meta.get("state"))
    elif P.REGISTRY.get(task, {}).get("cls") != P.PRACTICE:
        raise ValueError(f"{task} is not a practice task: nothing may be trained on it")
    if not meta.get("direct") and int(meta["layout"]) < P.ROLLOUT_START:
        raise ValueError(f"{task} layout {meta['layout']} is a dev or test layout")
    if meta["policy"] not in ("clean", "2b") or meta.get("background") == "test photo":
        raise ValueError(f"{task} {meta['layout']}: a {meta['policy']} episode is not stage-5 data")
    if len(success) != n + 1:
        raise ValueError(f"{task} {meta['layout']}: {len(success)} success flags for {n} steps")
    if not success[-1]:
        return "failed", None, None
    lost = np.flatnonzero(~success)
    end = min(n, int(lost[-1]) + 1 + AFTER)          # success[k] is the state after k steps
    if meta.get("direct") and task in keep_tail:
        end = n
    if meta["policy"] == "clean":
        return "demo", 0, end
    ours = np.flatnonzero(actor == 0)
    if len(ours) == n:
        return "guided" if meta.get("guided") else "auto", 0, end
    start = int(np.flatnonzero(actor == 1)[0])
    if (actor[start:] != 1).any():
        raise ValueError(f"{task} {meta['layout']}: the policy acts again after a takeover")
    return ("takeover", start, end) if end - start >= SHORTEST else ("too short", None, None)


def wrist_turn(state: np.ndarray, command: np.ndarray) -> float:
    """How far (radians) the wrist had turned from the start when the longest closed-gripper stretch began; 0 without one."""
    shut = np.r_[False, command[:, 6] < 0.5, False]
    a, b = np.flatnonzero(shut[1:] & ~shut[:-1]), np.flatnonzero(~shut[1:] & shut[:-1])
    if not len(a):
        return 0.0
    yaw = np.unwrap(state[:, 5])
    return float(yaw[a[np.argmax(b - a)]] - yaw[0])


def direct_ok(task: str, layout: int, state=None):
    """A direct episode may be trained on: one of the four tasks, a practice layout id, and (when the state is given)
    not near any of the task's 24 standard start states."""
    if task not in D.TASKS or not DIRECT_LO <= layout < DIRECT_HI:
        raise ValueError(f"{task} layout {layout}: not a direct practice episode")
    if state is not None and D.near(np.asarray(state, float)[None], D.test_states(task), task).any():
        raise ValueError(f"{task} layout {layout}: its start state is near a standard test state")


def over_cap(wins: list, cap: int) -> set:
    """Which of a task's guided wins (their numbers, in file order) are left out when at most `cap` may stay: the ones that
    stay are spread evenly over the list. 0 or less: none is left out."""
    if cap <= 0 or len(wins) <= cap:
        return set()
    return set(wins) - {wins[int(i)] for i in np.floor(np.arange(cap) * len(wins) / cap)}


def pack(raw: Path, out: Path, rnd: int, keep_tail=(), guided_cap: int = 0) -> dict:
    """The good pieces of rollout.py's episodes as one folder: the JPEG bytes in frames.bin, the rest in index.npz.
    guided_cap: at most this many guided wins of a task (0: all), so that steered episodes do not crowd out the policy's own."""
    if (out / "info.json").exists():
        raise SystemExit(f"{out} is packed already")
    files = sorted(f for sub in ("clean", "2b") for f in (raw / sub).glob("*/*.npz"))
    if not files:
        raise SystemExit(f"no episodes under {raw}")
    guided = {}
    if guided_cap > 0:
        for n, f in enumerate(files):
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            if meta.get("guided") and not meta.get("skipped") and segment(meta, z["success"], z["actor"], keep_tail)[0] == "guided":
                guided.setdefault(meta["task"], []).append(n)
    left_out = set().union(*(over_cap(w, guided_cap) for w in guided.values()))
    out.mkdir(parents=True, exist_ok=True)
    eps, seen, why = [], Counter(), Counter()
    cols = {k: [] for k in ("state", "command", "offset", "size")}
    at = 0
    with open(out / "frames.bin", "wb") as blob:
        for n, f in enumerate(files):
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            if meta.get("direct") and meta.get("skipped"):      # rollout.py --direct: a bad start, no episode
                seen[meta["task"]] += 1
                why["bad start"] += 1
                continue
            kind, a, b = segment(meta, z["success"], z["actor"], keep_tail)
            if n in left_out:
                kind, a = "guided, over the cap", None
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
                            layout=int(meta["layout"]), steps=int(b - a), **({"direct": True, "turn": round(wrist_turn(z["state"][a:b], z["command"][a:b]), 4), "yaw": round(float(meta["state"][4]), 4)}
                                                     if meta.get("direct") else {})))
    if not eps:
        raise SystemExit(f"no episode under {raw} was won")
    np.savez(out / "index.npz", length=np.array([e["steps"] for e in eps], np.int32),
             **{k: np.concatenate(v).astype(np.float32 if k in ("state", "command") else np.int64) for k, v in cols.items()})
    (out / "episodes.json").write_text(json.dumps(eps) + "\n")
    (out / "PRIVATE").write_text(PRIVATE_NOTE)
    info = dict(version=VERSION, sim_data=True, round=rnd, keep_tail=list(keep_tail), guided_cap=int(guided_cap), episodes_read=len(files), outcomes=dict(why), kept=len(eps),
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

    def __init__(self, root, norm, chunk_len=8, rounds=None, future=FUTURE):
        self.norm, self.chunk_len, self.future = norm, chunk_len, tuple(future)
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
        self.episode_instruction = {-1 - n: e["instruction"] for n, e in enumerate(self.episodes)}
        if len(self.of) != len(self.action) or len(length) != len(self.episodes) or not np.isfinite(self.action).all():
            raise SystemExit(f"the packed practice data under {root} is broken")
        for e in self.episodes:                      # again at training time: rule R4 (direct episodes: their own rule)
            if e.get("direct"):
                try:
                    direct_ok(e["task"], e["layout"])
                except ValueError as err:
                    raise SystemExit(str(err))
                if e["kind"] not in ("auto", "guided"):
                    raise SystemExit(f"{e['task']} layout {e['layout']} ({e['kind']}): a direct episode is the policy's own win, guided or not")
            elif P.REGISTRY.get(e["task"], {}).get("cls") != P.PRACTICE or e["layout"] < P.ROLLOUT_START or e["kind"] not in KINDS:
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
        return self.norm.action(delta_chunk(self.action, s, L, j, self.chunk_len)).astype(np.float32)

    def __getitem__(self, i):
        L, j = int(self.row_len[i]), int(self.frame[i])
        return dict(image=self.image(i), state=self.norm.state7(self.state[i]).astype(np.float32), actions=self.chunk(i),
                    action_mask=np.arange(j, j + self.chunk_len) < L, instruction=self.episodes[self.of[i]]["instruction"],
                    text_row=-1, subtask="", subtask_src="none", future_frames=np.minimum(np.array([j + k for k in self.future]), L - 1),
                    episode=int(self.ep[i]), frame=j)

    def weights(self, demos: bool) -> np.ndarray:
        """How often each row of one pool is drawn: a task's share grows with the square root of its steps, so
        a task that is rarely won still counts, but its few episodes are not repeated without end. The tasks of stage 5's
        own families count twice against the first eight, and a takeover's steps twice against a win of the policy alone.
        Direct mode: a task's wins with a wrist turn above 45 degrees are a pool of their own, or the easy starts drown them."""
        demo = np.array([e["kind"] == "demo" for e in self.episodes])[self.of]
        task = np.unique([e["task"] + ("|turn" if abs(e.get("turn", 0.0)) > BIG_TURN else "")
                          + ("|hard" if e["task"] == "widowx_put_eggplant_in_basket" and e.get("yaw", 1.0) < EGG_EASY else "")
                          for e in self.episodes], return_inverse=True)[1][self.of]
        w = (demo == demos).astype(np.float64)
        n = np.bincount(task, w)
        w = w / np.sqrt(np.maximum(n[task], 1))
        w *= np.array([(2.0 if e["task"] in P.STAGE5_TASKS else 1.0) * (2.0 if e["kind"] == "takeover" else 1.0) for e in self.episodes])[self.of]
        return w / w.sum() if w.sum() else w

    def contents(self) -> str:
        """A hash of what the draws come from (no path, no file time), for a resume."""
        h = hashlib.sha256()
        for x in (self.offset, self.size, self.file, self.row_start, self.state, self.action):
            h.update(np.ascontiguousarray(x).data)
        h.update(json.dumps([[e["task"], e["kind"], e["instruction"]] for e in self.episodes]).encode())
        return h.hexdigest()[:16]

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


class PracticeDraws:
    """Which draws of a run are practice, and of which row. Of every 100 units (a draw, or with each=2 a pair of draws), in an
    order of their own, `share` are practice. A practice row is a demonstration with probability `demos` (always, while there
    is no round yet). All of it follows from the seed and the block's number."""

    def __init__(self, practice, first_row, share, demos, seed, each=1):
        self.first, self.k, self.seed, self.each = first_row, int(round(100 * share)), seed, each
        if not 0 < self.k < 100:
            raise SystemExit("--practice-share must lie between 0.01 and 0.99")
        self.cdf = [np.cumsum(practice.weights(d)) for d in (True, False)]
        have = [c[-1] > 0 for c in self.cdf]
        self.demos = float(demos) if all(have) else float(have[0])

    def side(self, b):
        return np.random.default_rng((self.seed, 51, b)).permutation(100) < self.k      # True: a practice unit

    def rows(self, b):
        """The practice rows of block b."""
        rng, n = np.random.default_rng((self.seed, 52, b)), self.k * self.each
        which, u = rng.random(n) >= self.demos, rng.random(n)
        return [self.first + min(int(np.searchsorted(c, x * c[-1], side="right")), len(c) - 1) for c, x in
                ((self.cdf[int(w)], x) for w, x in zip(which, u))]


class MixOrder(PracticeDraws, Sampler):
    """The robot draws of stage 5 in a v1 run: `share` of them practice rows, the rest follow `bridge(start)`, an endless order
    of Bridge rows that can start at any draw. It can start at any draw."""

    def __init__(self, bridge, practice, first_row, share, demos, seed, start=0):
        super().__init__(practice, first_row, share, demos, seed)
        self.bridge, self.start = bridge, int(start)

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


class MixPairs(PracticeDraws, Sampler):
    """The robot draws of stage 5 in a run-v2 run, as v2.PairedNumbered gives them: (index, draw number) in pairs. `share` of the
    pairs are two practice rows drawn apart; the rest are the pairs of `robot(start)`, a PairedNumbered that starts at draw
    `start`, whole, so every TD pair stays one. The draw numbers count all draws. It can start at any draw, also inside a pair,
    so batches.RankSlice and SortBuckets cut it as they cut the plain stream."""

    def __init__(self, robot, practice, first_row, share, demos, seed, start=0):
        super().__init__(practice, first_row, share, demos, seed, each=2)
        self.robot, self.start = robot, int(start)

    def __iter__(self):
        m, odd = divmod(self.start, 2)
        b, at = divmod(m, 100)
        done = int(self.side(b)[:at].sum())
        robot = iter(self.robot(2 * (b * (100 - self.k) + at - done)))
        while True:
            rows = self.rows(b)
            for p in self.side(b)[at:]:
                if p:
                    pair = rows[2 * done:2 * done + 2]
                    done += 1
                else:
                    pair = [int(next(robot)[0]), int(next(robot)[0])]
                for h in range(odd, 2):
                    yield pair[h], 2 * m + h
                m, odd = m + 1, 0
            b, at, done = b + 1, 0, 0


# ---------- Large wrist turns (train.py --turn-share) ----------
def turned_rows(f, degrees: float = 45.0) -> np.ndarray:
    """Per row of a loader.BridgeFrames: is it in an episode whose wrist (yaw) is turned by more than `degrees`, against the
    first frame, when the gripper first closes?"""
    out = np.zeros(len(f.ep), bool)
    for s in np.unique(f.row_start):
        e = s + f.row_len[s]
        shut = np.flatnonzero(f.action[s:e, 6] < 0.5)
        if len(shut):
            d = f.state[s + shut[0], 5] - f.state[s, 5]
            out[s:e] = abs((d + np.pi) % (2 * np.pi) - np.pi) > np.deg2rad(degrees)
    return out


NO_TURNS = "--turn-share needs Bridge episodes with a large wrist turn and others without, and a share between 0.01 and 0.99"


class TurnOrder(Sampler):
    """The Bridge draws of a v1 run with --turn-share: of every 100 draws, in an order of their own, `share` come from the rows
    of `turns` and the rest from the other rows. order(rows, seed, start): an endless order in which every row comes once a
    pass (stage 1's ResumableOrder). It can start at any draw."""

    def __init__(self, order, turns, share, seed, start=0):
        turns = np.asarray(turns, bool)
        self.pools, self.k = (np.flatnonzero(turns), np.flatnonzero(~turns)), int(round(100 * share))
        if not len(self.pools[0]) or not len(self.pools[1]) or not 0 < self.k < 100:
            raise SystemExit(NO_TURNS)
        self.order, self.seed, self.start = order, seed, int(start)

    def __iter__(self):
        b, at = divmod(self.start, 100)
        side = lambda b: np.random.default_rng((self.seed, 31, b)).permutation(100) < self.k      # True: a turn
        head = side(b)[:at]
        its = [iter(self.order(p, self.seed + 17 * n, b * m + h)) for n, (p, m, h) in enumerate(
            ((self.pools[0], self.k, int(head.sum())), (self.pools[1], 100 - self.k, int((~head).sum()))))]
        while True:
            for t in side(b)[at:]:
                yield next(its[0] if t else its[1])
            b, at = b + 1, 0


class TurnShare:
    """--turn-share in a run-v2 run: v2.PairedNumbered's `turn`, (index, draw number) -> the index to draw instead. Bridge's draws
    come from episodes with a large wrist turn (turned_rows) with probability `share`: where the data alone gives less, a draw
    is replaced by a random row of such an episode as often as that takes; where it gives more, by a row of the others. Only
    Bridge (and its reasoning view) is touched, and every source keeps its share of the draws. A TD partner is of the same
    episode, so it counts alike. The choice follows from the seed and the draw number. src: a v2.BridgeV2Source or a V2Mix."""

    def __init__(self, src, share, seed):
        self.src, self.seed, self.parts = src, int(seed), {}
        if not 0.005 <= share <= 0.995:
            raise SystemExit(NO_TURNS)
        if hasattr(src, "locate"):
            from v2_frames import REASON_SUFFIX, frame_rows_of
            sets = {k: (s, frame_rows_of(s, np.arange(len(s))), src.row_weights.get(n)) for k, (n, s) in
                    enumerate(zip(src.names, src.sets)) if n.removesuffix(REASON_SUFFIX) == "bridge"}
        else:
            sets = {0: (src, np.arange(len(src)), None)}
        self.lines = []
        for k, (s, rows, w) in sets.items():
            turn = turned_rows(s.f)[rows]
            w = np.ones(len(rows)) if w is None else np.asarray(w, np.float64)
            have = float(w[turn].sum() / w.sum())
            if not 0 < have < 1:
                raise SystemExit(NO_TURNS)
            more = share >= have
            pool = np.flatnonzero(turn if more else ~turn)
            self.parts[k] = ((share - have) / (1 - have) if more else (have - share) / have, pool, np.cumsum(w[pool]))
            self.lines.append(f"{have:.1%} of {src.names[k] if hasattr(src, 'names') else 'bridge'}'s {len(rows):,} rows are in episodes with a "
                              f"wrist turn above 45 degrees; they get {share:.0%} of its draws")
        if not self.parts:
            raise SystemExit("--turn-share: this mix has no Bridge")

    def __call__(self, i: int, draw: int) -> int:
        k = self.src.locate(int(i))[0] if hasattr(self.src, "locate") else 0
        if k not in self.parts:
            return int(i)
        p, pool, c = self.parts[k]
        g = np.random.default_rng((self.seed, TURN_STREAM, int(draw)))
        if g.random() >= p:
            return int(i)
        row = int(pool[min(int(np.searchsorted(c, g.random() * c[-1], side="right")), len(pool) - 1)])
        return len(self.src) + int(self.src.raw[k]) + row if hasattr(self.src, "locate") else row


# ---------- Run v2 ----------
class NoLatents:
    """In the place of the latent cache with --no-video-data: it holds no episode."""

    def __contains__(self, ep):
        return False


def _delegate(self, name):
    if name.startswith("__") or name == "inner":      # while a worker process unpickles it there is no `inner` yet
        raise AttributeError(name)
    return getattr(self.inner, name)


class NowOnly:
    """--no-video-data around a run-v2 source: no video target, and nothing read from the latent cache. With read_now (the
    checkpoint's actions read the clean current-frame latent, --action-latent) every sample brings its current frame alone, for
    the frozen encoder; same_view (--video-augment): as the model's picture shows it, else the stored frame."""

    def __init__(self, inner, read_now: bool, same_view: bool):
        self.inner, self.read_now, self.same_view = inner, bool(read_now), bool(same_view)

    def __getattr__(self, name):
        got = _delegate(self, name)            # a source without a cool-down mix has none here either
        return (lambda: NowOnly(got(), self.read_now, self.same_view)) if name == "cooldown" else got

    def __len__(self):
        return len(self.inner)

    def outline(self, i, draw=None):
        return dict(self.inner.outline(i, draw), frames=int(self.read_now), video=False)

    def get(self, i, draw=None):
        raw = dict(self.inner.get(i, draw))
        frames = raw.pop("video_frames", None)
        for k in ("latents", "video_valid", "has_video", "has_clean"):
            raw.pop(k, None)
        if self.read_now:
            if frames is None:          # Bridge alone
                frames = (raw["image"] if self.same_view else self.inner.image(i))[None]
            raw.update(video_frames=frames[:1], has_video=False)
        return raw


class PracticeSource(W.BridgeV2Source):
    """PracticeFrames as run-v2 raw samples (V2.md, "Interface"), with the WidowX's tag, past frames and FAST codes. Only wins are
    packed, so they give no value data (V would learn that a simulated picture is a success), and no video target (the policy
    is not to learn the simulator's future), but with read_now the current frame, which the actions read (--action-latent).
    video: the run's other samples have video targets, `targets` of them (0 with --no-video-data). same_view: as NowOnly's.
    A packed piece that starts inside an episode (a takeover) has no past frames from before it."""

    def __init__(self, practice, fast=None, augment=None, vit_text=False, targets=0, read_now=False, same_view=False, video=False):
        if hasattr(fast, "manifest") and "widowx" not in fast.manifest.get("robots", {}):
            fast = None
        super().__init__(practice, fast, augment=augment, unrated=set(practice.episode_instruction))
        self.targets, self.read_now, self.same_view, self.vit_text, self.with_video = int(targets), bool(read_now), bool(same_view), bool(vit_text), bool(video)

    def image(self, row):
        return self.f.image(row)

    def partner(self, i):
        return -1

    def outline(self, i, draw=None):
        return dict(super().outline(i, draw), frames=1 + self.targets if self.read_now else 0, video=False)

    def get(self, i, draw=None):
        out = super().get(i, draw)
        out["source"] = "practice"
        if self.read_now or self.with_video:
            out.update(video_valid=np.zeros(self.targets, bool), has_video=False)
        if self.read_now:
            now = out["image"] if self.same_view else self.image(i)
            out["video_frames"] = np.repeat(now[None], 1 + self.targets, 0)
        elif self.with_video:
            out["latents"] = np.zeros((1 + self.targets, V.LAT_C, V.LAT_SIDE, V.LAT_SIDE), np.float16)
        if self.vit_text:                    # the ViT head's null vector, as in a v1 run
            out.update(text_emb=np.zeros(768, np.float32), has_text=False)
        return out


class MixedSource:
    """A run-v2 source and the practice samples behind it: indices from `first` on are practice rows, everything else is the
    source's own (a V2Mix also names rows past its pool, up to `span`). len() stays the source's."""

    def __init__(self, inner, practice):
        self.inner, self.practice, self.first = inner, practice, int(getattr(inner, "span", None) or len(inner))

    __getattr__ = _delegate

    def __len__(self):
        return len(self.inner)

    def get(self, i, draw=None):
        return self.inner.get(i, draw) if i < self.first else dict(self.practice.get(i - self.first, draw), index=int(i))

    def partner(self, i):
        return self.inner.partner(i) if i < self.first else -1

    def outline(self, i, draw=None):
        return self.inner.outline(i, draw) if i < self.first else self.practice.outline(i - self.first, draw)

    def substitute(self, i, g):
        if i >= self.first:
            return self.first + int(g.integers(len(self.practice)))
        return self.inner.substitute(i, g) if hasattr(self.inner, "substitute") else int(g.integers(len(self.inner)))


def video_future(src) -> tuple:
    """The video targets of a run-v2 source, in steps of Bridge's 5 Hz."""
    for s in (src, *getattr(src, "sets", [])):
        got = getattr(getattr(s, "f", None), "future", None)
        if got is not None:
            return tuple(got)
    return FUTURE


# ---------- Starting from another run's weights (train.py --init-weights) ----------
# What shapes the model or a sample, with the value of a checkpoint without the setting.
SAME = dict(lm=None, stage=None, tiny=False, video=False, no_video_context=False, action_adarms=False, history=0, history_tokens=None, value=0,
            value_width=None, value_mlp=None, quality=0, act_dim=V.ACT_DIM, expert_width=None, expert_mlp=None, state_clip=1.0, action_clip=1.0,
            action_scale="range", action_latent=0, wrist=0, vit_head_text=False, pad_mask=0, fast_scale=10.0, latent_stats="bridge",
            jepa_future=0, jepa_tokens=None, jepa_model=None, jepa_look=0, jepa_target_layer=0, jepa_side=0)
ONLY_WITH = dict(jepa_tokens="jepa_future", jepa_model="jepa_future", jepa_look="jepa_future", jepa_target_layer="jepa_future", jepa_side="jepa_future", history_tokens="history", value_width="value", value_mlp="value")
# train.py's settings that a round of a run-v2 checkpoint takes over by name (model_flags). The schedule is not among them.
KEEP = ("history", "history_tokens", "history_dropout", "frame_dropout", "reasoning", "reason_weight", "corrupt_memory", "value", "value_width", "value_mlp",
        "value_step", "value_scale", "fail_penalty", "value_weight", "value_ema", "value_clip", "quality", "act_dim", "pad_mask", "expert_width", "expert_mlp", "state_clip",
        "action_clip", "fast_scale", "wrist", "wrist_dropout", "action_latent", "clean_latent_dropout", "video_shift", "video_mask_ratio",
        "video_clean_actions", "video_blind_text", "video_encoder", "vit_text_dropout", "flow_draws", "tau_strata", "instruction_dropout",
        "action_negatives", "action_noise", "pack", "latent_stats", "reason_denom", "drop_context_text", *W.STAGE5_OLD)


def settings_problems(was: dict, now: dict) -> list:
    """How the settings `was` of a checkpoint differ from this run's `now` in what its weights were trained for."""
    bad = [] if V.projector_of(was) == V.projector_of(now) else [f"projector={V.projector_of(was)}, not {V.projector_of(now)}"]
    if was.get("think_rows"):
        bad.append("think_rows=True, whose rows this code does not have")
    for k, off in SAME.items():
        if k in ONLY_WITH and not now.get(ONLY_WITH[k]):
            continue
        a, b = (off if x.get(k) is None else x[k] for x in (was, now))
        if a != b:
            bad.append(f"{k}={a}, not {b}")
    if now.get("wrist") and was.get("wrist") and W.wrist_layout_problem(was):
        bad.append(W.wrist_layout_problem(was))
    return bad


def load_weights(vla, a) -> str:
    """--init-weights: every weight and buffer of another stage-2b run (final.pt, weights/step<N>.pt or ckpt/latest.pt), then its
    evaluation EMA on top, or with --init-raw the raw weights alone. The optimiser, the step and the draws start afresh."""
    ck = V.read_checkpoint(a.init_weights)
    was = ck["args"]
    if ck.get("half"):
        raise SystemExit(f"--init-weights {a.init_weights}: slim.py's half-precision file is for policy servers, not to train on")
    bad = settings_problems(was, vars(a))
    if bad:
        raise SystemExit("--init-weights was trained with " + "; ".join(bad))
    files = was.get("fast_files")
    if files and a.fast_dir and (Path(a.fast_dir) / "tokenizers.json").exists():
        import fast_record
        here = fast_record.files_hash(Path(a.fast_dir))
        if here != files:
            raise SystemExit("--init-weights was trained with other FAST tokenizer files (" + ", ".join(fast_record.changed_files(files, here)) + ")")
    elif files:
        raise SystemExit(f"--init-weights was trained with the run-v2 FAST tokenizer {was.get('fast_dir')}: give its folder (--fast-dir)")
    filled = V.load_weights(vla, ck["model"])
    which = "its raw weights"
    if not a.init_raw and V.has_eval_ema(ck):
        V.apply_ema(vla, V.ema_weights(ck)[0], filled)
        which = "its evaluation EMA"
    elif not a.init_raw:
        which = "its weights as they were, no EMA"
    if was.get("sim_data"):
        a.sim_data = a.no_publish = True
        import data_quality
        data_quality.settle_sim(a, was)
        if was.get("practice_root") or was.get("practice_weights") or not was.get("sim_sources"):
            a.practice_weights = True                  # from practice episodes, whatever this run draws (data_quality.private_note)
    return f"run {was.get('run_id')} at step {ck['step']:,} ({which}), with a fresh optimiser"


def model_flags(was: dict) -> dict:
    """{"flags": train.py's flags, "env": its environment} with which a run from this checkpoint builds the same model and the
    same samples, 1.7B or 4B, 64 or 256 image tokens. A run-v2 checkpoint is taken up with --recipe pi1 and its settings by
    name, so that nothing of the long run's schedule comes along."""
    flags = ["--lm", was["lm"], "--projector", V.projector_of(was), "--vit-head-text" if was.get("vit_head_text") else "--no-vit-head-text"]
    for k in ("video", "no_video_context", "action_adarms", "history_grad"):
        flags += ["--" + k.replace("_", "-")] if was.get(k) else []
    new = W.settings_from_args(was) is not None
    for k in KEEP if new else ("state_clip", "action_clip", "fast_scale"):
        if was.get(k) is not None:
            flags += ["--" + k.replace("_", "-"), str(int(was[k]) if isinstance(was[k], bool) else was[k])]
    if new and was.get("reasoning") and was.get("reason_split"):
        flags += ["--reason-split", *map(str, was["reason_split"])]
    if new and was.get("video"):
        flags += ["--video-all", str(int(was.get("video_all") or 0)), "--video-augment", str(int(was.get("video_augment") or 0))]
    if new and was.get("quality"):
        flags += ["--quality-start", "750001"]       # q stays 0 through a short round, as through the long run
    return dict(flags=flags, env=dict(OPI_V2_ACTION_SCALE=was.get("action_scale") or "range") if new else {}, v2=new, video=bool(was.get("video")),
                fast_files=was.get("fast_files"), reasoning=bool(was.get("reasoning")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--round", type=int, required=True, help="0: the demonstrations")
    p.add_argument("--keep-tail", nargs="*", default=[], choices=D.TASKS,
                   help="direct mode: keep these tasks' wins to the last step (widowx_stack_cube: the arm stays clear of the stack)")
    p.add_argument("--guided-cap", type=int, default=0,
                   help="direct mode: keep at most this many guided wins of each task, spread evenly over its layouts (0: all)")
    q = sub.add_parser("flags")
    q.add_argument("--ckpt", required=True)
    c = sub.add_parser("check")
    c.add_argument("root")
    a = ap.parse_args()
    if a.cmd == "pack":
        print(json.dumps(pack(a.raw, a.out, a.round, tuple(a.keep_tail), a.guided_cap)))
    elif a.cmd == "flags":
        print(json.dumps(model_flags(V.read_checkpoint(a.ckpt)["args"])))
    else:
        class Same:                       # no statistics needed to look at the data
            action = state7 = staticmethod(lambda x: np.asarray(x, np.float32))
        f = PracticeFrames(a.root, Same)
        for i in np.linspace(0, len(f) - 1, 50).astype(int):
            assert f[int(i)]["image"].shape == (256, 256, 3)
        print(f.summary())


if __name__ == "__main__":
    main()
