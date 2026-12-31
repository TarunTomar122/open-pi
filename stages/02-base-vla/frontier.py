"""Two training options for a stage-2b run v2, both off by default (V2.md, section 5t). They stand here and not in the loaders or v2.py, so that the mix
cache's name (mix_cache.CODE) stays.

  --offline-recap-frac 0.3   the quality token says which demonstrations were quick for their task (labels, Tagged, conditioned)
  --grasp-event-weight 0.1   the future rows also say where the arm will be when its gripper next opens or closes (event_target, GraspHead)

Both are worked out from the tables that the loader holds in memory anyway (episode lengths, tasks, outcomes, recorded actions). Nothing is packed,
cached or encoded again, no draw changes, and every other random number of the run stays where it was."""
from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OFF = dict(offline_recap_frac=0.0, offline_recap_drop=0.3, offline_recap_min_eps=5, grasp_event_weight=0.0, grasp_event_horizon=3.0)
RECAP = ("offline_recap_frac", "offline_recap_drop", "offline_recap_min_eps")
GOOD, NONE, REST = 1, 0, -1          # the quality token's number: a quick success; no label (behaviour cloning, as every sample has without the flag); any other
DROP_STREAM = 107                    # which labels are left out: a random stream of its own
WIDE = 30.0                          # a target further than this many normalised units is cut there
SHUT, OPEN = 0.4, 0.6                # a gripper that was open has closed below the first, one that was shut has opened above the second (0 ... 1, 1 open)
GRASP_KEYS = ("grasp_sum", "grasp_zero_sum", "grasp_used")
RECAP_KEYS = ("recap_good", "recap_rest", "recap_dropped", "recap_none")


# ---------- train.py's arguments ----------
def add_arguments(ap):
    g = ap.add_argument_group("quick demonstrations and the next grasp (stage 2b, run v2; frontier.py, V2.md section 5t)")
    g.add_argument("--offline-recap-frac", type=float, default=OFF["offline_recap_frac"],
                   help="above 0 (try 0.3): of each task's successful demonstrations of one source, this share, the quickest, trains with the quality token at 1, the "
                        "others and every failure with it at -1. Serve with sim_server.py --quality 1. Needs the token of --quality 1, off on its own all run. 0 (default): off")
    g.add_argument("--offline-recap-drop", type=float, default=OFF["offline_recap_drop"],
                   help="with --offline-recap-frac: the share of the labelled samples that train without their label, at 0, so that serving without --quality still works")
    g.add_argument("--offline-recap-min-eps", type=int, default=OFF["offline_recap_min_eps"],
                   help="with --offline-recap-frac: a task with fewer successful demonstrations gives them no label")
    g.add_argument("--grasp-event-weight", type=float, default=OFF["grasp_event_weight"],
                   help="above 0 (try 0.1): a small head on the future rows (--jepa-future 1) predicts how far the arm still moves until its gripper next opens or closes, "
                        "in the units of its actions; the weight of that loss against the action loss. Training only: the robot never runs the head. 0 (default): off")
    g.add_argument("--grasp-event-horizon", type=float, default=OFF["grasp_event_horizon"],
                   help="with --grasp-event-weight: how many seconds ahead the change of the gripper may lie (3: 15 steps at 5 Hz, past the 8 of the chunk)")


def settle_arguments(a, error):
    """The checks of the flags above, after all the other settings are known."""
    if not 0 <= a.offline_recap_frac < 1:                       # nan too
        error(f"--offline-recap-frac {a.offline_recap_frac}: 0 (off) to below 1")
    if not 0 <= a.offline_recap_drop < 1:
        error(f"--offline-recap-drop {a.offline_recap_drop}: a share, 0 to below 1")
    if a.offline_recap_min_eps < 2:
        error("--offline-recap-min-eps: 2 or more, one demonstration is quick next to none")
    if not (math.isfinite(a.grasp_event_weight) and a.grasp_event_weight >= 0):
        error(f"--grasp-event-weight {a.grasp_event_weight}: 0 or more")
    if not (math.isfinite(a.grasp_event_horizon) and a.grasp_event_horizon > 0):
        error(f"--grasp-event-horizon {a.grasp_event_horizon}: seconds, above 0")
    for flag, on in (("--offline-recap-frac", a.offline_recap_frac), ("--grasp-event-weight", a.grasp_event_weight)):
        if on and a.stage != "2b":
            error(f"{flag} belongs to stage 2b")
        if on and a.practice_root:
            error(f"{flag} with --practice-root is not built")
    if a.offline_recap_frac:
        if not a.quality:
            error("--offline-recap-frac needs the quality token: a run v2 with --quality 1")
        if a.quality_start < (a.steps or 5000) or a.fail_policy == "low_q":
            error("--offline-recap-frac sets the quality token itself: --quality-start at or past --steps, and no --fail-policy low_q")
    if a.grasp_event_weight:
        if not a.jepa_future:
            error("--grasp-event-weight needs --jepa-future 1: the head reads its rows, which see no action")
        if a.jepa_bidir == 1 or a.jepa_clean_action == 1:
            error("--grasp-event-weight with --jepa-bidir 1 or --jepa-clean-action 1: every sample's rows read the actions, so none is left to learn from")


def check_resume(a, was: dict) -> list[str]:
    """What a resume changes; a checkpoint without the settings had them off."""
    old = {k: OFF[k] if was.get(k) is None else was[k] for k in OFF}
    differ = lambda ks: [f"{k}={old[k]:g}, not {getattr(a, k):g}" for k in ks if old[k] != getattr(a, k)]
    out = []
    for switch, ks in (("offline_recap_frac", RECAP), ("grasp_event_weight", ("grasp_event_weight", "grasp_event_horizon"))):
        both = old[switch] and getattr(a, switch)
        out += differ(ks if both else (switch,))
    return out


def on(a) -> bool:
    return bool(a.offline_recap_frac or a.grasp_event_weight)


# ---------- The loader's tables ----------
def frames_of(src):
    """The object with the episode tables under one source of the mix (V2Source, ReasonView, ThinnedBridge, BridgeV2Source), and the source that owns it."""
    f = src.f
    while hasattr(src, "base"):
        src = src.base
    return f, src


def rows_of(src):
    """Its samples' frame rows, or None: sample k is row k."""
    rows = getattr(src, "frame_rows", None)
    return getattr(src, "rows", None) if rows is None else rows


def sets_of(src):
    """[(name, source, share of the robot draws, a weight per sample or None)] of a mix, or of a source on its own."""
    if hasattr(src, "locate"):
        return [(n, s, src.share[n], src.row_weights.get(n)) for n, s in zip(src.names, src.sets)]
    return [("bridge", src, 1.0, None)]


def trains_policy(f) -> bool:
    """Robot demonstrations: not human video, tracked hands or a source for the value expert alone."""
    return not any(getattr(f, k, False) for k in ("video_only", "human_pose", "value_only")) and getattr(f, "role", "bc") == "bc"


# ---------- --offline-recap-frac: which demonstrations were quick ----------
def episodes_of(src) -> dict:
    """{episode: (task, seconds, won, whether it may be ranked)} of one source's train episodes."""
    f, owner = frames_of(src)
    if hasattr(f, "ep_len"):                 # v2_frames.V2Frames
        ranked = trains_policy(f)
        return {e: (f.task[e], (L - 1) / f.fps[e], bool(f.success.get(e, True)), ranked) for e, L in f.ep_len.items()}
    starts = np.flatnonzero(np.r_[True, f.ep[1:] != f.ep[:-1]])          # Bridge. unrated there: demonstrations that end before their task is done
    return {e: (owner.ep_task[e], (L - 1) / float(owner.fps), owner._success(e), e not in owner.unrated and e not in owner.outcomes)
            for e, L in zip(f.ep[starts].astype(int).tolist(), f.row_len[starts].astype(int).tolist())}


def quick(seconds: dict, frac: float) -> set:
    """The quickest frac of these episodes, at least one. Those as long as the first one left out are left out too: a tie says nothing."""
    k = max(1, math.floor(frac * len(seconds) + 1e-9))
    limit = sorted(seconds.values())[k]
    return {e for e, s in seconds.items() if s < limit}


def label_episodes(eps: dict, frac: float, min_eps: int) -> tuple[dict, dict]:
    """({episode: GOOD, NONE or REST}, counts) for one source: see V2.md, section 5t. eps: episodes_of()."""
    tasks: dict = {}
    for e, (task, seconds, won, ranked) in eps.items():
        if won and ranked and task:
            tasks.setdefault(task, {})[e] = seconds
    out = {e: NONE for e in eps}
    big = {t: s for t, s in tasks.items() if len(s) >= min_eps}
    for s in big.values():
        best = quick(s, frac)
        out.update({e: GOOD if e in best else REST for e in s})
    for e, (_, _, won, ranked) in eps.items():
        if not won:
            out[e] = REST
    return out, dict(tasks=len(big), small=len(tasks) - len(big), episodes=sum(map(len, big.values())), failures=sum(not x[2] for x in eps.values()))


class Labels:
    """The quality number of every episode of a mix, by set."""

    def __init__(self, src, frac, min_eps):
        self.of, self.lines, made = [], [], {}
        total = dict(tasks=0, small=0, episodes=0, failures=0)
        draws = {GOOD: 0.0, NONE: 0.0, REST: 0.0}
        for name, s, share, weight in sets_of(src):
            f, owner = frames_of(s)
            if id(f) not in made:
                eps = episodes_of(s)
                if getattr(f, "video_only", False) or getattr(f, "human_pose", False):          # nobody drove these: no label, whatever a store says
                    eps = {}
                by, n = label_episodes(eps, frac, min_eps)
                table = np.zeros(int(f.ep.max()) + 1, np.int8)
                table[list(by)] = list(by.values()) if by else []
                made[id(f)] = table
                total = {k: total[k] + n[k] for k in total}
                if n["tasks"] or n["failures"]:
                    good = sum(v == GOOD for v in by.values())
                    self.lines.append(f"  {name}: {n['tasks']} tasks, {good} quick of {n['episodes']} demonstrations" + (f", {n['failures']} failures" if n["failures"] else ""))
            table = made[id(f)]
            self.of.append(table)
            rows = rows_of(s)
            lab = table[f.ep if rows is None else np.asarray(f.ep)[rows]]
            w = None if weight is None else np.asarray(weight, np.float64)
            for v in draws:
                hit = lab == v
                draws[v] += share * float(hit.mean() if w is None else w[hit].sum() / w.sum())
        self.total, self.draws = total, draws

    def report(self, frac, drop, min_eps) -> str:
        t, d = self.total, self.draws
        kept = 1 - drop
        return (f"offline RECAP: {t['tasks']:,} tasks with {min_eps} or more successful demonstrations, the quickest {frac:.0%} of each at quality 1, the others and "
                f"{t['failures']:,} failures at -1; {t['small']:,} smaller tasks without a label\n  of the robot draws: {d[GOOD] * kept:.1%} positive, {d[REST] * kept:.1%} "
                f"non-positive, {(d[GOOD] + d[REST]) * drop:.1%} dropped, {d[NONE]:.1%} never had a label\n" + "\n".join(self.lines))


def dropped(seed, draw, drop) -> bool:
    """Whether this draw trains without its label."""
    return drop > 0 and np.random.default_rng((int(seed), DROP_STREAM, int(draw))).random() < drop


@contextmanager
def conditioned(vla, b):
    """Inside, the quality token of the batch b holds its labels (b["recap_q"], [B]) where v2.Trainer puts zeros. The trainer thinks of a run whose token is off, so it
    runs the LM once and first, and --two-backward, --sort-buckets and the advantages are as without the labels. A batch without labels: nothing happens."""
    if "recap_q" not in b:
        yield
        return
    v2, q = vla.v2, b["recap_q"].float()
    plain = v2.quality_embed

    def embed(zeros):
        if len(zeros) != len(q):
            raise RuntimeError(f"--offline-recap-frac: {len(q)} labels for {len(zeros)} samples")
        return plain(q)
    v2.quality_embed = embed
    try:
        yield
    finally:
        del v2.quality_embed


# ---------- --grasp-event-weight: the next change of the gripper ----------
def next_event(g, most) -> int | None:
    """The first row j, 1 <= j <= most, at which the gripper g (0 shut ... 1 open, one number a row from now on) is no longer what it is at row 0."""
    ahead = np.asarray(g[1:most + 1])
    hit = np.flatnonzero(ahead < SHUT if g[0] > 0.5 else ahead > OPEN)
    return int(hit[0]) + 1 if len(hit) else None


def skipped_rows(f) -> dict:
    """{episode: [(a, b), ...]}: the packed rows [a, b) that the store or the filter list marks as not to be trained on (V2Frames._skipped_chunks): mistakes, gaps,
    steps that a person did by hand. The loader starts no chunk there and keeps no list of them."""
    if not hasattr(f, "stored_row") or not trains_policy(f):
        return {}
    import pyarrow.parquet as pq
    p, out = Path(f.dir) / "meta" / "episodes.parquet", {}
    if "skip_rows" in pq.read_schema(p).names:
        t = pq.read_table(p, columns=["episode", "skip_rows"])
        out = {int(e): list(r) for e, r in zip(t["episode"].to_pylist(), t["skip_rows"].to_pylist()) if r}
    if f.opts.filter_dir and "human_done" not in f.opts.filter_ignore:
        from filter_v2 import read_lists
        for e, r in (read_lists(f.opts.filter_dir, f.source) or {}).items():
            if r["skip_rows"]:
                out[int(e)] = out.get(int(e), []) + r["skip_rows"]
    return {e: list(zip(r[::2], r[1::2])) for e, r in out.items() if e in f.ep_len}


def scaled(n, x, state=None, movement=False):
    """x, one row of raw arm numbers, in the units of the normalised actions, not cut at --action-clip. movement: x is itself a movement, so 0 stays 0."""
    n = copy.copy(n)
    n.action_clip = math.inf
    x = np.asarray(x, np.float32)
    act = (lambda y: n.action(y[None])[0]) if state is None else (lambda y: n.action(y[None], state)[0])
    return act(x) - act(np.zeros_like(x)) if movement else act(x)


def event_target(f, i, seconds, fps=None, skips=None):
    """(target [slots], which of them count [slots]) of frame row i, or None. For each arm whose gripper command changes at a row e, at most `seconds` ahead and inside the
    episode: how far the arm still moves until then, over the actions of the rows i ... e - 1, in the units of its normalised actions. A robot that acts in
    movements: their sum. One whose targets count from the state: the last target from row i's state, for an e inside the chunk the very number of the chunk's step
    e - 1. One with absolute targets: that target minus the state, on the scale of the targets. The gripper's own slot and the arms without an event do not count."""
    if not trains_policy(f):
        return None
    ep, r, L = int(f.ep[i]), int(f.frame[i]), int(f.row_len[i])
    bridge = not hasattr(f, "norm_of")
    n = f.norm if bridge else f.norm_of.get(ep)
    most = min(int(math.floor(seconds * (f.fps[ep] if fps is None else fps) + 1e-6)), L - 1 - r)
    if n is None or most < 1:
        return None
    a = f.action[i:i + most + 1]
    width = a.shape[1]
    grips = [6] if bridge else n.grips
    used = np.ones(width, bool) if bridge else np.asarray(f.sample_dim_mask(i), bool)
    out, count = np.zeros(width, np.float32), np.zeros(width, bool)
    for at in grips:
        g = a[:, at]
        if not bridge and n.grip_a == "minmax":
            g = n._unit(g, n.a_lo[at], n.a_hi[at])
            g = 1 - g if n.flip else g
        e = next_event(g, most)
        if e is None:
            continue
        if skips and ep in skips:
            row = f.stored_row[i:i + e + 1]
            if any(((row >= x) & (row < y)).any() for x, y in skips[ep]):
                continue
        slots = [k for k in range(at - 6, at) if used[k]]
        if not bridge and n.rel is not None:
            t = scaled(n, a[e - 1], state=f.state[i])
        elif not bridge and f.info.get("action") == "joint_abs":
            t = scaled(n, a[e - 1] - f.state[i], movement=True)
        else:
            t = scaled(n, a[:e].astype(np.float64).sum(0), movement=True)
        if np.isfinite(t[slots]).all():
            out[slots], count[slots] = np.clip(t[slots], -WIDE, WIDE), True
    return (out, count) if count.any() else None


class GraspHead(nn.Module):
    """From the future rows' states [B, rows, width]: one weighted mean over the rows, with weights of its own, then a small MLP to the action's slots. Its last layer starts
    at zero, so it starts by saying "no movement"."""

    def __init__(self, width, dim):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.look = nn.Linear(width, 1)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dim))
        nn.init.zeros_(self.look.weight)
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.zeros_(self.mlp[2].weight)
        for m in (self.look, self.mlp[0], self.mlp[2]):
            nn.init.zeros_(m.bias)

    def forward(self, rows):
        x = self.norm(rows)
        return self.mlp((x * self.look(x).softmax(1)).sum(1)).float()


def grasp_terms(pred, b) -> dict:
    """grasp_sum: the smooth L1 error (knee at 1) of a prediction [B, dim], averaged over a sample's slots that count and added over the samples of b["grasp_use"].
    grasp_zero_sum: that of the answer 0."""
    import vla as V
    use, m, t = b["grasp_use"].float(), b["grasp_on"].float(), b["grasp_evt"].float()
    mean = lambda x: (F.smooth_l1_loss(x, t, reduction="none") * m).sum(1) / m.sum(1).clamp(min=1) * use
    err = mean(pred)
    V.keep_rows(b, "grasp_evt", err, use)
    return dict(grasp_sum=err.sum(), grasp_zero_sum=mean(torch.zeros_like(t)).sum().detach(), grasp_used=use.sum().detach())


def use_rows(b, step, a):
    """[B] on the CPU: the samples of a robot batch that the grasp loss takes. One with an event, whose policy targets train, and whose rows read no action at this step
    (--jepa-bidir, --jepa-clean-action): those would read the answer."""
    import jepa_future as JF
    use = b["grasp_on"].any(1) & b["action_mask"].bool().any(1)
    if a.jepa_bidir:
        use &= ~JF.bidir_rows(b, step, a.jepa_bidir, a.seed).cpu()
    if a.jepa_clean_action:
        use &= ~JF.clean_rows(dict(b, jepa_open=torch.zeros(len(use), dtype=torch.bool)), step, a.jepa_clean_action, a.jepa_blind_text, a.seed)["jepa_clean"].cpu()
    return use


# ---------- From the source to the batch ----------
class Tagged:
    """A source whose training samples also say what the two options need: recap (GOOD, NONE or REST), and grasp_evt and grasp_on [slots]. It stands right on the loader, below
    so100_aug.Mirror, which turns grasp_evt with the actions."""

    def __init__(self, src, a):
        self.src, self.horizon = src, float(a.grasp_event_horizon) if a.grasp_event_weight else 0.0
        self.sets = [s for _, s, _, _ in sets_of(src)]
        self.labels = Labels(src, a.offline_recap_frac, a.offline_recap_min_eps) if a.offline_recap_frac else None
        self.skips = {}
        if self.horizon:
            for s in self.sets:
                f, _ = frames_of(s)
                if id(f) not in self.skips:
                    self.skips[id(f)] = skipped_rows(f)
            self.skips = [self.skips[id(frames_of(s)[0])] for s in self.sets]

    def __len__(self):
        return len(self.src)

    def place(self, i):
        """(which set, its frame row) of sample i."""
        k, row = self.src.locate(int(i)) if hasattr(self.src, "locate") else (0, int(i))
        rows = rows_of(self.sets[k])
        return k, int(row if rows is None else rows[row])

    def event(self, i):
        k, row = self.place(i)
        f, owner = frames_of(self.sets[k])
        return event_target(f, row, self.horizon, None if hasattr(f, "norm_of") else owner.fps, self.skips[k])

    def get(self, i, draw=None):
        s = self.src.get(i, draw)
        if draw is None:
            return s
        s = dict(s)
        if self.labels is not None:
            k, row = self.place(s["index"])
            s["recap"] = int(self.labels.of[k][int(frames_of(self.sets[k])[0].ep[row])])
        if self.horizon:
            t = self.event(s["index"])
            n = np.shape(s["actions"])[-1]
            s["grasp_evt"], s["grasp_on"] = t if t is not None else (np.zeros(n, np.float32), np.zeros(n, bool))
        return s

    def events(self, n=256, seed=0) -> str:
        """For the start: how often a sample has an event, from n samples of each set."""
        g, by, whole = np.random.default_rng(seed), [], 0.0
        for k, (name, s, share, _) in enumerate(sets_of(self.src)):
            f, owner = frames_of(s)
            if trains_policy(f) and len(s):
                rows = rows_of(s)
                at = g.integers(len(s), size=n)
                got = [event_target(f, int(r), self.horizon, None if hasattr(f, "norm_of") else owner.fps, self.skips[k]) for r in (at if rows is None else np.asarray(rows)[at])]
                x = sum(t is not None for t in got) / n
                whole += share * x
                by.append(f"{name} {x:.0%}")
        return f"next grasp: a gripper opens or closes within {self.horizon:g} s in about {whole:.0%} of the robot draws ({', '.join(by)})"

    def __getattr__(self, name):
        if name == "src":            # not there yet while a worker unpickles it
            raise AttributeError(name)
        return getattr(self.src, name)


class Last:
    """The outermost source: keeps the sample it gave last, whose new entries v2.v2_example does not know and leaves out (Samples)."""

    def __init__(self, src):
        self.src, self.last = src, None

    def __len__(self):
        return len(self.src)

    def get(self, i, draw=None):
        self.last = self.src.get(i, draw)
        return self.last

    def __getattr__(self, name):
        if name == "src":
            raise AttributeError(name)
        return getattr(self.src, name)


class Samples(torch.utils.data.Dataset):
    """The model's samples (v2.V2Samples or train.CountedSamples over a Last), with the label and the event of the loader's sample that each was made from."""

    def __init__(self, data, last, a, dim):
        self.data, self.last, self.dim, self.seed, self.drop = data, last, int(dim), a.seed, float(a.offline_recap_drop)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        ex, raw = self.data[key], self.last.last
        if "recap" in raw:
            q = NONE if ex.get("v_neg") else raw["recap"]          # another task's instruction: the demonstration was not quick at that one
            ex["recap"], ex["recap_drop"] = q, bool(q) and dropped(self.seed, key[1], self.drop)
        if "grasp_evt" in raw:
            n = len(raw["grasp_evt"])
            for k, kind in (("grasp_evt", np.float32), ("grasp_on", bool)):
                ex[k] = np.zeros(self.dim, kind)
                ex[k][:n] = raw[k]
        return ex


class Collate:
    """collate, and the new entries as tensors: recap_q [B] (the label, 0 where it is dropped), recap_drop [B], grasp_evt and grasp_on [B, dim]."""

    def __init__(self, collate):
        self.collate = collate

    def __call__(self, samples):
        out = self.collate(samples)
        if "recap" in samples[0]:
            drop = torch.tensor([s["recap_drop"] for s in samples])
            out.update(recap_q=torch.tensor([float(s["recap"]) for s in samples]) * ~drop, recap_drop=drop)
        if "grasp_evt" in samples[0]:
            out.update({k: torch.from_numpy(np.stack([s[k] for s in samples])) for k in ("grasp_evt", "grasp_on")})
        return out


# ---------- The step and its log ----------
def keys(a) -> tuple:
    """What a step of the run a adds up for the log."""
    return (RECAP_KEYS if a.offline_recap_frac else ()) + (GRASP_KEYS if a.grasp_event_weight else ())


def counts(bs) -> list[float]:
    """RECAP_KEYS of a step's batches on this GPU."""
    q, drop = (torch.cat([b[k] for b in bs]) for k in ("recap_q", "recap_drop"))
    return [float(x.sum()) for x in (q > 0, q < 0, drop, (q == 0) & ~drop)]


def shares(s: dict) -> dict:
    """The log's numbers from sums over keys(); s["robot"]: the robot samples."""
    out, n = {}, max(s["robot"], 1)
    if "recap_good" in s:
        out.update(recap_positive=s["recap_good"] / n, recap_non_positive=s["recap_rest"] / n, recap_dropped=s["recap_dropped"] / n,
                   quality_mean=(s["recap_good"] - s["recap_rest"]) / n)
    if "grasp_used" in s:
        out.update(grasp_evt_frac=s["grasp_used"] / n)
        if s["grasp_used"]:
            out.update(grasp_evt_loss=s["grasp_sum"] / s["grasp_used"], grasp_evt_zero=s["grasp_zero_sum"] / s["grasp_used"])
    return {k: round(float(v), 5) for k, v in out.items()}


def line(x: dict) -> str:
    """Their part of the printed line."""
    out = ""
    if "recap_positive" in x:
        out += f" | quality: {x['recap_positive']:.3f} positive, {x['recap_non_positive']:.3f} not, {x['recap_dropped']:.3f} dropped"
    if "grasp_evt_loss" in x:
        out += f" | next grasp {x['grasp_evt_loss']:.4f} (no movement: {x['grasp_evt_zero']:.4f}) on {x['grasp_evt_frac']:.3f} of the samples"
    return out
