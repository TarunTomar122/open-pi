"""Run v2's fixed validation frames (V2.md, section 6b): the same frames at every check, in every run and after every
resume, whatever the run's seed or the robot mix.

The sets, all from the validation split of the v2 loader's mix (v2_frames.V2Mix):
  source   at least 256 frames of every source: flow, FAST, chunk error and value by source
  domain   at least 500 frames of every value domain (real, sim, the paired ones), half wins and half failures where the
           domain has both, 4 frames an episode before any gets more: V's checks (v2.anti_cheat_diagnostics)
  turn     up to 512 chunks in which the wrist turns more than 45 degrees (v2_frames.large_turns), evenly over the sources
           that train the policy: how much of the turn the model makes (turn_share_done). A person may turn a moment later at such a
           frame, so 1 is out of reach; read it with turn_rate against turn_rate_recorded on "source" and "mix", whose frames are random
  reason   64 frames of every labelled source at which the model writes: the reasoning loss
  mix      the frames the run's ordinary validation draws from the mix (--val-samples), written down as well

They are kept as [episode, row as packed] per source in <out>/val-index.json, with a hash. The hash goes into every
checkpoint; a resume reads the file, checks it against the checkpoint's hash and finds each frame again, or stops
(settle). --val-index <file> takes another run's file. The choice depends on SEED and on the stores' rows only, each
source by its own random stream, so a new source changes nobody else's frames.

No model code here: v2.validate does the measuring (evaluate).
"""
from __future__ import annotations

import hashlib
import json
import os
import zlib
from pathlib import Path

import numpy as np

FILE = "val-index.json"
VERSION, SEED = 1, 20261225
SIZES = dict(source=256, domain=500, turn=512, reason=64)
PER_EPISODE = 4                  # domain: frames an episode gives before any episode gives more
REASON = "+reason"               # v2_frames.REASON_SUFFIX


def parse_sizes(text: str) -> dict:
    """"256,500,512,64" -> SIZES' keys in order."""
    v = [int(x) for x in str(text).split(",")]
    if len(v) != len(SIZES) or min(v) < 0:
        raise ValueError(f"{text!r}: give {len(SIZES)} whole numbers, for {', '.join(SIZES)}")
    return dict(zip(SIZES, v))


class Rows:
    """The samples of one source of the mix: for sample k its frame row, episode and row as packed, and by episode the
    outcome; domain is None for a source without value data, unrated are the episodes of another that give none."""

    def __init__(self, src):
        from v2_frames import frame_rows_of
        f = self.f = src.f
        self.frame_rows = frame_rows_of(src, np.arange(len(src)))
        self.ep = np.asarray(f.ep)[self.frame_rows].astype(np.int64)
        stored = getattr(f, "stored_row", None)
        self.row = np.asarray(f.frame if stored is None else stored)[self.frame_rows].astype(np.int64)
        base = getattr(src, "base", src)
        if hasattr(f, "domain"):                      # a packed store
            self.domain = None if f.video_only or f.human_pose else f.domain
            self.unrated, self.won = f.unrated, lambda e: bool(f.success[e])
        else:                                         # Bridge through the model side's BridgeV2Source
            self.domain, self.unrated, self.won = "real", base.unrated, base._success

    def key(self):
        return self.ep << 32 | self.row


def _rng(*what):
    return np.random.default_rng([SEED, *(zlib.crc32(str(w).encode()) for w in what)])


def spread(ep, per: int, g) -> np.ndarray:
    """Every position of ep in a random order in which each episode gives `per` rows, one from each of `per` equal parts of
    its rows, before any gives more."""
    order = np.argsort(ep, kind="stable")
    parts = np.split(order, np.flatnonzero(np.diff(ep[order])) + 1) if len(ep) else []
    first, rest = [], []
    for p in (parts[i] for i in g.permutation(len(parts))):
        pick = np.array([q[g.integers(len(q))] for q in np.array_split(p, per) if len(q)])
        first.append(pick)
        rest.append(np.setdiff1d(p, pick))
    rest = np.concatenate(rest) if rest else np.zeros(0, np.int64)
    return np.concatenate([*first, g.permutation(rest)]).astype(np.int64)


def evenly(have: dict, n: int) -> dict:
    """n shared out over the names as evenly as what each has allows; the odd ones to the first names."""
    out = dict.fromkeys(have, 0)
    while sum(out.values()) < n:
        room = [k for k in have if out[k] < have[k]]
        if not room:
            break
        each, extra = divmod(n - sum(out.values()), len(room))
        for i, k in enumerate(room):
            out[k] += min(each + (i < extra), have[k] - out[k])
    return out


def digest(sets: dict) -> str:
    return hashlib.sha256(json.dumps(sets, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def build(mix, sizes: dict | None = None, deg: float = 45.0, drawn=()) -> dict:
    """The index of a validation mix. drawn: the ordinary validation's sample numbers (set "mix"). "short" names every
    source or domain with fewer frames than asked, and what it has; "outcomes" each domain's frames of won and of lost episodes (the kit of the long
    run stops on a paired domain without one of them). Neither is in the hash."""
    from v2_frames import large_turns
    n = {**SIZES, **(sizes or {})}
    rows = {name: Rows(s) for name, s in zip(mix.names, mix.sets)}
    at = lambda name, k: [[int(rows[name].ep[i]), int(rows[name].row[i])] for i in k]
    sets, short, outcomes = dict(source={}, domain={}, turn={}, reason={}, mix=[]), {}, {}
    plain = [x for x in mix.names if not x.endswith(REASON)]
    for name, r in rows.items():
        what = "source" if name in plain else "reason"
        k = np.arange(len(r.ep))
        if what == "reason":                          # the rows the model writes something at, not the ones that only read
            marks = mix.sets[mix.names.index(name)].index
            k = np.flatnonzero([any(j == fr for fr, _ in marks.get(e, ())) for e, j in zip(r.ep.tolist(), r.row.tolist())])
        sets[what][name] = at(name, k[spread(r.ep[k], 1, _rng(what, name))[: n[what]]])
        if len(sets[what][name]) < n[what]:
            short[f"{what} {name}"] = len(sets[what][name])

    for d in sorted({rows[x].domain for x in plain if rows[x].domain}):
        pools: dict[bool, dict] = {True: {}, False: {}}
        for x in plain:
            r = rows[x]
            if r.domain != d:
                continue
            won = {int(e): r.won(int(e)) for e in np.unique(r.ep)}
            ok, here = np.array([won[int(e)] for e in r.ep], bool), ~np.isin(r.ep, sorted(r.unrated))
            for w in (True, False):
                k = np.flatnonzero(here & (ok == w))
                if len(k):
                    pools[w][x] = k[spread(r.ep[k], PER_EPISODE, _rng("domain", d, x, w))]
        have = {w: sum(map(len, p.values())) for w, p in pools.items()}
        half = evenly(have, n["domain"])              # one outcome with too few frames: the other fills up
        got: dict[str, list] = {}
        for w, p in pools.items():
            for x, m in evenly({x: len(k) for x, k in p.items()}, half[w]).items():
                got.setdefault(x, []).extend(at(x, p[x][:m]))
        sets["domain"][d] = {x: v for x, v in got.items() if v}
        outcomes[d] = [half[True], half[False]]
        if sum(half.values()) < n["domain"]:
            short[f"domain {d}"] = sum(half.values())

    turning = {}
    for x in plain:
        if getattr(rows[x].f, "value_only", False) or getattr(rows[x].f, "role", "bc") == "value":
            continue                                  # their actions are not to be learned and get no policy number: they would only take places
        k = np.flatnonzero(large_turns(rows[x].f, rows[x].frame_rows, deg))
        if len(k):
            turning[x] = k[spread(rows[x].ep[k], 1, _rng("turn", x))]
    sets["turn"] = {x: at(x, turning[x][:m]) for x, m in evenly({x: len(k) for x, k in turning.items()}, n["turn"]).items() if m}
    for i in drawn:
        k, j = mix.locate(int(i))
        sets["mix"].append([mix.names[k], *at(mix.names[k], [j])[0]])
    return dict(version=VERSION, seed=SEED, sizes=n, turn_deg=float(deg), short=short, outcomes=outcomes, sets=sets, hash=digest(sets))


def groups(doc: dict) -> dict[str, list]:
    """{set: [(source, episode, row)]}; a domain's set is "domain <name>"."""
    s = doc["sets"]
    flat = lambda d: [(x, *er) for x, v in d.items() for er in v]
    out = {k: flat(s[k]) for k in ("source", "turn", "reason")}
    out.update({f"domain {d}": flat(v) for d, v in s["domain"].items()})
    out["mix"] = [tuple(x) for x in s["mix"]]
    return out


def resolve(mix, doc: dict) -> dict[str, np.ndarray]:
    """{set: indices for mix.get} (each names its row directly, whatever the mix's shares). ValueError if a frame of the
    index is not in this validation split."""
    order, lost = {}, {}
    for k, (name, s) in enumerate(zip(mix.names, mix.sets)):
        key = Rows(s).key()
        o = np.argsort(key, kind="stable")
        order[name] = (len(mix) + int(mix.raw[k]), key[o], o)
    out = {}
    for what, rows in groups(doc).items():
        idx = np.zeros(len(rows), np.int64)
        for name in {x[0] for x in rows}:
            here = np.array([i for i, x in enumerate(rows) if x[0] == name])
            want = np.array([rows[i][1] << 32 | rows[i][2] for i in here], np.int64)
            if name not in order:
                lost[name] = lost.get(name, 0) + len(here)
                continue
            start, key, o = order[name]
            pos = np.minimum(np.searchsorted(key, want), len(key) - 1)
            bad = int((key[pos] != want).sum())
            if bad:
                lost[name] = lost.get(name, 0) + bad
            idx[here] = start + o[pos]
        out[what] = idx
    if lost:
        raise ValueError("frames of the fixed validation index are not in this validation split: "
                         + ", ".join(f"{k} {v:,}" for k, v in sorted(lost.items())))
    return out


def load(path) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc.get("version") != VERSION or digest(doc["sets"]) != doc.get("hash"):
        raise ValueError(f"{path}: not a fixed validation index of version {VERSION}, or changed since it was written")
    return doc


def save(path, doc: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def settle(mix, path, sizes: dict | None = None, deg: float = 45.0, drawn=(), given=None, resume: bool = False,
           was: str | None = None, refuse=None) -> tuple[dict, dict]:
    """(the run's index, its sample numbers by set). A new run takes `given` or builds the index, and writes it to `path`. A
    resume reads `path` (or `given`, or builds it again if the file is lost) and compares the hash with the checkpoint's
    (`was`; None: a checkpoint from before there was one): refuse(text) on another index."""
    path = Path(path)
    if resume and path.exists():
        doc = load(path)
        if given and load(given)["hash"] != doc["hash"]:
            refuse(f"the fixed validation frames of {path}, not those of {given}")
            doc = load(given)
    else:
        doc = load(given) if given else build(mix, sizes, deg, drawn)
    if was is not None and was != doc["hash"]:
        refuse(f"other fixed validation frames (index {was}, here {doc['hash']})")
    idx = resolve(mix, doc)
    if not (resume and path.exists()) or load(path)["hash"] != doc["hash"]:
        save(path, doc)
    return doc, idx


def describe(doc: dict) -> str:
    s = doc["sets"]
    c = lambda d: sum(map(len, d.values()))
    return (f"fixed validation frames (index {doc['hash']}): {c(s['source']):,} of {len(s['source'])} sources, "
            + ", ".join(f"{c(v):,} of domain {d}" for d, v in s["domain"].items())
            + f", {c(s['turn']):,} wrist turns over {doc['turn_deg']:g} degrees ({', '.join(f'{k} {len(v)}' for k, v in s['turn'].items()) or 'none'})"
            + f", {c(s['reason']):,} reasoning, {len(s['mix']):,} drawn from the mix"
            + (f"\nWARNING fixed validation frames: fewer than asked: {', '.join(f'{k} {v}' for k, v in doc['short'].items())}"
               if doc["short"] else ""))


def evaluate(vla, s, loaders: dict, prompter, device, amp, sample_steps: int = 10, one_lm_pass: bool = False, share=None, turns=None) -> dict:
    """v2.validate on each set. {"source": {source: numbers}, "robot": ..., "domain": {domain: V's checks},
    "turn": numbers with their own "by_source", "reason": numbers, "value": the mean AUROC over the paired domains with its 95%
    range (v2.paired_mean), and each source key's own}. one_lm_pass: as in v2.validate, train.py --pack.
    share: as there too, each loader then over this GPU's own batches. turns: as there (V2Mix.chunk_turns), the wrist turns."""
    import v2 as W
    more = {k: v for k, v in dict(share=share, turns=turns).items() if v is not None}
    run = lambda what, **kw: W.validate(vla, s, loaders[what], [], prompter, device, amp, sample_steps, copycat=False, view_raws=[], one_lm_pass=one_lm_pass,
                                       **more, **kw)
    r5 = lambda d: {k: round(v, 5) if isinstance(v, float) else v for k, v in d.items()}
    out = {}
    for what in loaders:
        if what.startswith("domain "):
            if vla.v2.value is not None:
                got = run(what, value_only=True)
                out.setdefault("domain", {})[what.removeprefix("domain ")] = r5({k: v for k, v in got.items() if k.startswith("value")})
            continue
        got = run(what)
        if what == "source":
            out.update(source=got["per_source"], robot=got["per_robot"],
                       value={k: v for k, v in got.items() if k.startswith("value_auroc_") and not k.startswith("value_auroc_mid")})
        else:
            keys = ("reason", "reason_acc") if what == "reason" else (
                "flow", "fast", "chunk_mse", "still_mse", "arm_mse", "arm_still_mse", "gripper_mse", "gripper_still_mse",
                "turn_share_done", "turn_frames", "turn_rate", "turn_rate_recorded")
            out[what] = dict(r5({k: got[k] for k in keys if k in got}), **({"by_source": got["per_source"]} if what == "turn" else {}))
            if what == "turn":
                out[what]["chunk_rel"] = round(got["chunk_mse"] / max(got["still_mse"], 1e-9), 5)
    mean = W.paired_mean(domain_numbers(out))
    if mean:
        out["value"] = {**out.get("value", {}), **r5(mean)}
    return out


def domain_numbers(got: dict) -> dict:
    """V's checks of all domains in one dict (their names hold the domain), with the mean over the paired ones."""
    return {k: v for x in (*got.get("domain", {}).values(), got.get("value", {})) for k, v in x.items()}
