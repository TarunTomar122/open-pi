"""Training only, all off by default (V2.md, section 5r): which samples a run draws, changed where train.py starts and not in the loaders, so that
the mix cache's name (mix_cache.CODE) stays.

  --so100-owner-power 0.5     the community SO-100/101 sets by the size of their owner to this power (owner_weights)
  --mix-shares bc_z=0         other shares for named robot sources (new_shares)
  --drop-dirty-captions 1     without the captions of dirty_captions.csv (drop_captions)
  --drop-libero-grounding 1   without the questions on LIBERO's pictures (drop_libero), and other shares of the image-text buckets (text_mix)

The mix is made again from the sources that the loader has read (rebuilt): no picture and no table is read a second time. The first two change what
the robot draws are and the others the image-text records, so a resume on other settings is refused twice: by name here (check_resume), and by the
hashes that train.settle_mix and train.settle_text keep. The numbers behind the settings are in the data audits of 30 December."""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAPTIONS = HERE / "dirty_captions.csv"
COMMUNITY = ("so100_v1", "so100_v2", "so100_v3", "so100_v4")          # the sets that people recorded at home, each source with many owners
OWNER_CAP = 2.0                                           # the most that a row can count, times its source's average row
OFF = dict(so100_owner_power=1.0, mix_shares="", drop_dirty_captions=0, drop_libero_grounding=0)
PAIRED = ("armnetbench", "armnetbench_fail")              # one balance domain: its successes and failures keep their ratio
# --drop-libero-grounding: LIBERO is 23,026 of the bucket's 196,347 records. At the share of 0.085 the others would come round 23.5 times in the launch's
# 48 million image-text draws, and no bucket may come round more than 22 times (imagetext_loader.MIXES): 22 x 173,321 / 48 million = 0.0794.
LIBERO, LIBERO_MIX, LIBERO_BUCKET, LIBERO_SHARE, MOST_PASSES = "libero", "2b-v2", "robot_grounding", 0.079, 22


def add_arguments(ap):
    g = ap.add_argument_group("which samples are drawn (stage 2b, run v2; data_quality.py, V2.md section 5r)")
    g.add_argument("--so100-owner-power", type=float, default=OFF["so100_owner_power"],
                   help="0 to 1 (try 0.5): an owner with n rows in so100_v1, _v2, _v3 or _v4 gets a share of that source's draws in proportion to n to this "
                        f"power, where no row counts more than {OWNER_CAP:g} times the average. 1 (default): every row alike")
    g.add_argument("--mix-shares", default=OFF["mix_shares"], metavar="SOURCE=SHARE,...",
                   help="shares of all robot draws for some demonstration sources, such as bc_z=0 or fractal=0.077,bc_z=0,droid=0.187; the demonstrations not named "
                        "take or give the difference in proportion. The value pool and human video keep their shares. Empty (default): the approved mix")
    g.add_argument("--drop-dirty-captions", type=int, default=OFF["drop_dirty_captions"], choices=[0, 1],
                   help="1: train without the image captions with adult words (dirty_captions.csv); 0 (default): with them")
    g.add_argument("--drop-libero-grounding", type=int, default=OFF["drop_libero_grounding"], choices=[0, 1],
                   help=f"1: train without the image-text records on LIBERO's simulated scenes, so that LIBERO is unseen when it is scored, and with {LIBERO_BUCKET} at "
                        f"{LIBERO_SHARE:g} of the image-text draws, the other buckets taking the rest in proportion. Needs --mix {LIBERO_MIX}; 0 (default): with them")


# ---------- Simulated demonstrations, and a tokenizer that was fitted before a store came ----------
SIM_NOTE = ("Trained on our own simulated SO-101 demonstrations (sim_data; so101_sim). Before anything from here is shared: look at the licences of the "
            "simulated scene's objects.\n")
SO100_FAMILY = ("so100_v1", "so100_v2", "so100_v3", "armnetbench")


def sim_sources(a) -> list[str]:
    """The simulated demonstration sources (sources.SIM_SOURCES) that a run with the arguments a asks for by $OPI_V2_SOURCES or $OPI_V2_MIX."""
    if a.stage != "2b" or a.v2_data == "bridge":
        return []
    import sys
    where = str(HERE.parent / "06-v2-data")
    if where not in sys.path:
        sys.path.append(where)
    from sources import SIM_SOURCES, requested
    return [n for n in requested() if n in SIM_SOURCES]


def settle_sim(a, was=None):
    """a.sim_data, and a.sim_sources with the names, for a run on simulated demonstrations, or one that goes on from the arguments `was` of such a run.
    Like practice data they make it private: a.no_publish."""
    names = sorted({*sim_sources(a), *getattr(a, "sim_sources", ()), *((was or {}).get("sim_sources") or ())})
    if names:
        a.sim_sources, a.sim_data, a.no_publish = names, True, True


def private_note(a, practice: str) -> str:
    """What the run's PRIVATE file says. practice: stage5's text, for practice data or weights trained on them."""
    own = getattr(a, "sim_sources", None)
    return (practice if a.practice_root or getattr(a, "practice_weights", False) or not own else "") + (SIM_NOTE if own else "")


def fast_later(fitted: dict | None, run: dict) -> list[str]:
    """The sources of a run that its FAST tokenizer was not fitted on and may code all the same: so100_v4 and so101_sim (sources.ON_REQUEST), under the
    relative SO-100 targets with one scale in degrees, when another store of the family is in the fit. Their targets are then the same joints' moves in
    the same degrees, and the gripper from 0 to 1, as the chunks it was fitted on. fast_record.problems still judges every other source, and the settings."""
    from sources import ON_REQUEST
    have = (fitted or {}).get("stats", {})
    scale = run.get("so100_scale")
    if not run.get("so100_relative") or not scale or "," not in str(scale) or not any(s in have for s in SO100_FAMILY):
        return []
    return sorted(s for s in run["stats"] if s in ON_REQUEST and s not in have)


def parse_shares(text) -> dict[str, float]:
    """--mix-shares as {source: share}. A ValueError says what is wrong with it."""
    out: dict[str, float] = {}
    for part in filter(None, (x.strip() for x in (text or "").split(","))):
        name, eq, v = part.partition("=")
        try:
            share = float(v)
        except ValueError:
            share = math.nan
        name = name.strip()
        if not (name and eq and 0 <= share < 1) or name in out:
            raise ValueError(f"--mix-shares {text}: SOURCE=SHARE,... with each source once and shares from 0 to below 1, not {part!r}")
        out[name] = share
    return out


def settle_arguments(a, error):
    if not 0 <= a.so100_owner_power <= 1:          # nan too
        error("--so100-owner-power is 0 (every owner alike, up to the cap) to 1 (off)")
    try:
        shares = parse_shares(a.mix_shares)
    except ValueError as e:
        error(str(e))
    a.mix_shares = ",".join(f"{k}={v:g}" for k, v in sorted(shares.items()))          # one spelling, so that a resume can compare
    for flag, on in (("--so100-owner-power", a.so100_owner_power < 1), ("--mix-shares", shares)):
        if on and (a.stage != "2b" or a.v2_data == "bridge"):
            error(f"{flag} belongs to stage 2b with a v2 loader, which has the mix")
    if a.drop_libero_grounding and (a.stage != "2b" or a.mix != LIBERO_MIX):
        error(f"--drop-libero-grounding belongs to stage 2b with --mix {LIBERO_MIX}, whose shares it knows (this is stage {a.stage} with --mix {a.mix})")


def check_resume(a, was: dict) -> list[str]:
    """What a resume changes; a checkpoint without the settings had them off."""
    old = lambda k: OFF[k] if was.get(k) is None else was[k]
    return [f"{k}={old(k) or 'none'}, not {getattr(a, k) or 'none'}" if k == "mix_shares" else f"{k}={old(k):g}, not {getattr(a, k):g}"
            for k in OFF if old(k) != getattr(a, k)]


# ---------- The robot mix ----------
def new_shares(table: dict[str, float], asked: dict[str, float], fixed) -> dict[str, float]:
    """The mix's table {source: weight} as shares of 1, with the asked ones. What they take or give goes to the demonstration sources not named, in
    proportion to their shares, so all demonstrations together keep theirs. fixed(source): a source of the value pool or of human video, which
    keeps its share and cannot be named; nor can one of PAIRED."""
    bad = [n for n in asked if n in PAIRED or fixed(n)]
    if bad:
        raise ValueError(f"--mix-shares: {', '.join(bad)}: only demonstration sources, and not {' or '.join(PAIRED)}, whose successes and failures are balanced")
    gone = [n for n, v in asked.items() if v > 0 and not table.get(n, 0) > 0]
    if gone:
        raise ValueError(f"--mix-shares: {', '.join(gone)}: not in this run's mix (no store here, or a name nobody knows), so there is nothing to draw")
    tot = sum(table.values())
    w = {n: v / tot for n, v in table.items()}
    rest = [n for n in w if n not in asked and n not in PAIRED and not fixed(n)]
    free = sum(w[n] for n in rest) + sum(w.get(n, 0.0) - v for n, v in asked.items())
    if not rest or not sum(w[n] for n in rest) > 0 or free <= 0:
        raise ValueError(f"--mix-shares: the named shares leave {100 * free:.2f}% of the draws for the other demonstrations")
    k = free / sum(w[n] for n in rest)
    return {n: asked[n] if n in asked else v * k if n in rest else v for n, v in w.items()}


def owner_weights(src, power, labelled=(), cap=OWNER_CAP) -> tuple[np.ndarray, dict]:
    """(one weight for each sample of the source src, their mean 1, what it did). A row counts in proportion to its owner's number of rows to the
    power - 1, at most cap times the average; one of an episode in `labelled`, which the reasoning view draws a second time, at most the average.
    All rows of an episode count alike, so its TD pairs stay whole."""
    import v2_frames as VF
    from sources import _owner
    f = src.f
    ep = f.ep if src.rows is None else f.ep[src.rows]
    eps, at, n = np.unique(ep, return_inverse=True, return_counts=True)
    names, who = np.unique([_owner(f.stats_key[e]) for e in eps.tolist()], return_inverse=True)
    rows = np.bincount(who, n)
    limit = np.full(len(eps), float(cap))
    limit[np.isin(eps, np.asarray(sorted(labelled), eps.dtype))] = 1.0
    w = VF.levelled(rows[who] ** (float(power) - 1.0), limit, n)
    now = np.bincount(who, n * w)
    return w[at], dict(owners=len(names), rows=dict(zip(names.tolist(), rows.tolist())), draws=dict(zip(names.tolist(), now.tolist())), low=float(w.min()), high=float(w.max()))


MADE = frozenset(("names", "sets", "L", "row_weights", "n", "offsets", "share", "first", "subsampled", "raw", "span", "sources", "table", "target", "reason_keep"))


def rebuilt(mix, shares="", power=1.0):
    """(the V2Mix `mix` with other shares and with the owners' weights, the lines to print). The reasoning views are given out again as
    v2_frames.build_mix does it, and everything else that the loader noted on the mix comes along. With both off it is `mix` itself."""
    import v2_frames as VF
    asked = parse_shares(shares)
    if not asked and power >= 1:
        return mix, []
    lines, table, target = [], dict(mix.table), dict(mix.target)
    if any(k.endswith(VF.REASON_SUFFIX) for k in table) and asked:
        raise ValueError("--mix-shares with an $OPI_V2_MIX that names reasoning views: give the shares there")
    if asked:
        table = new_shares(table, asked, lambda n: VF.group_of(n) in (VF.HUMAN, VF.VALUE_POOL))
        for n in (n for n, v in asked.items() if v == 0 and n in target):
            target[n] = 0.0          # left out on purpose, so not "missing"; every other share is still held against the approved mix
    w, keep = dict(table), dict(mix.reason_keep)
    if not any(k.endswith(VF.REASON_SUFFIX) for k in w):
        named = VF.labelled_in(mix.sources)
        w = VF.with_reasoning(w, named)
        keep = VF.reason_keep(table, {s: len(mix.sources[s + VF.REASON_SUFFIX]) for s in named}, sizes={s: len(mix.sources[s]) for s in named})
        w = VF.scale_reasoning(w, keep)
    draws, seen = dict(mix.row_weights), []
    for s in COMMUNITY if power < 1 else ():
        if not w.get(s, 0) > 0 or s not in mix.sources:
            continue
        if s in draws:
            raise ValueError(f"--so100-owner-power with OPI_V2_TASK_TEMP for {s}: both weigh its rows; use one of them")
        view = s + VF.REASON_SUFFIX
        done = np.unique(mix.sources[s].f.ep[mix.sources[view].frame_rows]).tolist() if w.get(view, 0) > 0 else ()
        draws[s], got = owner_weights(mix.sources[s], power, done)
        seen.append((s, got))
    out = VF.V2Mix(mix.sources, w, row_weights=draws)
    out.table, out.target, out.reason_keep = table, target, keep
    for k, v in vars(mix).items():
        if k not in MADE:
            setattr(out, k, v)
    out.draw_options = {**mix.draw_options, **(dict(so100_owner_power=f"{power:g}", so100_owner_cap=f"{OWNER_CAP:g}") if power < 1 else {}),
                        **(dict(mix_shares=shares) if asked else {})}
    share = lambda m, n: 100 * (m.share.get(n, 0.0) + m.share.get(n + VF.REASON_SUFFIX, 0.0))
    if asked:
        lines.append("mix shares (--mix-shares): " + ", ".join(f"{n} {share(mix, n):.2f} -> {share(out, n):.2f}%" for n in table if abs(share(mix, n) - share(out, n)) >= 0.005))
    before, after = {}, {}
    for s, got in seen:
        for name, into in (("rows", before), ("draws", after)):
            for o, v in got[name].items():
                into[o] = into.get(o, 0.0) + out.share[s] * v / sum(got[name].values())
        even = lambda x: VF.spread(list(x.values()))
        passes = VF.view_passes(out.share[s], out.cooldown().share.get(s, 0.0), len(out.sources[s]), **VF.REASON_RUN)
        lines.append(f"owners (--so100-owner-power {power:g}): {s}: {got['owners']} owners count as {even(got['rows']):.0f} -> {even(got['draws']):.0f} equal ones; a row counts "
                     f"{got['low']:.2f} to {got['high']:.2f} times the average, {passes * got['low']:.1f} to {passes * got['high']:.1f} passes over the launch run")
    if len(seen) > 1:
        lines.append(f"owners: {' + '.join(s for s, _ in seen)} together: {len(before)} owners count as {VF.spread(list(before.values())):.0f} -> {VF.spread(list(after.values())):.0f}")
    if power < 1 and not seen:
        lines.append(f"WARNING --so100-owner-power {power:g}: none of {', '.join(COMMUNITY)} is in this mix, so it changes nothing")
    return out, lines


def training_mix(a, src):
    """The training source of a run with the arguments a, which v2.make_source made. Training alone: validation counts every row alike, so that runs compare.
    Whatever lists a run's draws before it (modal/v2_stage_reads.py) has to ask here too."""
    if a.so100_owner_power >= 1 and not a.mix_shares:
        return src
    try:
        src, lines = rebuilt(src, a.mix_shares, a.so100_owner_power)
    except ValueError as e:
        raise SystemExit(str(e))
    print("\n".join(lines), flush=True)
    return src


# ---------- The image-text records ----------
def caption_hash(answers) -> str:
    return hashlib.sha256("\n".join(answers).encode()).hexdigest()[:12]


def read_captions(path=CAPTIONS) -> dict[str, str]:
    """{record id: caption_hash of its text}."""
    with open(path, newline="") as f:
        return {r["id"]: r["text"] for r in csv.DictReader(f)}


def drop_captions(recs, listed=None):
    """(the imagetext_loader.ImageTextRecords without the listed captions, changed in place; how many went). An id whose text is another one than
    the listed text stays, with a warning: the records were numbered again, and the list is no longer about them."""
    import pyarrow as pa
    import pyarrow.compute as pc
    listed = read_captions() if listed is None else listed
    at = np.flatnonzero(pc.is_in(recs.ids, value_set=pa.array(list(listed), recs.ids.type)).to_numpy(zero_copy_only=False))
    bad = [i for i in at.tolist() if caption_hash([t["a"] for t in recs.turns[i].as_py()]) == listed[recs.ids[i].as_py()]]
    if len(bad) < len(at):
        print(f"WARNING {CAPTIONS.name}: {len(at) - len(bad)} of its ids have another text here and stay in training: make the list again", flush=True)
    if bad:
        stay = np.ones(len(recs), bool)
        stay[bad] = False
        keep_records(recs, stay)
    return recs, len(bad)


def keep_records(recs, stay):
    """The records where stay [len(recs)] is True, in their order; recs itself changes."""
    import pyarrow as pa
    recs.ids, recs.turns = (x.filter(pa.array(stay)) for x in (recs.ids, recs.turns))
    for name in ("tar_code", "offset", "size", "source", "group", "task"):
        setattr(recs, name, getattr(recs, name)[stay])


def drop_libero(recs):
    """(the records without LIBERO's, changed in place; how many went)."""
    stay = np.asarray(recs.source != LIBERO, bool)
    n = int((~stay).sum())
    if n:
        keep_records(recs, stay)
    return recs, n


def text_mix(a):
    """The shares of the image-text buckets of a run with the arguments a, as imagetext_loader.mix_weights takes them: MIXES[a.mix], and with
    --drop-libero-grounding 1 LIBERO_BUCKET at LIBERO_SHARE and what it gives up on the other buckets in proportion. Whatever lists a run's image-text draws
    has to ask here (train.py, modal/v2_stage_reads.py, modal/v2_loader_bench.py)."""
    from imagetext_loader import MIXES
    mix = MIXES[a.mix]
    if not getattr(a, "drop_libero_grounding", 0):
        return mix
    k = (1 - LIBERO_SHARE) / (1 - mix[LIBERO_BUCKET])
    return {n: LIBERO_SHARE if n == LIBERO_BUCKET else v * k for n, v in mix.items()}


def text_passes(recs, mix, draws) -> list[str]:
    """Lines for the log: each bucket's share, its records and how often they come round in that many draws; a warning where that is over MOST_PASSES."""
    from imagetext_loader import mix_counts
    got = {n: (c["share"], c["records"], draws * c["share"] / c["records"]) for n, c in mix_counts(recs, mix).items() if c["records"]}
    lines = [f"image-text passes over {draws:,} draws: " + ", ".join(f"{n} {s:.4f} of the draws, {r:,} records, {p:.1f} times" for n, (s, r, p) in got.items())]
    over = [n for n, (_, _, p) in got.items() if p > MOST_PASSES]
    return lines + ([f"WARNING {', '.join(over)}: over the limit of {MOST_PASSES} passes"] if over else [])
