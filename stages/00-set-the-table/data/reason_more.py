"""More reasoning labels for run v2 (25 December 2026): which episodes, and putting them beside the first ones.

Goal: every robot family has reasoning on about 20 to 25% of its draws, and each labelled row comes round about
3 to 12 times over the run (RUN: 750,000 steps of 256). TARGET_ROWS below is what that needs at about 8 passes;
the picks are in random or round-robin order and the sources advance together, so a run that stops early has the
same balance with fewer rows (at 60% of the way it is about 12 passes).

  plan     pick the episodes through the training loader (v2_frames.V2Frames), so that only episodes, rows and
           texts the run really uses are labelled: the quality lists, the SO-100 checks and the "mistake" segments
           apply. Episodes that have labels are left out, but for droid and fractal: there a plan that exists keeps its episodes
           and gets those of the first round after them. Writes derived/reason-v2-more/plans/<source>.json for
           reason_v2.py chains --plan. About VAL_SHARE of the rows come from the validation split.
  publish  build reasoning.parquet of the new chains and join it to the first labels (kept as
           label-off/reasoning-first.parquet; droid and fractal: the labels of new requests alone, from NEW_RUNS) in derived/reason-v2/<source>/label-off/, where the loader looks.

The new chains live under derived/reason-v2-more/, a data root of its own for reason_v2.py ($OPI_DATA/derived/
reason-v2-more/derived/reason-v2/<source>/), so the first run's files stay as they are.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "06-v2-data")]
import reason_articulated as art  # noqa: E402
import reason_ask as Q  # noqa: E402
import reason_motion as RM  # noqa: E402
import reason_v2 as V  # noqa: E402
from reason_ends import pick_only, pick_rows, switched_on  # noqa: E402
from common import atomic_write_json, data_root, write_parquet  # noqa: E402

RUN = dict(steps=750_000, batch=256)
VAL_SHARE = 0.02
# New sampled training rows per source. Family draws at 25% reasoning, over 192M draws: Google (Fractal carries it
# for BC-Z too) 6.6M, Franka 10.4M (with FMB, Hydra and MolmoAct as they are), SO-100/101 5.7M, YAM 4.5M.
# min_s, max_s: the episode's length. YAM episodes run to minutes; on those of 45 to 90 s the labeller's text ran
# ahead of the frames in the pilots (a task called done half way), so only the shorter ones are taken; yam_abc asks for more rows than it needs because about a third of its chains fail the checks.
TARGET_ROWS = {
    **({"droid": dict(rows=600_000, min_s=4.0, max_s=40.0, by="random")} if switched_on("droid") else {}),
    **({"fractal": dict(rows=600_000, min_s=3.0, max_s=40.0, by="instruction")} if switched_on("fractal") else {}),
    "so100_v1": dict(rows=170_000, min_s=3.0, max_s=60.0, by="set"),
    **({"so100_v3": dict(rows=310_000, min_s=3.0, max_s=60.0, by="set")} if switched_on("so100_v3") else {}),
    **({"yam_abc": dict(rows=700_000, min_s=5.0, max_s=40.0, by="instruction")} if switched_on("yam_abc") else {}),
}


def more_root(root: Path) -> Path:
    return Path(root) / "derived" / "reason-v2-more"


def more_view(root: Path) -> Path:
    """more_root as a data root of its own: its labels beside the same stores. The runs were asked in such a root (reason_modal.view), and reason_ask.read goes by the stores to see that a run fits them. The
    folder on the volume has no `datasets`, so a temporary folder of links stands in for it."""
    more = more_root(root)
    if (more / "datasets").exists():
        return more
    view = Path(tempfile.mkdtemp(prefix="reason-more-"))
    for name, to in (("datasets", Path(root) / "datasets"), ("derived", more / "derived"), ("plans", more / "plans")):
        (view / name).symlink_to(to.resolve())
    return view


def pick(eps: list[dict], target: int, by: str, seed: int = 0) -> list[dict]:
    """Episodes (episode, rows, group) up to `target` sampled rows: a uniform draw, or one of each group in turn
    (a group's episodes marked `later` after its others)."""
    eps = sorted(eps, key=lambda e: e["episode"])
    random.Random(seed).shuffle(eps)
    if by != "random":
        eps.sort(key=lambda e: e.get("later", False))
        groups = collections.OrderedDict()
        for e in eps:
            groups.setdefault(e["group"], []).append(e)
        turn = [(k, i, e) for i, g in enumerate(groups.values()) for k, e in enumerate(g)]
        eps = [e for _, _, e in sorted(turn, key=lambda x: x[:2])]
    out, n = [], 0
    for e in eps:
        if n >= target:
            break
        out.append(e)
        n += e["rows"]
    return out


def loader_episodes(source: str, split: str, root: Path) -> tuple[list[dict], set]:
    """The episodes of a split as the training loader serves them: sampled rows, seconds, texts; and the statistics
    keys whose gripper value falls as the jaws open."""
    import v2_frames as F
    from load_options import LoadOptions
    from sources import gripper_low_open
    store = Path(root) / "datasets" / "v2"
    f = F.V2Frames(source, split, root=store, options=LoadOptions.from_env().resolved(store))
    if f.quality_problems:
        raise SystemExit(f"{source}: {f.quality_problems}")
    rows = np.arange(len(f.ep)) if f.sample_rows is None else f.sample_rows
    count = dict(zip(*(x.tolist() for x in np.unique(f.ep[rows], return_counts=True))))
    et = {e["episode"]: e for e in pq.read_table(store / source / "meta" / "episodes.parquet").to_pylist()}
    out = []
    for e, n in count.items():
        m, texts = et[e], [t for t in f.instructions[e] if t and V.norm_instr(t)]
        if not texts or m.get("skip_rows"):              # yam_abc: no episode with a "mistake" segment
            continue
        out.append(dict(episode=e, rows=n, seconds=(m["n_rows"] - 1) / (m["fps"] / m["step"]), instructions=texts,
                        group=m.get("set") or V.norm_instr(texts[0]), set=m.get("set") or "", stats_key=m.get("stats_key") or source,
                        later=m.get("has_subtasks") is False))   # yam_abc: 37 of its 196 tasks have annotated steps
    return out, {x["stats_key"] for x in out if gripper_low_open(x["stats_key"])}


# Of the sources that take new requests alone (reason_ends.NEW_ONLY), the newest first: an episode goes by the first that has it. One still to be made is in reason_modal.LONG too
NEW_RUNS = ("sensors16", "sensors15", "sensors9", "sensors6")


def runs_of(source: str) -> tuple[str, ...]:
    """The runs that a source of new requests takes its labels from: those that asked by one of its rules (reason_ends.ASKS)."""
    from reason_ends import asks_of
    return tuple(x for x in NEW_RUNS if Q.ASKED_BY.get(x, Q.RULE) in asks_of(source))


def finds(base: Path, source: str, but: tuple = ()) -> set[str]:
    """The chains whose instruction is another task's, as any run of the source found, refused ones and pilots too: by its looks, or by the flag of its valid reply (Fractal has no looks). Without the runs in `but`."""
    out, skip = set(), {f"label-{x}" for x in but}
    for p in sorted((base / "derived" / "reason-v2" / source).glob("label-*/attempts.jsonl")):
        if p.parent.name not in skip:
            a = V.read_jsonl(p)
            out |= V.lk.mismatched(a) | {c for c, x in V.best_replies(a).items() if not x["errors"] and x["reply"] and any(e.get("instruction_matches_video") is False for e in x["reply"]["episodes"])}
    return out


def cmd_finds(a):
    """For the sources whose labels do not count (reason_ends.old_request), which `publish` does not take: what their runs found goes into the MISMATCHED file beside their table, so that the loader leaves these
    episodes out whole. Without --write it only counts. Nothing is ever taken off that list."""
    from reason_ends import MISMATCHED, mismatched, old_request
    todo = []
    for s in a.sources.split(","):
        p = Path(a.root) / "derived" / "reason-v2" / s / "label-off" / "reasoning.parquet"
        if not p.exists() or not old_request(s, p):
            raise SystemExit(f"nothing listed: {s} has " + ("no table, and the loader reads the list only beside one" if not p.exists() else "a table that gives reasoning: `publish` lists its episodes"))
        chains = finds(more_root(a.root), s)
        todo.append((s, p, {int(e): x for e, x in V.told_of(more_root(a.root), s, chains).items()}))
        if lost := len(chains) - len(todo[-1][2]):
            print(f"{s}: WARNING {lost:,} more have no keyframes any more, so their instruction is not known: not listed", flush=True)
    for s, p, found in todo:
        now, at = mismatched(p), p.with_name(MISMATCHED)
        print(f"{s}: {len(found):,} episodes whose instruction is another task's in all runs, {len(new := set(found) - set(now)):,} of them not left out yet" + ("" if a.write else " (nothing written)"), flush=True)
        if a.write and new:
            old = json.loads(at.read_text()) if at.exists() else {}
            atomic_write_json(at, {**old, **{str(e): found[e] for e in sorted(found)}})
            assert set(found) <= set(mismatched(p)), s


def new_rows(base: Path, source: str) -> tuple[list[dict], dict, list[dict]]:
    """build_rows, the replies and the attempts of all runs_of a source together."""
    rows, replies, attempts = [], {}, []
    for name in runs_of(source):
        run = base / "derived" / "reason-v2" / source / f"label-{name}"
        if not (run / "replies.jsonl").exists():
            continue
        got, said = V.build_rows(base, source, name)
        have = {r["episode_index"] for r in rows}
        new = [r for r in got if r["episode_index"] not in have]
        print(f"{source}: {len({r['episode_index'] for r in new}):,} episodes from the run {name}", flush=True)
        rows += new
        good = {r["chain_id"] for r in got}
        by = Q.ASKED_BY.get(name, Q.RULE)
        if bad := {c: x.get("ask") for c, x in said.items() if c in good and x.get("ask") != by}:
            raise SystemExit(f"{source}: {len(bad)} replies of the run {name} are to " + (f"requests by the rule {', '.join(sorted(set(bad.values())))}, not {by}" if all(bad.values()) else "the old request"))
        replies.update({c: x for c, x in said.items() if c not in replies or replies[c]["errors"] and not x["errors"]})
        attempts += V.read_jsonl(run / "attempts.jsonl")
    return rows, replies, attempts


KEY, JOINED = b"open-pi reasoning", b"with the labels of 25 December"      # marks a table publish wrote


def first_labels(source: str, root: Path) -> Path | None:
    """The first run's table of a source, before or after a publish; None if it had no labels."""
    d = Path(root) / "derived" / "reason-v2" / source / "label-off"
    if (d / "reasoning-first.parquet").exists():
        return d / "reasoning-first.parquet"
    p = d / "reasoning.parquet"
    return p if p.exists() and (pq.read_schema(p).metadata or {}).get(KEY) != JOINED else None


def flagged(source: str, root: Path) -> dict[int, str]:
    """{episode: instruction} of those that the labels so far, the first round's and the published ones, found to have another task's instruction."""
    from reason_ends import mismatched
    d = Path(root) / "derived" / "reason-v2" / source / "label-off"
    return {e: x for p in (d / "reasoning-first.parquet", d / "reasoning.parquet") if p.exists() for e, x in mismatched(p).items()}


def cmd_plan(a):
    from reason_ends import NEW_ONLY, NO_REASONING
    if bad := [f"{s}: {NO_REASONING[s]}" for s in a.sources.split(",") if s in NO_REASONING]:
        raise SystemExit("nothing planned. " + "; ".join(bad))
    for s in a.sources.split(","):
        want, out = TARGET_ROWS[s], more_root(a.root) / "plans" / f"{s}.json"
        p = first_labels(s, a.root)
        old = set(pq.read_table(p, columns=["episode_index"])["episode_index"].to_pylist()) if p else set()
        # These need new labels for the first round's episodes too, but for those whose instruction did not fit: they stay out (cmd_publish). The chains of the plan that is there stay, since runs have labels of them (reason_v2.py chains keeps their keyframes)
        was = json.loads(out.read_text()) if s in NEW_ONLY and out.exists() else None
        planned = {e["episode"] for e in was["episodes"]} if was else set()
        eps, low, info, bad = [], set(), {}, flagged(s, a.root) if s in NEW_ONLY else {}
        for split, share in (("train", 1.0), ("val", VAL_SHARE)):
            have, lo = loader_episodes(s, split, a.root)
            free = (lambda e: e in old and e not in planned) if was else (lambda e: s in NEW_ONLY or e not in old)
            ok = [e for e in have if free(e["episode"]) and not (pick_only(s) and art.task(e["instructions"])) and e["episode"] not in bad and want["min_s"] <= e["seconds"] <= want["max_s"]]
            got = pick(ok, sum(e["rows"] for e in ok) if was else int(want["rows"] * share), want["by"], a.seed)
            info[split] = dict(loader_episodes=len(have), loader_rows=sum(e["rows"] for e in have), available=len(ok),
                               available_rows=sum(e["rows"] for e in ok), picked=len(got), picked_rows=sum(e["rows"] for e in got),
                               groups=len({e["group"] for e in got}))
            low |= lo
            eps += [((k + 0.5) / max(1, len(got)), e) for k, e in enumerate(got)]
        eps = [e for _, e in sorted(eps, key=lambda x: x[0])]       # validation episodes spread over the order
        out.parent.mkdir(parents=True, exist_ok=True)
        new = [dict(episode=e["episode"], instructions=e["instructions"]) for e in eps]
        atomic_write_json(out, dict(source=s, select=want, seed=a.seed, gripper_low_open=sorted(low | set(was["gripper_low_open"] if was else ())), info=info,
                                    **(dict(adds=True, episodes=was["episodes"] + new) if was else dict(episodes=new))))
        print(json.dumps(dict(source=s, labelled_before=len(old), **info)), flush=True)


def join(first: pa.Table | None, new: pa.Table) -> pa.Table:
    """The new rows after the first ones, without any episode that is in both; a column only one of them has is null."""
    if first is None:
        return new
    seen = pa.array(sorted(set(first["episode_index"].to_pylist())), new["episode_index"].type)
    return pa.concat_tables([first, new.filter(pc.invert(pc.is_in(new["episode_index"], seen)))], promote_options="permissive")


def cmd_publish(a):
    from reason_ends import ASKED, MISMATCHED, NEW_ONLY, NO_REASONING
    if bad := [f"{s}: {NO_REASONING[s]}" for s in a.sources.split(",") if s in NO_REASONING]:
        raise SystemExit("nothing published. " + "; ".join(bad))
    base, built, others = more_view(a.root), {}, {}
    for s in a.sources.split(","):                      # every refusal comes before anything is written
        run = base / "derived" / "reason-v2" / s / "label-off"
        if s in NEW_ONLY and any((run.with_name(f"label-{x}") / "replies.jsonl").exists() for x in runs_of(s)):
            RM.need_rule(V, base, s)
            built[s], others[s] = new_rows(base, s), finds(base, s, runs_of(s))
            tried = built[s][2]                      # the alarm below is for these labels: old finds are listed, but do not ring it
        elif s not in NEW_ONLY and (run / "replies.jsonl").exists():
            RM.need_rule(V, base, s)
            tried = V.read_jsonl(run / "attempts.jsonl")
            built[s] = (*V.build_rows(base, s, "off"), tried)
        else:
            continue
        if (why := V.lk.too_many(V.lk.mismatched(tried), V.lk.looked(tried))) and not getattr(a, "allow_many", False):
            raise SystemExit(f"{s}: {why}")
    if none := [s for s in a.sources.split(",") if not built.get(s, ((),))[0]]:
        raise SystemExit("nothing published: no labels that count yet for " + ", ".join(f"{s} (it takes {' or '.join(runs_of(s)) or 'none of its runs'})" if s in NEW_ONLY else s for s in none))
    for s in a.sources.split(","):
        dst, new_only = Path(a.root) / "derived" / "reason-v2" / s / "label-off", s in NEW_ONLY
        run = base / "derived" / "reason-v2" / s / "label-off"
        rows, replies, attempts = built.pop(s)
        q = V.quality(rows, replies, attempts)
        if not new_only:
            atomic_write_json(run / "quality.json", q)
        dst.mkdir(parents=True, exist_ok=True)
        keep, now, first = dst / "reasoning-first.parquet", dst / "reasoning.parquet", first_labels(s, a.root)
        if first == now:                                 # the first publish: keep the first run's table as it is
            tmp = keep.with_suffix(".tmp")
            tmp.write_bytes(now.read_bytes())
            os.replace(tmp, keep)
        # an instruction that does not fit its video is no label: such episodes stay out of the mix, also where their rows leave the table below
        gone = {str(e): x for e, x in flagged(s, a.root).items()}
        t = join(pq.read_table(keep) if first and not new_only else None, pa.Table.from_pylist(rows))
        gone.update({str(r["episode_index"]): r["instruction"] or "" for r in t.select(["episode_index", "instruction", "instruction_matches_video"]).to_pylist() if r["instruction_matches_video"] is False})
        if new_only:                                     # also what the two looks of any of its runs found (so100_v1), which has no rows. Once found, an episode stays out: one "fits" of a later reply does not bring it back
            mine = V.told_of(base, s, V.lk.mismatched(attempts, s))
            more = {e: x for e, x in V.told_of(base, s, others[s]).items() if e not in gone and e not in mine}
            gone.update({**mine, **more})
            if more:
                print(f"{s}: {len(more):,} of the episodes with another task's instruction were found by its other runs alone", flush=True)
            t = t.filter(pa.array([str(e) not in gone for e in t["episode_index"].to_pylist()], pa.bool_()))
        if pick_only(s):                                 # after the flags above: an instruction that does not fit keeps its episode out, whatever the task
            count = collections.Counter()
            left = {r["episode_index"] for r in pick_rows(t.select(["source", "episode_index", "instruction", "plan", "objects"]).to_pylist(), count)}
            t = t.filter(pa.array([e in left for e in t["episode_index"].to_pylist()], pa.bool_()))
            print(f"{s}: {count['episodes of articulated tasks']:,} episodes that open, close, press or turn something left out", flush=True)
        if s.startswith("so100"):                        # the first round's rows too: chess, which the labeller cannot read, and what a person found
            keep_ = [not V.lk.unread(i) and f"{s}-{e}" not in V.lk.FOUND for e, i in zip(t["episode_index"].to_pylist(), t["instruction"].to_pylist())]
            if not all(keep_):
                print(f"{s}: {len(keep_) - sum(keep_):,} keyframes of chess tasks, or of an instruction that a person found to be another task's, left out", flush=True)
                t = t.filter(pa.array(keep_))
            have = set(pq.read_table(base / "derived" / "reason-v2" / s / "keyframes.parquet", columns=["chain_id"])["chain_id"].to_pylist())
            if lost := [c for c in V.lk.FOUND if c.rsplit("-", 1)[0] == s and c not in have]:
                print(f"{s}: WARNING {', '.join(lost)} carries another task's instruction, but is not in these keyframes, so it is not listed for the loader", flush=True)
        marks = {KEY: JOINED, **({ASKED: ",".join(sorted({x["ask"] for x in replies.values() if x.get("ask")})).encode()} if new_only else {})}
        new = dst / "reasoning.new"                     # the loader's file changes only once its motion texts, the first round's too, are right
        try:
            write_parquet(t.replace_schema_metadata(marks), new)
            count = RM.repair_table(V, new, s, a.root, keep=False)
            if now.exists() and not RM.by_rule(now):
                RM.before(now, "reasoning-before-motion.parquet")
            gone.update(V.write_mismatched(base, s, run, attempts, True) if not new_only else {})
            if gone:                                       # the loader leaves these episodes out whole; listed before the old table goes
                old = json.loads((dst / MISMATCHED).read_text()) if (dst / MISMATCHED).exists() else {}
                atomic_write_json(dst / MISMATCHED, {**old, **gone})
                print(f"{s}: {len(gone):,} episodes whose instruction is another task's, listed for the loader", flush=True)
            os.replace(new, now)
        finally:
            new.unlink(missing_ok=True)
        atomic_write_json(dst / "quality-more.json", q)
        V.write_flips(dst, replies.values(), merge=True)
        print(f"{s}: motion texts against the hints of 26 December: {dict(count)}", flush=True)
        print(f"{s}: {q['valid']:,} new chains valid of {q['chains_tried']:,} ({q['fail_rate']:.1%} failed), {q['rows']:,} new keyframes; "
              f"{len(t):,} keyframes of {len(set(t['episode_index'].to_pylist())):,} chains -> {now}", flush=True)


SKIPPED = "reason-v2-clean-skipped.json"      # the sources that the last export left out, since their new labels are not published yet
RAW_COLUMNS = ("raw_reply", "think_raw", "motion_raw", "memory_json")      # the model's own words, with the early ends


def clean_rows(rows: list[dict], count: collections.Counter | None = None) -> list[dict]:
    """Whole rows as run v2's loader cleans them (reason_ends.load_clean(grip=True) does the same to the columns it reads from a file)."""
    from reason_ends import clean_ends, clear_clear, clear_empty, clear_points, listed_grip, matching, own_episodes
    count = collections.Counter() if count is None else count
    rows = clear_points(clean_ends(own_episodes(matching(rows, count), count), count), count, listed_grip(rows[0]) if rows else None)
    return clear_clear(clear_empty(rows, count), count) if rows and "source" in rows[0] else rows


def cmd_export(a):
    """The public copy of every source's labels, as a data root of its own (<root>/derived/reason-v2-clean): the tables
    after clean_rows without RAW_COLUMNS, and the chains and keyframes. No replies and no first tables. mismatched.json beside
    each table names the episodes clean_rows took out because their instruction does not match the video (episode number and
    instruction, nothing else): the loaders leave their plain samples out too, and the table no longer says which they are.
    The steps of a DROPPED file (reasoning that the sensors contradict) have no rows either; the copy's own names each by its frame and the
    kind of contradiction, without the sentence. --sources: these alone; the others are named in SKIPPED, and the public set keeps
    what it has of them (also of the sources without reasoning, which would else be replaced by an empty table)."""
    from reason_ends import ASKED, DROP_RULES, DROPPED, MISMATCHED, NO_REASONING, all_found, clear_clear, drop_steps, dropped, file_hash, mismatched, old_request, refused
    src, out = Path(a.root) / "derived" / "reason-v2", Path(a.root) / "derived" / "reason-v2-clean"
    tables = sorted(src.glob("*/label-off/reasoning.parquet"))
    old = {p.parents[1].name: why for p in tables if p.parents[1].name not in NO_REASONING and (why := old_request(p.parents[1].name, p))}
    named = [s for s in (getattr(a, "sources", "") or "").split(",") if s]
    if lost := [s for s in named if (s in old or not (src / s / "label-off" / "reasoning.parquet").exists())]:
        raise SystemExit("nothing exported: " + "; ".join(f"{s}: {old.get(s, 'no table')}" for s in lost) + ". Publish the new labels first")
    if old and all(p.parents[1].name in old or p.parents[1].name in NO_REASONING for p in tables):
        raise SystemExit("nothing exported: " + "; ".join(f"{s}: {why}" for s, why in old.items()) + ". Publish the new ones first")
    for s, why in old.items():
        print(f"{s}: WARNING not in this copy: {why}. What the public set has of it stays as it is until its new labels are published", flush=True)
    kept = {p.parents[1].name for p in tables if named and p.parents[1].name not in named} | set(old)
    tables = [p for p in tables if p.parents[1].name not in kept]
    if bad := [f"{p.parents[1].name}: {why}" for p in tables if p.parents[1].name not in NO_REASONING and (why := refused(p))]:
        raise SystemExit("nothing exported, the sensors contradict too many labels: " + "; ".join(bad))
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    atomic_write_json(out.with_name(SKIPPED), sorted(kept))          # beside the copy, not in it: reason_modal.retire deletes nothing of these
    for p in tables:
        s, dst = p.parents[1].name, out / "derived" / "reason-v2" / p.parents[1].name
        (dst / "label-off").mkdir(parents=True)
        t, count = pq.read_table(p), collections.Counter()
        out_ = s in NO_REASONING                        # an empty table: beside it the loader still finds the episodes to leave out
        drops, rows = ({}, []) if out_ else (dropped(p), clean_rows(pick_rows(t.to_pylist(), count), count))
        key = lambda r: (r["episode_index"], r["frame"])
        had, rows = {key(r) for r in rows}, drop_steps(rows, drops, count)
        rows = clear_clear(rows, count) if rows and "source" in rows[0] else rows          # the last hold may have left with its steps, and a second cleaning would read the rest anew
        all_found(count, p)
        t = pa.Table.from_pylist(rows, schema=t.schema.remove_metadata())
        t = t.select([c for c in t.column_names if c not in RAW_COLUMNS])
        if mark := (pq.read_schema(p).metadata or {}).get(ASKED):
            t = t.replace_schema_metadata({ASKED: mark})
        write_parquet(t, dst / "label-off" / "reasoning.parquet")
        gone = mismatched(p)
        atomic_write_json(dst / "label-off" / MISMATCHED, {str(e): gone[e] for e in sorted(gone)})
        if not out_ and rows and not drops:
            print(f"{s}: WARNING {'an empty' if p.with_name(DROPPED).exists() else 'no'} {DROPPED}: not one of {len(rows):,} keyframes goes against the sensors, or they were not checked. "
                  "Look at reason_sensors.py --drops before this copy is published", flush=True)
        if not out_ and p.with_name(DROPPED).exists():       # also one with nothing in it: its steps were checked
            gone = had - {key(r) for r in rows}                             # a step that kept its reasoning is not named
            names = {str(e): {str(f): {"kind": x["kind"]} for f, x in sorted(fs.items()) if (e, f) in gone or "says" not in x} for e, fs in sorted(drops.items())}
            atomic_write_json(dst / "label-off" / DROPPED, {"rules": DROP_RULES, "labels": file_hash(dst / "label-off" / "reasoning.parquet")} | {e: fs for e, fs in names.items() if fs})
        for f in ("chains.parquet", "chains.json", "keyframes.parquet"):
            for at in (more_root(a.root) / "derived" / "reason-v2" / s / f, src / s / f):     # the second round's as <name>-more
                if at.exists():
                    name = f if at.parent.parent == src else f.replace(".", "-more.")
                    shutil.copyfile(at, dst / name)
        print(f"{s}: {len(t):,} keyframes, {count['rows changed']:,} rewritten in {count['episodes changed']:,} of {count['episodes']:,} episodes; {count['episodes dropped']:,} episodes left out; "
              f"{count['steps without reasoning']:,} steps without reasoning", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("plan", "publish", "finds", "export"))
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--sources", default="", help="plan, publish, finds: always by name; export: these alone, and stop where one has no labels that count")
    ap.add_argument("--write", action="store_true", help="finds: write the lists")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-many", action="store_true", help="publish: also where a source has many episodes with another task's instruction")
    a = ap.parse_args()
    if a.command != "export" and not a.sources:
        ap.error(f"{a.command} needs --sources")
    a.root = Path(a.root or data_root())
    dict(plan=cmd_plan, publish=cmd_publish, finds=cmd_finds, export=cmd_export)[a.command](a)


if __name__ == "__main__":
    main()
