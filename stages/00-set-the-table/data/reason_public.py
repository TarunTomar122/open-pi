# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "orjson==3.13.0"]
# ///
"""P13 public export: the clean, public copy of the Bridge reasoning dataset (docs/reasoning.md).

The full reasoning folder (derived/reason/, the private set "reasoning") holds the hints the labeller
saw, among them the steering subtasks of `Embodied-CoT/steering_features_bridge`, which state no
licence, plus the raw replies and the run logs. This script writes a copy that holds only what is
ours or permissively licensed, to derived/reason_public/ (the public set "reasoning-public", on the
Hub as open-pi-bridge-reasoning):

  kept     chain and episode ids, the Bridge episode index and frame (the LeRobot copy of
           BridgeData V2, CC BY 4.0) with the frame's place in our public frame store, the Bridge
           instruction (CC BY 4.0), the reasoning text written by Qwen 3.5 397B (Apache-2.0) with
           the points filled in (ECoT boxes checked by OWLv2 and ECoT's gripper track, MIT), and the
           points themselves
  dropped  every steering subtask, the ECoT subtask and move hints, the raw replies, chains without a
           valid reply, the model's attempt round and every run log (attempts, status, timings)

It then checks that no steering label reached the kept text: it loads the steering subtasks the
pipeline used (the cleaned `steer_subtask` hints of keyframes.parquet, and the raw strings of
step_to_subtask_dict.json for the exported episodes, as reason_io.load_labels reads them) and looks
for every one of at least --min-words words, whole and word for word (case and punctuation ignored;
a filled point between two words does not hide a match), inside every kept text field. A match that
is also inside one of the chain's own Bridge instructions is allowed (the text is then Bridge's)
and only counted. Every other match is handled by --on-match:
  redact   (default) the phrase becomes "[redacted]"; the row stays
  drop     every row of the chain goes (a chain's rows carry memory from one to the next)
The phrases matched go to a private report in the run folder (label-<run>/public_matches.json),
never into the export.

Last, it runs the leak scan that hf_backup.py runs before a public upload (tools/leak_patterns.txt,
plus the file named by $OPI_LEAK_PATTERNS) on the whole export and exits non-zero on a hit.

All that goes to derived/reason_public_raw/, which stays private: its text often says too early that the task is over. The
public copy, derived/reason_public/, is made from it by clean_export (reason_more.clean_rows, without RAW_COLUMNS).
--clean-from <folder> does only that last step, from an earlier export; hf_backup.py refuses to publish the raw one.

Outputs, in derived/reason_public/:
  data/<split>-NNNNN-of-MMMMM.parquet   one row per keyframe (columns in COLUMNS below); split is
                                        train or validation, from the chain's first episode
  stats.json                            rows, chains, episodes, the steering check, the leak scan
  README.md                             the dataset card, with the counts filled in

Run from the repo root (CPU only, a few minutes):
  uv run stages/00-set-the-table/data/reason_public.py [--run off] [--on-match redact|drop] [--clean-from <folder>]
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import orjson
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reason_io  # noqa: E402
from common import Paths, atomic_write_json, clean_subtask, write_parquet  # noqa: E402

GH = "https://github.com/TarunTomar122/open-pi"
MODEL = "Qwen/Qwen3.5-397B-A17B (FP8 weights)"
REDACTED = "[redacted]"
MIN_WORDS = 10
ROWS_PER_SHARD = 100_000
SPLIT_NAMES = {"train": "train", "val": "validation"}

# The export's columns, in order. Nothing else from the reasoning rows leaves the private folder.
COLUMNS = pa.schema([
    ("chain_id", pa.string()), ("chain_len", pa.int16()), ("position", pa.int16()),
    ("episode_index", pa.int32()), ("frame", pa.int16()), ("step_id", pa.string()), ("is_task", pa.bool_()),
    ("split", pa.string()),
    ("image_tar", pa.string()), ("image_offset", pa.int64()), ("image_size", pa.int32()),
    ("instruction", pa.string()),
    ("chain_task", pa.string()), ("objects", pa.list_(pa.string())),
    ("instruction_matches_video", pa.bool_()), ("task_done_at_end", pa.bool_()),
    ("memory_in", pa.string()), ("effort", pa.string()), ("think", pa.string()), ("subtask", pa.string()),
    ("memory_out", pa.string()), ("memory_json", pa.string()), ("latest_subtask", pa.string()),
    ("motion", pa.string()), ("think_raw", pa.string()), ("motion_raw", pa.string()),
    ("points", pa.string()), ("gripper", pa.list_(pa.int32())),
])
# Text written by the labeller (or built from it by our code); every one is checked for steering phrases.
TEXT_FIELDS = ["chain_task", "objects", "memory_in", "effort", "think", "subtask", "memory_out", "memory_json",
               "latest_subtask", "motion", "think_raw", "motion_raw", "points"]
# Columns of the reasoning rows that never leave the private folder.
DROPPED = ["steer_subtask", "ecot_subtask", "ecot_primitives_ahead", "model", "mode", "round", "raw_reply"]


# ---------------------------------------------------------------- reading the private folder

def hint_files(out: Path) -> list[Path]:
    """reason_io.hint_files, plus the parts of an incremental fill pass (detect_fill/part-*.parquet),
    which a full run writes instead of detect_fill.parquet."""
    files = reason_io.hint_files(out)
    if not (out / "detect_fill.parquet").exists() and (out / "detect_fill").exists():
        files += sorted((out / "detect_fill").glob("part-*.parquet"))
    return files


def reasoning_rows(paths: Paths, run: Path):
    """The filled reasoning rows of every chain with a valid reply (p13_check.build), and the replies."""
    import p13_check
    p13_check.hint_files = hint_files
    rows, replies, mentions = p13_check.build(paths, run)
    return rows, replies, mentions


def steering_phrases(paths: Paths, kf_path: Path, episodes: set[int]) -> set[str]:
    """Every steering subtask the pipeline used for these episodes: the cleaned hints of
    keyframes.parquet and the raw strings (and their cleaned form) of step_to_subtask_dict.json."""
    out = set()
    if kf_path.exists():
        t = pq.read_table(kf_path, columns=["episode_index", "steer_subtask"])
        for ep, s in zip(t["episode_index"].to_pylist(), t["steer_subtask"].to_pylist()):
            if s and ep in episodes:
                out.add(s)
    sfile = paths.raw_steering / "step_to_subtask_dict.json"
    et_file = paths.store_meta / "episode_table.parquet"
    if sfile.exists() and et_file.exists():
        et = pq.read_table(et_file, columns=["episode_index", "traj_idx"]).to_pylist()
        want = {str(r["traj_idx"]) for r in et if r["episode_index"] in episodes and r["traj_idx"] is not None
                and r["traj_idx"] >= 0}
        for t, steps in orjson.loads(sfile.read_bytes()).items():
            if t in want:
                for s in steps.values():
                    if isinstance(s, str) and s.strip():
                        out.add(s)
                        out.add(clean_subtask(s))
    else:
        print("   note: no raw steering file or episode table; checking the keyframe hints only", flush=True)
    return out


def episode_splits(paths: Paths) -> dict[int, str]:
    f = paths.store_meta / "episode_table.parquet"
    if not f.exists():
        return {}
    t = pq.read_table(f, columns=["episode_index", "split"])
    return dict(zip(t["episode_index"].to_pylist(), t["split"].to_pylist()))


# ---------------------------------------------------------------- the steering check

_TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
_GROUP = re.compile(r"\{[^{}]*\}|\(\s*\d+\s*,\s*\d+\s*\)")    # a {name}, or a filled point "(x, y)"
_TRAILING_POINT = re.compile(r"\s*\(\s*\d+\s*,\s*\d+\s*\)")


def tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN.finditer(text or "")]


class Matcher:
    """Finds whole steering phrases (as word sequences) inside a text."""

    def __init__(self, phrases, min_words: int = MIN_WORDS):
        self.min_words = min_words
        self.index: dict[tuple, list[tuple]] = collections.defaultdict(list)
        seqs = {tuple(tokens(p)) for p in phrases}
        for s in seqs:
            if len(s) >= min_words:
                self.index[s[:min_words]].append(s)
        for v in self.index.values():
            v.sort(key=len, reverse=True)
        self.first = {k[0] for k in self.index}
        self.n = sum(len(v) for v in self.index.values())

    @lru_cache(maxsize=500_000)
    def find(self, text: str) -> tuple:
        """((start, end, phrase words), ...): character spans in text, before merging."""
        if not text or not self.n:
            return ()
        ms = list(_TOKEN.finditer(text))
        toks = [m.group(0).lower() for m in ms]
        k, out = self.min_words, []
        for i in range(len(toks) - k + 1):
            if toks[i] not in self.first:
                continue
            for s in self.index.get(tuple(toks[i:i + k]), ()):
                if tuple(toks[i:i + len(s)]) == s:
                    out.append((ms[i].start(), ms[i + len(s) - 1].end(), " ".join(s)))
                    break
        return tuple(out)


def contains(hay: list[str], needle: tuple) -> bool:
    n = len(needle)
    return any(tuple(hay[i:i + n]) == needle for i in range(len(hay) - n + 1))


def redact(text: str, spans) -> str:
    """Replace each span with REDACTED; a span that cuts a {name} or a point "(x, y)" grows to cover it,
    and so does the point right after its last word."""
    groups = [(m.start(), m.end()) for m in _GROUP.finditer(text)]
    grown = []
    for s, e in spans:
        for gs, ge in groups:
            if gs < e and ge > s:
                s, e = min(s, gs), max(e, ge)
        m = _TRAILING_POINT.match(text, e)
        if m:
            e = m.end()
        grown.append((s, e))
    merged = []
    for s, e in sorted(grown):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    for s, e in reversed(merged):
        text = text[:s] + REDACTED + text[e:]
    return text


def check_value(value, matcher: Matcher, allowed, on_hit):
    """Walk a field's value (a string, a list of strings, or a JSON string for memory_json and points),
    call on_hit(phrase, allowed?) for every match, and return the value with the forbidden matches
    redacted."""
    if value is None:
        return None
    if isinstance(value, list):
        return [check_value(v, matcher, allowed, on_hit) for v in value]
    if isinstance(value, dict):
        return {k: check_value(v, matcher, allowed, on_hit) for k, v in value.items()}
    if not isinstance(value, str):
        return value
    hits = matcher.find(value)
    bad = []
    for s, e, ph in hits:
        ok = allowed(ph)
        on_hit(ph, ok)
        if not ok:
            bad.append((s, e))
    return redact(value, bad) if bad else value


def check_field(name: str, value, matcher, allowed, on_hit):
    if name in ("memory_json", "points") and isinstance(value, str):
        # Redact inside the JSON's strings so it stays valid JSON.
        new = check_value(json.loads(value), matcher, allowed, on_hit)
        return value if new == json.loads(value) else json.dumps(new)
    return check_value(value, matcher, allowed, on_hit)


def steering_check(rows: list[dict], phrases, min_words: int, on_match: str):
    """Check and handle every kept text field. Returns (rows kept, stats, private report)."""
    matcher = Matcher(phrases, min_words)
    instr = collections.defaultdict(list)
    for r in rows:
        instr[r["chain_id"]].append(tokens(r["instruction"]))
    allowed_cache = {}

    def allowed_for(cid):
        def ok(ph):
            key = (cid, ph)
            if key not in allowed_cache:
                seq = tuple(ph.split())
                allowed_cache[key] = any(contains(t, seq) for t in instr[cid])
            return allowed_cache[key]
        return ok

    by_field, phrases_hit, allowed_hit = collections.Counter(), collections.Counter(), collections.Counter()
    rows_hit, chains_hit, spans = set(), set(), 0
    out = []
    for i, r in enumerate(rows):
        ok = allowed_for(r["chain_id"])
        new = dict(r)
        for f in TEXT_FIELDS:
            def on_hit(ph, is_allowed, f=f):
                nonlocal spans
                if is_allowed:
                    allowed_hit[ph] += 1
                    return
                by_field[f] += 1
                phrases_hit[ph] += 1
                rows_hit.add(i)
                chains_hit.add(r["chain_id"])
                spans += 1
            new[f] = check_field(f, r.get(f), matcher, ok, on_hit)
        out.append(new if on_match == "redact" else r)
    if on_match == "drop":
        kept = [r for r in out if r["chain_id"] not in chains_hit]
        handled = dict(action="drop", chains_dropped=len(chains_hit), rows_dropped=len(out) - len(kept))
    else:
        kept = out
        handled = dict(action="redact", phrases_redacted=spans, rows_changed=len(rows_hit),
                       chains_changed=len(chains_hit))
    stats = dict(phrases_loaded=len(set(phrases)), phrases_checked=matcher.n, min_words=min_words,
                 fields_checked=TEXT_FIELDS, matches_found=sum(by_field.values()),
                 matches_by_field=dict(by_field), distinct_phrases_matched=len(phrases_hit),
                 rows_with_match=len(rows_hit), chains_with_match=len(chains_hit),
                 allowed_matches_inside_bridge_instruction=sum(allowed_hit.values()), handled=handled)
    report = dict(note="private: the steering phrases found in the labelled text; never published",
                  matched=phrases_hit.most_common(), allowed_inside_instruction=allowed_hit.most_common(200))
    return kept, stats, report


# ---------------------------------------------------------------- writing

def export_rows(rows: list[dict], splits: dict[int, str]) -> list[dict]:
    """Only the COLUMNS, with the split of the chain's first episode."""
    first = {}
    for r in rows:
        if r["chain_id"] not in first or r["position"] < first[r["chain_id"]][0]:
            first[r["chain_id"]] = (r["position"], r["episode_index"])
    names = COLUMNS.names
    out = []
    for r in rows:
        x = {k: r.get(k) for k in names}
        x["split"] = SPLIT_NAMES.get(splits.get(first[r["chain_id"]][1], "train"), "train")
        out.append(x)
    out.sort(key=lambda x: (x["split"] != "train", x["chain_id"], x["position"], x["frame"]))
    return out


def write_shards(rows: list[dict], dst: Path, per: int = ROWS_PER_SHARD, schema: pa.Schema = COLUMNS) -> list[str]:
    d = dst / "data"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.parquet"):
        f.unlink()
    files = []
    for split in sorted({r["split"] for r in rows}, key=lambda s: s != "train"):
        part = [r for r in rows if r["split"] == split]
        n = max(1, -(-len(part) // per))
        for k in range(n):
            rel = f"data/{split}-{k:05d}-of-{n:05d}.parquet"
            write_parquet(pa.Table.from_pylist(part[k * per:(k + 1) * per], schema=schema), dst / rel)
            files.append(rel)
    return files


CARD = """---
license: apache-2.0
pretty_name: "open-π1: Bridge reasoning"
language:
- en
tags:
- robotics
- embodied-reasoning
- vision-language-action
- bridgedata-v2
- open-pi
task_categories:
- robotics
size_categories:
- @@SIZE@@
configs:
- config_name: default
  data_files:
@@DATA_FILES@@
---

# open-π1: Bridge reasoning

π1-style embodied reasoning text for BridgeData V2, made for [open-π1](@@GH@@), our attempt to build a
small version of π1 in the open. Every row is one keyframe of a Bridge episode, with the memory, the task-level reasoning, the
subtask and the motion-level reasoning that a π1-style model reads and writes at that frame.

## Counts

| | |
|---|---|
| Chains labelled (valid reply) | @@CHAINS_LABELLED@@ of @@CHAINS_TOTAL@@ |
| Chains in this dataset | @@CHAINS@@ |
| Episodes | @@EPISODES@@ |
| Keyframes (rows) | @@ROWS@@, of which @@TASK_ROWS@@ are task steps |
| Splits | @@SPLITS@@ |

Exact numbers, and the results of the checks below, are in `stats.json`.

## Format

The text format, the cadence, the word limits and the coordinate rules are described in
[docs/reasoning.md](@@GH@@/blob/main/docs/reasoning.md). In short:

- **Memory** (`memory_in`, `memory_out`): a line on what just happened, the plan, which is the
  episode's own step (open `[ ]` or done `[x]`), and one state line per task-relevant object.
- **Task-level reasoning** (`effort`, `think`, `subtask`): written every 8 frames (1.6 s) and on an
  episode's last frame.
- **Motion-level reasoning** (`motion`): written every 4 frames (0.8 s) and at every task step.
  `latest_subtask` is the subtask in force at a motion step.
- **The end of a task**: the subtask "done", a ticked step for the episode's own task and any text that says
  the task is over appear only at the final step of successful episodes. The labeller often wrote them earlier,
  while the arm was still moving away, and a policy trained on that stopped too early; `reason_ends.py`
  rewrote those steps.

Points appear only in `think` and `motion`, as `name (x, y)` on a 0 to 1000 grid (x to the right, y
down). `points` lists every point per field, also those of text that was rewritten; a name without a trusted point has null.

| Column | Meaning |
|---|---|
| `step_id`, `is_task` | the keyframe, and whether it is a task step |
| `chain_id` | episodes with the same id were recorded back to back in one scene and labelled in one request; each reads as an episode of its own, so `chain_len` is 1 and `position` is 0 |
| `episode_index`, `frame` | the episode and frame in the LeRobot copy of BridgeData V2 (`IPEC-COMMUNITY/bridge_orig_lerobot`) |
| `image_tar`, `image_offset`, `image_size` | the 256 x 256 JPEG of that frame in our frame store, [`open-pi-bridge-frames`](https://huggingface.co/datasets/@@USER@@/open-pi-bridge-frames) (tar file and byte range) |
| `split` | train or validation, from the open-π1 episode splits |
| `instruction` | the episode's Bridge instruction |
| `chain_task`, `objects`, `instruction_matches_video`, `task_done_at_end` | what the labeller said of the whole request; `chain_task` can cover several episodes. Episodes that do not match their video are left out, so that flag is never false |
| `memory_in`, `effort`, `think`, `subtask`, `memory_out`, `latest_subtask`, `motion` | the reasoning text |
| `points`, `gripper` | the filled points per field, and the gripper's tracked point at this frame |

Rows of an episode are meant to be read in order of `frame`: each task step's `memory_in` is the previous
task step's `memory_out`, and the first one's is empty.

## How it was made

1. Chains: Bridge episodes recorded back to back in one session, with the arm still across the gap
   and the scene unchanged, joined into chains of up to 4 episodes; every other episode is a chain of
   one.
2. Keyframes and hints: per keyframe, the frame and hints from other sources (ECoT plans, subtasks,
   move primitives, gripper track and boxes, object boxes checked with OWLv2, and a second set of
   subtask labels used only as a hint, see below).
3. Labelling: one request per chain to Qwen 3.5 397B (`Qwen/Qwen3.5-397B-A17B`, FP8 weights,
   thinking off). The model never writes numbers; it names objects in braces and our code fills in
   the points from ECoT boxes confirmed by OWLv2, OWLv2 alone, or ECoT's gripper track.
4. Checks: every reply is validated against the format rules (ids, word limits, plan consistency);
   a failing reply is sent back once with its problems. Chains without a valid reply are left out.
5. Cleaning (`reason_ends.py`): the early ends are rewritten, each episode of a chain gets its own plan
   step and speaks of no other episode, and @@DROPPED@@ episodes whose instruction the labeller did not
   see in the video are left out.
6. Public export: only the columns above are kept. The hints, the raw replies and every run log stay
   private. The kept text is checked for steering label phrases of @@MIN_WORDS@@ or more words;
   @@MATCHES@@ were found and @@HANDLED@@. The export is scanned for paths, addresses and keys
   before upload.

The code is in [`stages/00-set-the-table/data`](@@GH@@/tree/main/stages/00-set-the-table/data)
(`p13_*.py`, `reason_format.py`, `reason_ends.py`, `reason_public.py`).

## Known limits

- The text is model-written. It can be wrong about what the frame shows: the checks test the form,
  not the truth.
- Points come from detectors and trackers and can be off or missing; a name with no trusted point is
  written bare. The detector knows a name, not which of two spoons the task is about, so some points lie on another object of
  the same name: about 6 of 100 random object points, judged from the pictures by an AI model, before `clear_points` in
  `reason_ends.py` took out the ones that their own text contradicts.
- The `instruction_matches_video` and `task_done_at_end` flags are the labeller's judgement.
- Bridge runs at 5 Hz, so motion text is written every 0.8 s, coarser than π1.
- All text is English, and all scenes are BridgeData V2 toy kitchens and tabletops with a WidowX arm.
- @@CHAINS_MISSING@@ chains of @@CHAINS_TOTAL@@ have no valid reply and are not included.

## Licence and credits

- **Our text** (the reasoning fields, the memory, the chain task, the flags and the points we filled
  in): Apache-2.0. It was written by **Qwen 3.5 397B** (`Qwen/Qwen3.5-397B-A17B`), whose weights are
  released under Apache-2.0, and filled in by our code.
- **BridgeData V2** (episode references, frame indices, the frame store references and the
  `instruction` column): CC BY 4.0. Please cite it:

  ```bibtex
  @inproceedings{walke2023bridgedata,
    title     = {BridgeData V2: A Dataset for Robot Learning at Scale},
    author    = {Walke, Homer and Black, Kevin and Lee, Abraham and Kim, Moo Jin and Du, Max and
                 Zheng, Chongyi and Zhao, Tony and Hansen-Estruch, Philippe and Vuong, Quan and
                 He, Andre and Myers, Vivek and Fang, Kuan and Finn, Chelsea and Levine, Sergey},
    booktitle = {Conference on Robot Learning (CoRL)},
    year      = {2023}
  }
  ```

- **Embodied Chain-of-Thought** (`Embodied-CoT/embodied_features_bridge`): MIT. Its object boxes
  and gripper track give the points in `think`, `motion`, `points` and `gripper`, and its plans,
  subtasks and move primitives were hints to the labeller. Please cite it:

  ```bibtex
  @article{zawalski2024ecot,
    title   = {Robotic Control via Embodied Chain-of-Thought Reasoning},
    author  = {Zawalski, Micha{\\l} and Chen, William and Pertsch, Karl and Mees, Oier and
               Finn, Chelsea and Levine, Sergey},
    journal = {arXiv preprint arXiv:2407.08693},
    year    = {2024}
  }
  ```

- **OWLv2** (`google/owlv2-base-patch16-ensemble`, Apache-2.0) checked the boxes.
- **Steering labels** (`Embodied-CoT/steering_features_bridge`): its subtask labels were used only
  as an input hint during labelling. Its card states no licence, so no string from it is
  redistributed here: the export drops every steering field, and the check above removes any
  steering phrase that the labeller copied into its text.
- The format follows π1 (Physical Intelligence), section 3.5, "Multi-level embodied reasoning".
"""


def size_category(n: int) -> str:
    for lim, name in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"), (1_000_000, "100K<n<1M"),
                      (10_000_000, "1M<n<10M")):
        if n < lim:
            return name
    return "n>10M"


def render_card(stats: dict, files: list[str], user: str) -> str:
    sc = stats["steering_check"]
    h = sc["handled"]
    handled = (f"{h['phrases_redacted']:,} were redacted to `{REDACTED}` in {h['rows_changed']:,} rows"
               if h["action"] == "redact" else
               f"the {h['chains_dropped']:,} chains holding them were dropped ({h['rows_dropped']:,} rows)")
    if not sc["matches_found"]:
        handled = "nothing needed handling"
    splits = sorted({f.split("/")[1].split("-")[0] for f in files}, key=lambda s: s != "train")
    data_files = "\n".join(f"  - split: {s}\n    path: data/{s}-*.parquet" for s in splits)
    split_text = ", ".join(f"{s} {stats['rows_by_split'].get(s, 0):,} rows" for s in splits)
    fill = {
        "SIZE": size_category(stats["rows"]), "DATA_FILES": data_files, "GH": GH, "USER": user,
        "CHAINS_LABELLED": f"{stats['chains_labelled']:,}", "CHAINS_TOTAL": f"{stats['chains_total']:,}",
        "CHAINS": f"{stats['chains']:,}", "EPISODES": f"{stats['episodes']:,}", "ROWS": f"{stats['rows']:,}",
        "TASK_ROWS": f"{stats['task_rows']:,}", "SPLITS": split_text, "MIN_WORDS": str(sc["min_words"]),
        "DROPPED": f"{stats.get('cleaning', {}).get('episodes dropped', 0):,}",
        "MATCHES": f"{sc['matches_found']:,}", "HANDLED": handled,
        "CHAINS_MISSING": f"{stats['chains_total'] - stats['chains_labelled']:,}",
    }
    text = CARD
    for k, v in fill.items():
        text = text.replace(f"@@{k}@@", v)
    left = re.findall(r"@@[A-Z_]+@@", text)
    assert not left, f"card placeholders not filled: {left}"
    assert "\u2014" not in text, "the card must not hold em dashes"
    return text


def clean_export(src: Path, dst: Path) -> dict:
    """The public copy of an export: no text says before an episode's last step that its task is over, every episode
    has its own plan only, no episode whose instruction does not match the video, no RAW_COLUMNS."""
    from hf_backup import USER
    from reason_more import RAW_COLUMNS, clean_rows
    stats, count = json.loads((src / "stats.json").read_text()), collections.Counter()
    rows = [r for f in stats["shards"] for r in pq.read_table(src / f).to_pylist()]
    assert len(rows) == stats["rows"], f"{len(rows)} rows in {src}, {stats['rows']} in its stats.json"
    schema = pa.schema([f for f in COLUMNS if f.name not in RAW_COLUMNS])
    rows = clean_rows(rows, count)
    files = write_shards(rows, dst, schema=schema)
    stats.pop("chains_by_length", None)
    stats.update(rows=len(rows), task_rows=sum(r["is_task"] for r in rows), rows_by_split=dict(collections.Counter(r["split"] for r in rows)),
                 chains=len({r["chain_id"] for r in rows}), episodes=len({r["episode_index"] for r in rows}), shards=files, columns=schema.names, dropped_columns=[*DROPPED, *(c for c in RAW_COLUMNS if c not in DROPPED)],
                 cleaning=dict(count))
    stats.pop("leak_scan", None)
    atomic_write_json(dst / "stats.json", stats)
    (dst / "README.md").write_text(render_card(stats, files, USER))
    return stats


def leak_scan(root: Path, dst: Path, files: list[str]) -> list[str]:
    """hf_backup.py's scan of a public set, on the export."""
    import hf_backup
    s = hf_backup.BY_NAME["reasoning-public"]
    base = (root / s.base).resolve()
    if base != dst.resolve():          # a different --out: scan it with the same rules
        s = hf_backup.Set(**{**s.__dict__, "base": str(dst.resolve().relative_to(root.resolve()))})
    return hf_backup.leak_scan(s, root, files)


# ---------------------------------------------------------------- main

def build_export(paths: Paths, run: str, dst: Path, on_match: str = "redact", min_words: int = MIN_WORDS,
                 scan: bool = True, user: str = "tarat122") -> dict:
    src = reason_io.reason_dir(paths)
    run_dir = src / f"label-{run}"
    rows, replies, mentions = reasoning_rows(paths, run_dir)
    labelled = {c for c, r in replies.items() if not r["errors"] and r["reply"] is not None}
    if (src / "chains.parquet").exists():
        chains_total = len(set(pq.read_table(src / "chains.parquet", columns=["chain_id"])["chain_id"].to_pylist()))
    else:
        chains_total = len(json.loads((run_dir / "expect.json").read_text()))
    episodes = {r["episode_index"] for r in rows}
    phrases = steering_phrases(paths, src / "keyframes.parquet", episodes)
    print(f"   {len(rows):,} rows of {len({r['chain_id'] for r in rows}):,} chains; "
          f"{len(phrases):,} steering strings to check", flush=True)
    kept, sc, report = steering_check(rows, phrases, min_words, on_match)
    out_rows = export_rows(kept, episode_splits(paths))
    files = write_shards(out_rows, dst)
    lens = collections.Counter()
    for c, n in {(r["chain_id"], r["chain_len"]) for r in out_rows}:
        lens[str(n)] += 1
    stats = dict(
        dataset="open-pi-bridge-reasoning", built=datetime.date.today().isoformat(), labelling_run=run, model=MODEL,
        rows=len(out_rows), task_rows=sum(r["is_task"] for r in out_rows),
        rows_by_split=dict(collections.Counter(r["split"] for r in out_rows)),
        chains=len({r["chain_id"] for r in out_rows}), episodes=len({r["episode_index"] for r in out_rows}),
        chains_total=chains_total, chains_labelled=len(labelled),
        chains_without_valid_reply=chains_total - len(labelled), chains_by_length=dict(sorted(lens.items())),
        coordinates=dict(mentions), steering_check=sc, columns=COLUMNS.names, dropped_columns=DROPPED,
        shards=files)
    atomic_write_json(dst / "stats.json", stats)
    (dst / "README.md").write_text(render_card(stats, files, user))
    atomic_write_json(run_dir / "public_matches.json", report)
    if scan:
        hits = leak_scan(paths.root, dst, files + ["stats.json", "README.md"])
        stats["leak_scan"] = dict(files=len(files) + 2, hits=len(hits), status="clean" if not hits else "MATCHED")
        atomic_write_json(dst / "stats.json", stats)
        for h in hits[:50]:
            print("   leak:", h, flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="off", help="the labelling run: derived/reason/label-<run>/")
    ap.add_argument("--on-match", choices=("redact", "drop"), default="redact",
                    help="a steering phrase in the kept text: redact the phrase (keep the row), or drop the chain")
    ap.add_argument("--min-words", type=int, default=MIN_WORDS, help="shortest steering phrase checked, in words")
    ap.add_argument("--out", type=Path, default=None, help="default: $OPI_DATA/derived/reason_public")
    ap.add_argument("--clean-from", type=Path, default=None, help="only make the public copy of this earlier export")
    ap.add_argument("--no-leak-scan", action="store_true")
    args = ap.parse_args()
    paths = Paths()
    dst = args.out or paths.root / "derived" / "reason_public"
    raw = args.clean_from
    if raw is None:
        raw = dst.with_name(dst.name + "_raw")
        build_export(paths, args.run, raw, args.on_match, args.min_words, False)
    stats = clean_export(raw, dst)
    if not args.no_leak_scan:
        hits = leak_scan(paths.root, dst, stats["shards"] + ["stats.json", "README.md"])
        stats["leak_scan"] = dict(files=len(stats["shards"]) + 2, hits=len(hits), status="clean" if not hits else "MATCHED")
        atomic_write_json(dst / "stats.json", stats)
        for h in hits[:50]:
            print("   leak:", h, flush=True)
    show = {k: stats[k] for k in ("rows", "task_rows", "rows_by_split", "chains", "episodes", "chains_total",
                                  "chains_labelled", "cleaning")}
    show["steering_check"] = {k: v for k, v in stats["steering_check"].items() if k != "fields_checked"}
    show["leak_scan"] = stats.get("leak_scan", "skipped")
    print(json.dumps(show, indent=1))
    print(f"   wrote {dst}", flush=True)
    if stats.get("leak_scan", {}).get("hits"):
        sys.exit("reason_public: the leak scan matched; fix the export before any upload")


if __name__ == "__main__":
    main()
