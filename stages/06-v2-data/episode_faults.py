# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pyarrow==26.0.1"]
# ///
"""Single episodes and sets with a fault that no rule of filter_v2.py can see: found by the audits of 26 December 2026, by hand or
against the original files. The v2 loader applies the lists always (v2_frames.V2Frames, and build_mix for Bridge); v1 never reads them.

  episode_faults.csv     source, episode, split, fault, n_rows, set, detail. Without an episode the row names a whole community set
  fractal_failures.csv   the same for Fractal's episodes whose reward is 0 (fractal_rewards.py makes it)

What a fault does:
  DROP          the episode leaves: duplicate (detail: the copy that stays, the validation one if there is one), dark, wrong_text,
                state_jump, staged_failure, wrong_rate, simulator, policy_test, gripper_reading, no_reward
  bad_phrase    one instruction of the episode leaves (detail: its text): two phrases of a DROID episode that say opposite things, a
                second MolmoAct phrase that ends at the grasp. The episode leaves when no phrase is left
  no_wrist      the wrist picture is frozen or shows the scene: the episode has no wrist view
  stale_start   its first rows (detail: how many) show the scene before the reset: they are cut, so no past frame shows them either

A row holds only while the store's episode of that number has n_rows rows: after another packing the number names another episode.
Such rows do nothing, and the loader says so (quality_problems: train.py does not start).

Two rules by the episode table itself: bridge_ivy keeps only episodes whose text the labeller was sure of and that finish (weak_label),
and Bridge's texts lose the names of its scenes (scene_text; scene_reasoning for its reasoning labels).

  python episode_faults.py <datasets/v2>      what the lists do to the stores there
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = (HERE / "episode_faults.csv", HERE / "fractal_failures.csv")
DROP = ("duplicate", "dark", "wrong_text", "state_jump", "staged_failure", "wrong_rate", "simulator", "policy_test", "gripper_reading",
        "no_reward")
FAULTS = (*DROP, "bad_phrase", "no_wrist", "stale_start")
IVY_CONFIDENCE = 0.85          # bridge_ivy: a text below this is wrong too often (the audit read 205 of them)

# Bridge: the scene's code name went into the text ("put knife in pot cardboard fence", "open small4fbox flaps")
_SCENE = ((re.compile(r"\s*\bcardboard fence\b"), ""), (re.compile(r"\b(small|large|white|brown)\d+fbox\b"), r"\1 box"))

_ECHO = re.compile(r"\b(pot|board|bottle|plate) cardboard fence\b")          # the words before the name in the instructions that have it
REASON_TEXTS = ("memory_in", "think", "subtask", "memory_out", "motion", "latest_subtask")


@lru_cache(8)
def _read(files) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["fault"] not in FAULTS:
                    raise ValueError(f"{f}: unknown fault {r['fault']!r}")
                out.setdefault(r["source"], []).append(dict(
                    episode=int(r["episode"]) if r["episode"] else None, fault=r["fault"], n_rows=int(r["n_rows"] or 0),
                    set=r.get("set") or "", detail=r.get("detail") or ""))
    return out


def rows(source: str) -> list[dict]:
    return _read(tuple(FILES)).get(source, [])


class Faults:
    """What the lists say about one packed store. n_rows: {episode: rows as packed}; sets: {episode: set} of a community store.
    drop {episode: fault}, phrases {episode: texts that leave}, no_wrist {episode}, stale {episode: rows to cut};
    unknown: how many listed episodes this store has with another length, or does not have though its numbers go further (a
    small pack of the first episodes just has fewer)."""

    def __init__(self, source: str, n_rows: dict[int, int], sets: dict[int, str] | None = None):
        self.drop: dict[int, str] = {}
        self.phrases: dict[int, set] = {}
        self.no_wrist: set[int] = set()
        self.stale: dict[int, int] = {}
        self.listed, unknown = 0, set()
        top = max(n_rows, default=-1)
        by_set: dict[str, list[int]] = {}
        for e, s in (sets or {}).items():
            by_set.setdefault(s, []).append(e)
        for r in rows(source):
            e = r["episode"]
            if e is None:                             # a whole set, by its name: any packing
                here = by_set.get(r["set"], [])
            elif n_rows.get(e) == r["n_rows"] and (not r["set"] or sets is None or sets.get(e) == r["set"]):
                here = [e]
            else:
                unknown |= {e} if e <= top else set()
                continue
            for e in here:
                if r["fault"] == "bad_phrase":
                    self.phrases.setdefault(e, set()).add(r["detail"])
                elif r["fault"] == "no_wrist":
                    self.no_wrist.add(e)
                elif r["fault"] == "stale_start":
                    self.stale[e] = int(r["detail"])
                else:
                    self.drop.setdefault(e, r["fault"])
        self.listed = len({r["episode"] for r in rows(source)} - {None})
        self.unknown = len(unknown)


def weak_label(completed, confidence) -> bool:
    """bridge_ivy: the labeller was unsure of its text, or saw the task unfinished."""
    return completed != "yes" or not float(confidence or 0) >= IVY_CONFIDENCE


def scene_text(text: str) -> str:
    """A Bridge instruction without the names of its scenes ("" if nothing else was in it)."""
    if "cardboard fence" not in text and "fbox" not in text:
        return text
    for p, to in _SCENE:
        text = p.sub(to, text)
    return " ".join(text.split())


def scene_reasoning(rows: list[dict]) -> tuple[list[dict], set[int]]:
    """Bridge's reasoning labels without the names of its scenes: (the rows, the episodes that leave). A name repeated from the instruction
    goes ("[ ] put knife in pot cardboard fence"). In other episodes the labeller took it for a thing, mostly the goal ("topple the metal
    pot onto the cardboard fence"), while the task shown is "topple metal pot": they give no reasoning. The rows given do not change."""
    box, name = _SCENE[1]
    out, lost = [], set()
    for r in rows:
        new = {}
        for k in REASON_TEXTS:
            t = r.get(k)
            if t and ("fence" in t or "fbox" in t):
                new[k] = t = box.sub(name, _ECHO.sub(r"\1", t))
                if re.search(r"\bfence\b", t, re.I):
                    lost.add(int(r["episode_index"]))
        out.append(dict(r, **new) if new else r)
    return [r for r in out if int(r["episode_index"]) not in lost], lost


def bridge(table, split: str) -> tuple[dict[int, str], dict[str, str]]:
    """({episode: fault} to leave out, {text: the text to show}) of Bridge's episodes with an instruction in one split. table: its
    episode_table.parquet. Its numbers are the dataset's own; the length is checked all the same."""
    import pyarrow.parquet as pq
    t = pq.read_table(table, columns=["episode_index", "length", "src", "split", "has_instruction", "instruction"],
                      filters=[("split", "=", split), ("src", "=", "bridge_teleop"), ("has_instruction", "=", True)])
    n = dict(zip(t["episode_index"].to_pylist(), t["length"].to_pylist()))
    drop = Faults("bridge", n).drop
    show = {x: y for x in set(t["instruction"].to_pylist()) if (y := scene_text(x or "")) != (x or "")}
    for e, x in zip(t["episode_index"].to_pylist(), t["instruction"].to_pylist()):
        if x in show and not show[x]:
            drop.setdefault(e, "no_text")
    return drop, {x: y for x, y in show.items() if y}


def main():
    import collections
    import sys
    import pyarrow.parquet as pq
    root = Path(sys.argv[1])
    for s in sorted(_read(tuple(FILES))):
        p = root / s / "meta" / "episodes.parquet"
        if not p.exists():
            continue
        t = pq.read_table(p)
        eps = t["episode"].to_pylist()
        f = Faults(s, dict(zip(eps, t["n_rows"].to_pylist())), dict(zip(eps, t["set"].to_pylist())) if "set" in t.column_names else None)
        print(f"{s}: {len(f.drop):,} of {len(eps):,} episodes leave {dict(collections.Counter(f.drop.values()))}; phrases off {len(f.phrases):,}, "
              f"no wrist {len(f.no_wrist):,}, stale starts {len(f.stale):,}" + (f"; {f.unknown:,} listed episodes are not here" if f.unknown else ""))


if __name__ == "__main__":
    main()
