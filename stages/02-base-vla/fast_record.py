"""What a FAST tokenizer was fitted on, written into its tokenizers.json ("fitted_on") and compared with the run at start
(train.py): the robot tags, the chunk steps FAST covers, the action clip and scale, whether the SO-100 targets are relative and the
five degrees that scale them, and a hash of each source's action statistics. A tokenizer fitted under other settings still gives codes, so nothing else would notice
(V2.md, section 2). Only the standard library is used: the v2 loader and the policy servers import it too."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SETTINGS = dict(tags="OPI_V2_TAGS", fast_steps="OPI_V2_FAST_STEPS", action_clip="--action-clip", action_scale="OPI_V2_ACTION_SCALE",
                so100_relative="OPI_V2_SO100_RELATIVE", so100_scale="OPI_V2_SO100_SCALE")
BEFORE = dict(action_scale="range")        # what a record from before the setting (26 December) means


def digest(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def stats_hash(stats: dict, relative_scales: dict | None = None) -> str:
    """A v2 store's stats.json: only what scales an action (the state's part, the counts and the texts may change).
    relative_scales: the scales of SO-100's relative targets, which are made at load time (V2Frames.rel_scale)."""
    return digest(dict(dict(load_time=relative_scales) if relative_scales else {},
                       keys={k: {q: e["action"][q] for q in ("p01", "p99")} for k, e in stats["keys"].items()},
                       fallback=stats.get("fallback", {}), relative=stats.get("relative"),
                       gripper=stats.get("gripper_action")))


def key_hashes(stats: dict) -> dict[str, str]:
    """The same by statistics entry, {entry or fallback name: hash}: what scales the actions of that entry's episodes. A policy
    server compares the one it serves, so a set added to a store later does not count against the others."""
    fall, rel = stats.get("fallback", {}), stats.get("relative")
    out = {}
    for k in {**stats["keys"], **fall}:
        e = stats["keys"][fall.get(k, k)]["action"]
        r = None if rel is None else {**rel, "keys": rel["keys"].get(k) or rel["keys"].get(stats.get("source"))}
        out[k] = digest(dict(action={q: e[q] for q in ("p01", "p99")}, relative=r, gripper=stats.get("gripper_action")))
    return out


def bridge_hash(norm) -> str:
    """Bridge's, from loader.Normaliser: another hash under another scale."""
    return digest([norm.a_lo.tolist(), norm.a_hi.tolist()])


def files_hash(folder) -> dict[str, str]:
    """{file: hash} of a refit folder: tokenizers.json and every file of the tokenizers it names. "fitted_on" says what a tokenizer
    was fitted on, not which codes it gives: another fit on the same chunks has the same record. {} without a folder."""
    if folder is None:
        return {}
    folder, out = Path(folder), {}
    names = {r["tokenizer"] for r in json.loads((folder / "tokenizers.json").read_text())["robots"].values()}
    for f in [folder / "tokenizers.json", *sorted(p for n in sorted(names) for p in (folder / n).rglob("*") if p.is_file())]:
        rel = f.relative_to(folder)
        if not any(x.startswith((".", "__")) for x in rel.parts):      # no cache or half-copied file
            out[rel.as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    return out


def changed_files(was: dict, now: dict) -> list[str]:
    """The files that differ between two files_hash records, in words."""
    return [f"{k} is {'new' if k not in was else 'gone' if k not in now else 'another'}" for k in sorted({*was, *now}) if was.get(k) != now.get(k)]


def problems(fitted: dict | None, run: dict) -> list[str]:
    """Why a tokenizer fitted on `fitted` must not be used by a run with the settings `run` (dict(tags, fast_steps,
    action_clip, action_scale, so100_relative, so100_scale, stats={source: hash}); a setting the run does not have is left out of it)."""
    if not fitted:
        return ["tokenizers.json does not say what it was fitted on (made before 25 December)"]
    fitted, run = {**BEFORE, **fitted}, {**BEFORE, **run}
    out = [f"{name}: fitted with {fitted.get(k)}, the run has {run[k]}" for k, name in SETTINGS.items()
           if k in run and fitted.get(k) != run[k]]
    have = fitted.get("stats", {})
    new = sorted(s for s in run["stats"] if s not in have)
    other = sorted(s for s in run["stats"] if s in have and have[s] != run["stats"][s])
    if new:
        out.append(f"not in the fit: {', '.join(new)}")
    if other:
        out.append(f"other action statistics now than in the fit: {', '.join(other)}")
    return out
