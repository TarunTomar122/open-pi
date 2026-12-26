"""Do the reasoning labels say what the sensors say? A check of the one-arm sources; it only reads.

A label comes from pictures, and a shut gripper in a picture can look full or empty. The packed state settles it on most robots: jaws that
stand still wider than their command are stopped by something. For every labelled keyframe this works out what the jaws do and how far the arm
has gone since they shut, and lists the texts (as the loaders clean them) that say otherwise:

  held, jaws open      something is held, and the jaws are open
  held, jaws empty     something is held, and the jaws are shut on nothing: they have not opened yet for the first grasp, or let go of a
                       thicker thing here before
  empty, jaws hold     the gripper is empty, and the jaws are stopped on something
  shut, said open      the gripper is open, and it is shut
  open, said shut      the gripper is closed, and it is open
  lifted too early     the object is lifted or carried, and the arm has not moved since the jaws shut on it
  let go too late      let go now, and the jaws let go a while ago (in the thinks; counted apart where the words are the cleaner's own)

  python reason_sensors.py [--root <root>] --sources so100_v1,droid [--out flags.json] [--drops]

--drops writes dropped_steps.json beside each label file: the task steps with a think of the four serious kinds (serious()). Run v2's loader and
reason_more.py export then leave their reasoning out (reason_ends.drop_steps); the label files stay as they are, and run v1 never reads the list.

Rows near a change of the jaws are left out (sure()), and so is what the sensors cannot tell: FMB's and Fractal's jaws read as open or shut
only, so nothing is said there about shut jaws that may hold something. A wrong object or a wrong place is not seen.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

EMPTY, GAP, STEADY = 0.07, 0.05, 0.03          # jaw opening, 0 shut and 1 the widest: as good as shut; wider than the command; standing still
THICK, WIDEST = 0.12, 0.9                      # a thing this wide cannot sit in shut jaws; jaws this wide have not shut at all
AT, NEAR = dict(joint=12.0, eef=0.015), dict(joint=30.0, eef=0.05)       # how far the arm is from a spot: degrees of the joint that differs most, metres
LATE_S = 0.8                                   # let go this long ago is over
ONLY_OPEN_OR_SHUT = ("google_fractal", "franka_fmb")

_G = r"\{?(?:gripper|fingers|jaws)\}?"
_SPLIT = re.compile(r"(?<=[.;!?])\s+")
_MAYBE = re.compile(r"\b(?:if|until|once|before|after|when|will|should|about to|ready to|prepar\w+|must|next (?:frame|step)|to (?:close|open|grasp|release))\b", re.I)
_BARE = re.compile(rf"{_G}[^.;,]*?\b(?:is|are|remains?|stays?|and)\s+(?:(?:now|still|closed|open|shut|but|and)\s+)*empty\b|\bempty\s+(?:closed\s+|open\s+)?{_G}|"
                   rf"{_G}\s+(?:(?:still|now|is|closed|and|but)\s+)*(?:holds?|holding|grips?|carries)\s+nothing\b|\bnothing\s+(?:is\s+)?(?:held|in\s+the\s+{_G})", re.I)
# "open gripper" alone is an action, or the start of one
_OPEN = re.compile(rf"\b(?:the|an|its|with|now)\s+(?:\w+\s+)?open\s+{_G}|{_G}\s+(?:(?:is|are|remains?|stays?|now|still|fully|wide)\s+)+open\b", re.I)
_CLOSED = re.compile(rf"\b(?:closed|shut)\s+{_G}|{_G}\s+(?:(?:is|are|remains?|stays?|now|still|fully)\s+)+(?:closed|shut)\b", re.I)
_LIFTED = re.compile(r"\b(?:lifted|raised|picked up|carried)\b|\boff the (?:\w+ )?(?:table|desk|counter|mat|surface|floor)\b|\b(?:carries|carrying|lifts|lifting)\b", re.I)
_NOT_YET = re.compile(r"\b(?:not|never|yet|nothing|no longer|still on|lift (?:it|the)|to lift|ready|begin\w*|start\w*|keep|continue)\b|n't", re.I)
_RELEASE = re.compile(rf"^\W*(?:now\s+)?(?:release|let\s+go|drop\s+(?:it|the)|open\s+the\s+{_G})\b(?!\s+(?:is|was|done|succe\w+|confirm\w+|complete\w*|worked))", re.I)
_CLEANERS = re.compile(r"^\W*let go and move clear of\b", re.I)          # reason_ends.act's words, not the labeller's
_STAYS = re.compile(r"\bhold(?:s|ing)\b[^.;]*\b(?:door|drawer|lid|cabinet)\b|\bheld\s+(?:\w+\s+)?(?:still|open|clear|position|steady|stationary|above|near|over|at)\b|\bhold(?:s|ing)?\s+(?:above|near|over|at|here|clear|it\s+open)\b", re.I)


def sentences(text: str | None) -> list[str]:
    return [x for x in _SPLIT.split((text or "").strip()) if x]


def far(a, b, kind: str) -> float:
    return float(np.abs(a[:4] - b[:4]).max()) if kind == "joint" else float(np.linalg.norm(a[:3] - b[:3]))


def stretches(S: np.ndarray, o: np.ndarray, cmd: np.ndarray, kind: str, widths: bool) -> list[dict]:
    """The stretches of rows with the command shut: a, z (the first open row, or the length), held (True: stopped on something; False: shut on
    nothing for certain; None: cannot tell), settle (the first row the jaws stand still in)."""
    shut, n, out, r = cmd < 0.5, len(o), [], 0
    while r < n:
        if not shut[r]:
            r += 1
            continue
        z = r
        while z < n and shut[z]:
            z += 1
        k = np.arange(r, z)
        still = np.array([any(0 <= i + d < n and abs(o[i] - o[i + d]) < STEADY for d in (-1, 1)) for i in k])
        on = k[still & (o[k] >= EMPTY) & (o[k] < WIDEST) & (o[k] - cmd[k] >= GAP)]
        down = k[still & (o[k] < EMPTY)]
        x = dict(a=r, z=z, held=None, settle=int(down[0]) if len(down) else z, width=0.0)
        if widths and len(on) >= 2 and len(on) >= len(down):
            x.update(held=True, settle=int(on[0]), width=float(np.median(o[on])))
        elif len(down):
            last = out[-1] if out else None
            if widths and last and last["held"] and last["width"] >= THICK and far(S[r], S[last["z"]], kind) <= NEAR[kind]:
                x["held"] = False                                      # shut again where it let go
        out.append(x)
        r = z
    if len(out) > 1 and out[0]["a"] == 0 and out[0]["held"] is None and out[0]["settle"] < out[0]["z"] and out[1]["held"]:
        out[0]["held"] = False                                         # shut from the start, then opened to take something: before that, empty
    return out


def sure(cs: list[dict], o: np.ndarray, cmd: np.ndarray, r: int, wide: float = 2 * EMPTY) -> str | None:
    """What the jaws do at row r and at the rows beside it: "open", "held", "empty", "shut" (perhaps on something thin), or None near a change.
    wide: the opening from which open jaws have let go. cmd: in the opening's units; "open" jaws that stay wider than it sit on something wide."""
    n = len(o)

    def one(i):
        c = next((c for c in cs if c["a"] <= i < c["z"]), None)
        if c is None:
            return "open" if o[i] >= wide and o[i] - cmd[i] < GAP else None
        if i < c["settle"]:
            return None
        return "held" if c["held"] and o[i] >= EMPTY else "empty" if c["held"] is False and o[i] < EMPTY else "shut" if o[i] < EMPTY else None
    got = {one(i) for i in (r - 1, r, r + 1) if 0 <= i < n}
    return got.pop() if len(got) == 1 else None


def against(text: str | None, jaws: str, moved: float | None, open_s: float | None, kind: str, held_claims) -> list[tuple[str, str]]:
    """[(the kind of contradiction, the sentence)] of one text. moved: how far the arm is from where the jaws shut, on "held" rows.
    open_s: for how long the jaws have been open (or shut on nothing) since they let go of something, or None."""
    out = []
    for x in sentences(text):
        if _MAYBE.search(x):
            hold = bare = said = False
        else:
            hold, bare, said = bool(held_claims(x)) and not _STAYS.search(x), bool(_BARE.search(x)), True
        if jaws in ("open", "empty") and hold:
            out.append((f"held, jaws {jaws}", x))
        elif jaws == "held" and bare:
            out.append(("empty, jaws hold", x))
        elif said and jaws in ("held", "empty", "shut") and _OPEN.search(x) and not _CLOSED.search(x):
            out.append(("shut, said open", x))
        elif said and jaws == "open" and _CLOSED.search(x) and not _OPEN.search(x):
            out.append(("open, said shut", x))
        elif said and jaws == "held" and moved is not None and moved <= AT[kind] and _LIFTED.search(x) and not _NOT_YET.search(x):
            out.append(("lifted too early", x))
        elif jaws in ("open", "empty") and open_s is not None and open_s >= LATE_S and _RELEASE.search(x):
            out.append(("let go too late" + (", cleaner's words" if _CLEANERS.search(x) else ""), x))
    return out


def episodes(V, source: str, root, want: dict[int, set], shards):
    """(episode, rate, state, jaw opening, command in force) of the wanted episodes, from the packed store's numbers (no pictures)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    src = V.store(source, root)
    prof = V.profile_for(json.load(open(src / "meta" / "info.json"))["embodiment"])
    stats = src / "meta" / "stats.json"
    low = set(json.load(open(stats)).get("gripper_low_open") or ()) if stats.exists() else set()
    meta = {e["episode"]: e for e in pq.read_table(src / "meta" / "episodes.parquet").to_pylist() if e["episode"] in want}
    scales, wide = V.gripper_scales(src), 0.5 / prof["open_at"] if prof.get("open_at") else 1.0
    for shard in sorted(shards):
        t = pq.read_table(src / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "row", "state", "action"])
        t = t.filter(pc.is_in(t["episode"], pa.array(sorted(want), t["episode"].type))).sort_by([("episode", "ascending"), ("row", "ascending")])
        ep = t["episode"].to_numpy()
        S, A = (t[k].combine_chunks().flatten().to_numpy().reshape(len(t), -1).astype(np.float64) for k in ("state", "action"))
        for e in np.unique(ep).tolist():
            i, m = np.flatnonzero(ep == e), meta[e]
            key = m.get("stats_key") or source
            s, a = V.scaled(S[i], A[i], prof, scales.get(key), key in low)
            yield e, m["fps"] / m["step"], s, s[:, 6] / wide, np.r_[a[0, 6], a[:-1, 6]], wide


def check(V, source: str, root, path: Path, count: collections.Counter) -> list[dict]:
    """The flags of one source's labels: episode, frame, column, kind, the sentence, what the jaws do."""
    import reason_ends as ends
    keep = ["episode_index", "frame", "image_shard", "image_offset", "image_size", "is_task", "instruction", "subtask", "think", "memory_out", "motion"]
    rows, by = ends.load_clean(path, keep), collections.defaultdict(list)
    for r in rows:
        by[r["episode_index"]].append(r)
    prof = json.load(open(V.store(source, root) / "meta" / "info.json"))["embodiment"]
    kind, widths, out = V.profile_for(prof)["moves"], prof not in ONLY_OPEN_OR_SHUT, []
    for e, rate, S, o, cmd, wide in episodes(V, source, root, {k: set() for k in by}, {r["image_shard"] for r in rows}):
        if o.min() < -0.5 or o.max() > 2:
            count["rows of episodes with unknown jaw units"] += len(by[e])
            continue
        # the command's 0.5 is where the gripper counts as open; the gap is taken in the opening's own units
        near = cmd / wide
        cs = stretches(S, o, np.where(cmd < 0.5, near, cmd), kind, widths)
        for r in by[e]:
            f = r["frame"]
            if f >= len(o):
                continue
            jaws = sure(cs, o, near, f, 2 * EMPTY if kind == "joint" else V.OPEN_JAWS)      # SO-100 arms open only as far as the task needs
            count["rows"] += 1
            count["steps"] += bool(r["is_task"])
            count[f"jaws {jaws or 'not sure'}"] += 1
            # the label prompt said "open (nothing held in this frame)" here
            count["called open, but stopped on something wide"] += int(kind == "joint" and cmd[f] >= 0.5 and 0 < f < len(o) - 1 and all(
                o[i] - near[i] >= GAP and abs(o[i] - o[i - 1]) < STEADY for i in (f, f + 1)))
            if jaws is None:
                continue
            count["steps checked"] += bool(r["is_task"])
            now = next((c for c in cs if c["a"] <= f < c["z"]), None)
            gone = [c for c in cs if c["z"] <= f and c["held"] is not False]
            moved = max(far(S[k], S[now["settle"]], kind) for k in range(now["settle"], f + 1)) if jaws == "held" else None
            since = (f - gone[-1]["z"]) / rate if gone else None
            for col in ("think", "motion", "memory_out"):
                if col != "motion" and not r["is_task"]:
                    continue
                text = (r[col] or "").replace("<memory>", "").strip().split("\n")[0] if col == "memory_out" else r[col]
                for what, x in against(text, jaws, moved, since if col == "think" else None, kind, V.held_claims)[:1]:
                    count[f"{col}: {what}"] += 1
                    out.append(dict(source=source, episode=e, frame=f, column=col, kind=what, sentence=x, jaws=jaws, opening=round(float(o[f]), 3),
                                    task=bool(r["is_task"])))
    flagged = {(x["episode"], x["frame"]) for x in out if x["column"] == "think" and not x["kind"].endswith("cleaner's words")}
    count["steps with a flagged think"] = len(flagged)
    count["episodes"], count["episodes with a flagged think"] = len(by), len({e for e, _ in flagged})
    return out


def serious(x: dict) -> bool:
    """A flag whose step loses its reasoning: a think that says open while the jaws hold something, lifted before the arm rose, held while the
    jaws are empty, or empty while they hold something."""
    return x["column"] == "think" and (x["kind"] in ("lifted too early", "held, jaws empty", "empty, jaws hold") or x["kind"] == "shut, said open" and x["jaws"] == "held")


def drop_list(flags: list[dict]) -> dict:
    """The flags as the DROPPED file of reason_ends: {episode: {frame: {"kind", "says"}}}."""
    out = {}
    for x in sorted(filter(serious, flags), key=lambda x: (x["episode"], x["frame"])):
        out.setdefault(str(x["episode"]), {})[str(x["frame"])] = {"kind": "open, jaws hold" if x["kind"] == "shut, said open" else x["kind"], "says": x["sentence"]}
    return out


def main():
    import reason_ends as ends
    import reason_v2 as V
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--run", default="off")
    ap.add_argument("--out", type=Path, help="the flags, as JSON")
    ap.add_argument("--drops", action="store_true", help="write dropped_steps.json beside each label file")
    args = ap.parse_args()
    found = []
    for s in args.sources.split(","):
        count = collections.Counter()
        path = V.out_root(args.root) / s / f"label-{args.run}" / "reasoning.parquet"
        flags = check(V, s, args.root, path, count)
        found, listed = found + flags, drop_list(flags)
        count["steps to drop"] = sum(map(len, listed.values()))
        if args.drops:
            V.atomic_write_json(path.with_name(ends.DROPPED), listed)
        print(json.dumps({"source": s, **dict(sorted(count.items()))}), flush=True)
    if args.out:
        args.out.write_text(json.dumps(found))


if __name__ == "__main__":
    main()
