# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0"]
# ///
"""P14 sessions, part 2: rebuild the Bridge recording sessions and say which episodes follow on from which.

Inputs: what p14_sessions_fetch.py wrote (trajs.jsonl, obs.jsonl, images/), the ECoT label file
(R2) and, if present, the P3 join (derived/join/ipec_to_ecot.parquet).

1. Raw trajectory -> ECoT key. ECoT keys every episode by the converted file
   <source>/.../<task>/<NN>/{train,val}/out.npy and a place in it. The conversion merged all the
   sessions under <NN>/ into one file and shuffled them, and drew its validation tenth at random,
   so the place in the file says nothing about the recording order (checked on the first folders:
   traj2, traj5, traj8 of one session became episodes 2, 1, 11). We match by content inside each
   folder: ECoT n_steps = raw steps - 1, and ECoT's move primitives, recomputed from the raw arm
   states (p3_join.ipec_primitives), agree exactly at offset 0; the instruction must agree too.
   Some bridge_data_v1 folders also dropped the first raw step (n_steps = raw steps - 2, offset 1);
   see match() for the details and the near-match fallback.
   ECoT key -> our store's episode_index then comes from the P3 join.
2. Links. Inside a session, traj<i> is followed by traj<i+1>. For each such pair we keep the gap
   between A's last and B's first time stamp, the arm distance (position in metres, largest
   rotation change in radians, gripper change) and, where both frames were fetched, an image
   change score on A's last and B's first camera frame: p13_chains.change with a wider arm mask,
   the share of non-arm cells whose brightness changed.
3. Classes for the link from an episode to the next:
     continuous    same session, the arm did not move (< 1 cm, < 0.05 rad), and the scene did not
                   change (or was not checked)
     arm_jump      same session, the arm moved, the scene did not change (or was not checked)
     scene_change  same session, but the image check says the scene changed: a reset by hand
     repeat        same session, and the next episode has the same instruction: almost always the
                   same task again after a reset by hand (bridge_data_v1 is recorded this way), which
                   the image check often misses when only one small object moved back
     end           the last episode of its session (a cut)
     missing       the next trajectory number is absent from the zip, or its states failed to load
   A chain is a run of episodes joined by continuous links ("strict"), by continuous and arm_jump
   links ("loose"), or by those links where each unchecked one survives with the checked share of
   its source and arm class ("estimated", see estimated_test).

Outputs, in derived/sessions/:
  sessions.parquet   one row per raw teleoperated trajectory (columns in SCHEMA)
  report.json        the numbers in docs/pilots/2026-12-21-sessions-and-licences.md
  image_keys.txt     the frames still to fetch (rerun p14_sessions_fetch.py images, then this)
  sheets/chain_XX.png  example chains: first and last frame of every episode, with the instructions
  image_check_sheet.png  48 checked links sorted by image score, to judge the threshold

Run from the repo root:
  uv run stages/00-set-the-table/data/p14_sessions.py
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import time
from pathlib import Path

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from common import ECOT_FILE, Paths, atomic_write_json, banner, ecot_key, normalise_instruction, write_parquet

ARM_POS = 0.01        # metres
ARM_ROT = 0.05        # radians
MAX_CHANGE = 0.05     # share of changed cells above which the scene counts as changed
ARM_GROW = 6          # cells the dark-arm mask grows by (p13_chains uses 2; see below)
MEASURED = ("continuous", "arm_jump", "scene_change", "repeat")   # links with a next episode to compare
SAMPLE_PAIRS = 5000   # links that get the image check, stratified by source and arm class
N_SHEETS = 10
SEED = 0

SCHEMA = pa.schema([
    ("raw_key", pa.string()),          # <source>/.../<YYYY-MM-DD_HH-MM-SS>/traj<i>
    ("session_id", pa.string()),       # the timestamped folder
    ("source", pa.string()),           # bridge_data_v2, bridge_data_v1, rss, icra, flap
    ("order", pa.int32()),             # the trajectory number inside the session
    ("n_steps", pa.int32()),           # raw steps (ECoT n_steps + 1, IPEC length + 2)
    ("instruction", pa.string()),      # first line of lang.txt
    ("ecot_key", pa.string()),         # <rel path>#<episode id>, or null if unmatched
    ("tfds_split", pa.string()),       # train (in our store) or val (not in our store)
    ("episode_index", pa.int64()),     # our store's episode, from the P3 join; null if not joined
    ("t_start", pa.float64()),         # unix time of the first and last step
    ("t_end", pa.float64()),
    ("link_next", pa.string()),        # continuous, arm_jump, scene_change, end, missing
    ("gap_s", pa.float32()),           # next episode's first time stamp minus this one's last
    ("arm_dist_m", pa.float32()),      # end-effector position change across the gap
    ("arm_rot_rad", pa.float32()),     # largest rotation change across the gap
    ("grip_change", pa.float32()),
    ("image_change", pa.float32()),    # p13_chains.change, null if not checked
])


def sdir(paths: Paths) -> Path:
    return paths.root / "derived" / "sessions"


def load_raw(d: Path):
    trajs = {f"{r['dir'][4:]}/traj{r['t']}": r for r in map(json.loads, open(d / "trajs.jsonl"))}
    obs = {}
    for line in open(d / "obs.jsonl"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" not in r:
            obs[r["key"]] = r
    return trajs, obs


def raw_prims(states) -> tuple:
    from p3_join import ipec_primitives
    s = np.asarray(states, np.float32)
    return tuple(ipec_primitives(np.insert(s, 6, 0, axis=1)))      # raw full_state has no padding number


def load_ecot(paths: Paths):
    """Teleoperated ECoT episodes, train and val: folder -> [(key, split, n_steps, instruction, prims)]."""
    t0 = time.time()
    raw = orjson.loads((paths.raw_ecot / ECOT_FILE).read_bytes())
    out = collections.defaultdict(list)
    for abs_path, eps in raw.items():
        tail = abs_path.split("bridge_data_all/", 1)[1]
        if not tail.startswith("numpy_256/"):
            continue                                               # scripted episodes have no raw session
        rel = tail[len("numpy_256/"):]
        folder, split, _ = rel.rsplit("/", 2)
        for ep_id, e in eps.items():
            m = e["metadata"]
            out[folder].append((ecot_key(rel, int(ep_id)), split, int(m["n_steps"]), m["language_instruction"],
                                tuple(e["features"]["move_primitive"])))
    del raw
    print(f"   ECoT: {sum(map(len, out.values())):,} teleoperated episodes in {len(out):,} folders, {time.time() - t0:.0f} s",
          flush=True)
    return out


def match(trajs, obs, ecot):
    """raw key -> (ECoT key, split). Inside each folder: same n_steps, same primitives, same instruction."""
    by_folder = collections.defaultdict(list)
    for k in trajs:
        by_folder["/".join(k.split("/")[:-2])].append(k)
    # The last primitive uses the last raw state, which the conversion sometimes changed (about 7% of
    # episodes differ there and nowhere else), so it is left out of the exact key. Episodes that still
    # find nothing take the candidate with the same length and instruction whose primitives agree
    # best, if that agreement is at least 90% and no other candidate ties with it ("near").
    out, stats, used = {}, collections.Counter(), set()
    for folder, keys in by_folder.items():
        idx, by_ni = collections.defaultdict(list), collections.defaultdict(list)
        for key, split, n, ins, prims in ecot.get(folder, []):
            ni = (n, normalise_instruction(ins))
            idx[ni + (prims[:max(0, n - 3)],)].append((key, split))
            by_ni[ni].append((key, split, prims))
        late = []
        for k in sorted(keys, key=lambda k: (k.rsplit("/", 1)[0], int(k.rsplit("traj", 1)[1]))):
            o = obs.get(k)
            if o is None:
                stats["no_states"] += 1
                continue
            n, ins = len(o["t"]), normalise_instruction(o["lang"].split("\n")[0])
            p = raw_prims(o["s"])
            # Most folders kept every raw step but the last (ECoT n_steps = raw steps - 1, offset 0);
            # some bridge_data_v1 folders also dropped the first (n_steps = raw steps - 2, offset 1).
            tries = [((n - 1, ins), p), ((n - 2, ins), p[1:])]
            c = []
            for ni, q in tries:
                c = [x for x in idx.get(ni + (q[:-1],), []) if x[0] not in used]
                if c:
                    stats["drop_first" if ni[0] == n - 2 else "drop_last"] += 1
                    break
            if not c:
                late.append((k, tries))
                continue
            stats["exact" if len(c) == 1 else "exact_tie"] += 1
            out[k] = c[0]                  # identical twins are interchangeable; each ECoT key is used once
            used.add(c[0][0])
        for k, tries in late:
            sc = sorted(((sum(a == b for a, b in zip(q, prims)) / max(1, len(q)), key, split)
                         for ni, q in tries for key, split, prims in by_ni.get(ni, []) if key not in used), reverse=True)
            if sc and sc[0][0] >= 0.9 and (len(sc) == 1 or sc[1][0] < sc[0][0]):
                stats["near"] += 1
                out[k] = (sc[0][1], sc[0][2])
                used.add(sc[0][1])
            else:
                stats["unmatched"] += 1
    return out, stats


def angle_diff(a, b):
    return np.abs((np.asarray(b) - np.asarray(a) + np.pi) % (2 * np.pi) - np.pi)


def change(a: np.ndarray, b: np.ndarray) -> float:
    """p13_chains.change with a wider arm mask. Across a gap the arm often moves far, and with the
    mask grown by only 2 cells its edges and shadow count as scene changes: by eye on 30 arm jumps
    in bridge_data_v2, growing it by 6 cells and cutting at 0.05 misread 4 pairs instead of 8."""
    from p13_chains import DARK, STEP, gray64, grow
    ga, gb = gray64(a), gray64(b)
    keep = ~grow((ga < DARK) | (gb < DARK), ARM_GROW)
    return float(((np.abs(ga - gb) > STEP) & keep).sum() / max(1, keep.sum()))


def image_change(d: Path, a: str, b: str):
    from PIL import Image
    pa_, pb = d / "images" / a / "last.jpg", d / "images" / b / "first.jpg"
    if not (pa_.exists() and pb.exists()):
        return None
    ia = np.asarray(Image.open(pa_).convert("RGB").resize((256, 256)))   # the store's frame size
    ib = np.asarray(Image.open(pb).convert("RGB").resize((256, 256)))
    return change(ia, ib)


def build_rows(d: Path, trajs, obs, matched, join):
    sessions = collections.defaultdict(dict)
    for k in trajs:
        s, t = k.rsplit("/", 1)
        sessions[s][int(t[4:])] = k
    rows = []
    for s, members in sessions.items():
        for i in sorted(members):
            k = members[i]
            o = obs.get(k)
            ek, split = matched.get(k, (None, None))
            r = dict(raw_key=k, session_id=s, source=s.split("/")[0], order=i,
                     n_steps=len(o["t"]) if o else trajs[k]["nimg"], instruction=o["lang"].split("\n")[0].strip() if o else None,
                     ecot_key=ek, tfds_split=split, episode_index=join.get(ek) if ek else None,
                     t_start=o["t"][0] if o else None, t_end=o["t"][-1] if o else None,
                     link_next=None, gap_s=None, arm_dist_m=None, arm_rot_rad=None, grip_change=None, image_change=None)
            nk = members.get(i + 1)
            if i == max(members):
                r["link_next"] = "end"
            elif nk is None or o is None or nk not in obs:
                r["link_next"] = "missing"
            else:
                a, b = np.asarray(o["s"][-1]), np.asarray(obs[nk]["s"][0])
                r["gap_s"] = obs[nk]["t"][0] - o["t"][-1]
                r["arm_dist_m"] = float(np.linalg.norm(b[:3] - a[:3]))
                r["arm_rot_rad"] = float(angle_diff(a[3:6], b[3:6]).max())
                r["grip_change"] = float(abs(b[6] - a[6]))
                r["image_change"] = image_change(d, k, nk)
                arm_ok = r["arm_dist_m"] < ARM_POS and r["arm_rot_rad"] < ARM_ROT
                same = normalise_instruction(o["lang"].split("\n")[0]) == normalise_instruction(obs[nk]["lang"].split("\n")[0])
                if same and o["lang"].strip():
                    r["link_next"] = "repeat"
                elif r["image_change"] is not None and r["image_change"] > MAX_CHANGE:
                    r["link_next"] = "scene_change"
                else:
                    r["link_next"] = "continuous" if arm_ok else "arm_jump"
            rows.append(r)
    return rows


def chains(rows, ok):
    """Runs of episodes joined by links that pass ok (a set of classes, or a test on the row)."""
    if isinstance(ok, set):
        classes = ok
        ok = lambda r: r["link_next"] in classes
    by_s = collections.defaultdict(list)
    for r in rows:
        by_s[r["session_id"]].append(r)
    out = []
    for s, rs in by_s.items():
        rs.sort(key=lambda r: r["order"])
        cur = [rs[0]]
        for a, b in zip(rs, rs[1:]):
            if ok(a) and b["order"] == a["order"] + 1:
                cur.append(b)
            else:
                out.append(cur)
                cur = [b]
        out.append(cur)
    return out


def hist(values, edges):
    h = collections.Counter()
    for v in values:
        for lo, hi in zip(edges, edges[1:]):
            if lo <= v < hi:
                h[f"{lo}-{hi - 1}" if hi - lo > 1 else str(lo)] += 1
                break
        else:
            h[f"{edges[-1]}+"] += 1
    return dict(h)


def chain_stats(rows, ok):
    ch = chains(rows, ok)
    multi = [c for c in ch if len(c) > 1]
    secs = [c[-1]["t_end"] - c[0]["t_start"] for c in multi if c[0]["t_start"] and c[-1]["t_end"]]
    by_src = collections.defaultdict(lambda: collections.Counter())
    for c in multi:
        by_src[c[0]["source"]]["chains"] += 1
        by_src[c[0]["source"]]["episodes"] += len(c)
    return dict(
        chains_2plus=len(multi), episodes_in_chains=sum(map(len, multi)),
        sessions_with_a_chain=len({c[0]["session_id"] for c in multi}),
        length_hist_subtasks=hist([len(c) for c in ch], [1, 2, 3, 4, 5, 6, 8, 11, 16, 21, 31, 51]),
        length_hist_seconds=hist(secs, [0, 30, 60, 120, 240, 480, 960, 1920]),
        median_len=float(np.median([len(c) for c in multi])) if multi else 0,
        median_seconds=float(np.median(secs)) if secs else 0,
        by_source={k: dict(v) for k, v in by_src.items()},
        in_store_view=_store_view(rows, ok))


def _store_view(rows, ok):
    """The same chains seen from our store (TFDS train only): val episodes break chains."""
    if isinstance(ok, set):
        classes = ok
        ok = lambda r: r["link_next"] in classes
    keep = [r for r in rows if r["tfds_split"] == "train"]
    by_s = collections.defaultdict(list)
    for r in rows:
        by_s[r["session_id"]].append(r)
    runs = []
    for s, rs in by_s.items():
        rs.sort(key=lambda r: r["order"])
        run = int(rs[0]["tfds_split"] == "train")
        for a, b in zip(rs, rs[1:]):
            if a["tfds_split"] == "train" and b["tfds_split"] == "train" and ok(a):
                run += 1
            else:
                runs.append(run)
                run = int(b["tfds_split"] == "train")
        runs.append(run)
    multi = [n for n in runs if n > 1]
    return dict(train_episodes=len(keep), chains_2plus=len(multi), episodes_in_chains=sum(multi),
                length_hist_subtasks=hist([n for n in runs if n > 0], [1, 2, 3, 4, 5, 6, 8, 11, 16, 21, 31, 51]))


def estimated_test(rows, by_src, seed=SEED):
    """Our best guess at the real chains. A checked link counts as its class says. An unchecked
    arm_jump link is kept with the share of checked arm jumps from the same source whose scene
    stayed the same (a seeded draw); an unchecked continuous link likewise with its own share."""
    rng = random.Random(seed)
    keep = {}
    for r in sorted(rows, key=lambda r: r["raw_key"]):
        if r["link_next"] not in ("continuous", "arm_jump"):
            keep[r["raw_key"]] = False
        elif r["image_change"] is not None:
            keep[r["raw_key"]] = True
        else:
            p = by_src[r["source"]]["scene_kept_given_arm_continuous" if r["link_next"] == "continuous"
                                    else "scene_kept_given_arm_jump"]
            keep[r["raw_key"]] = rng.random() < p
    return lambda r: keep[r["raw_key"]]


def pick_sample(rows, n=SAMPLE_PAIRS, seed=SEED):
    """Links for the image check, stratified by source and arm class (before the image check)."""
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for r in rows:
        if r["link_next"] in MEASURED:
            arm_ok = r["arm_dist_m"] < ARM_POS and r["arm_rot_rad"] < ARM_ROT
            strata[(r["source"], arm_ok)].append(r)
    per = max(1, n // max(1, len(strata)))
    out = []
    for k in sorted(strata):
        v = sorted(strata[k], key=lambda r: r["raw_key"])
        out += rng.sample(v, min(per, len(v)))
    left = sorted(set(r["raw_key"] for v in strata.values() for r in v) - {r["raw_key"] for r in out})
    out_keys = [r["raw_key"] for r in out] + rng.sample(left, max(0, min(n - len(out), len(left))))
    return out_keys


def pick_sheet_chains(rows, n=N_SHEETS, seed=SEED):
    """Ten loose chains of 3 to 8 episodes with an instruction on every episode, spread over sources."""
    rng = random.Random(seed)
    cand = [c for c in chains(rows, {"continuous", "arm_jump"}) if 3 <= len(c) and all(r["instruction"] for r in c)]
    cand.sort(key=lambda c: c[0]["raw_key"])
    by_src = collections.defaultdict(list)
    for c in cand:
        by_src[c[0]["source"]].append(c)
    out, srcs = [], sorted(by_src)
    while len(out) < n and any(by_src.values()):
        for s in srcs:
            if by_src[s] and len(out) < n:
                c = by_src[s].pop(rng.randrange(len(by_src[s])))
                out.append(c[:8])
    return out


def draw_chain(d: Path, chain, out: Path, title: str):
    from PIL import Image, ImageDraw
    W, H, cap = 160, 120, 300
    sheet = Image.new("RGB", (2 * W + cap + 10, len(chain) * (H + 4) + 20), "white")
    dr = ImageDraw.Draw(sheet)
    dr.text((4, 4), title[:110], fill="black")
    for i, r in enumerate(chain):
        y = 20 + i * (H + 4)
        for j, w in enumerate(("first", "last")):
            p = d / "images" / r["raw_key"] / f"{w}.jpg"
            if p.exists():
                sheet.paste(Image.open(p).convert("RGB"), (j * W, y))
        text = r["instruction"] or ""
        lines = [text[i:i + 46] for i in range(0, min(len(text), 138), 46)]
        nxt = "" if i == len(chain) - 1 else (f"-> {r['link_next']}, gap {r['gap_s']:.1f} s, arm {100 * r['arm_dist_m']:.1f} cm"
                                              + (f", img {r['image_change']:.3f}" if r["image_change"] is not None else ""))
        for k, line in enumerate([f"{i + 1}. {r['raw_key'].rsplit('/', 1)[1]} ({r['tfds_split'] or '?'})"] + lines + [nxt]):
            dr.text((2 * W + 8, y + 4 + 14 * k), line, fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def draw_checks(d: Path, rows, out: Path, n=48, seed=SEED):
    """Checked links sorted by image change: A's last frame, B's first frame, the scores. Half arm
    continuous, half arm jumps, to see whether the image threshold splits kept and reset scenes."""
    from PIL import Image, ImageDraw
    rng = random.Random(seed)
    nxt = lambda k: k.rsplit("traj", 1)[0] + f"traj{int(k.rsplit('traj', 1)[1]) + 1}"
    chk = sorted([r for r in rows if r["image_change"] is not None], key=lambda r: r["raw_key"])
    arm = [r for r in chk if r["arm_dist_m"] < ARM_POS and r["arm_rot_rad"] < ARM_ROT]
    jump = [r for r in chk if not (r["arm_dist_m"] < ARM_POS and r["arm_rot_rad"] < ARM_ROT)]
    pick = rng.sample(arm, min(n // 2, len(arm))) + rng.sample(jump, min(n // 2, len(jump)))
    pick.sort(key=lambda r: r["image_change"])
    W, H, cap = 160, 120, 16
    cols = 3
    sheet = Image.new("RGB", (cols * (2 * W + 8), ((len(pick) + cols - 1) // cols) * (H + cap)), "white")
    dr = ImageDraw.Draw(sheet)
    for i, r in enumerate(pick):
        X, Y = (i % cols) * (2 * W + 8), (i // cols) * (H + cap)
        sheet.paste(Image.open(d / "images" / r["raw_key"] / "last.jpg"), (X, Y))
        sheet.paste(Image.open(d / "images" / nxt(r["raw_key"]) / "first.jpg"), (X + W, Y))
        dr.text((X + 2, Y + H + 1), f"img {r['image_change']:.3f} arm {100 * r['arm_dist_m']:.1f}cm gap {r['gap_s']:.0f}s "
                                    f"{r['source'][:6]}", fill="red" if r["image_change"] > MAX_CHANGE else "black")
    sheet.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--join", default=None, help="the P3 join table (default derived/join/ipec_to_ecot.parquet)")
    args = ap.parse_args()
    paths = Paths()
    banner("P14 sessions", paths)
    d = sdir(paths)
    trajs, obs = load_raw(d)
    print(f"   raw: {len(trajs):,} trajectories, states for {len(obs):,}", flush=True)
    ecot = load_ecot(paths)
    matched, mstats = match(trajs, obs, ecot)
    print(f"   matched: {dict(mstats)}", flush=True)
    jp = Path(args.join) if args.join else paths.root / "derived" / "join" / "ipec_to_ecot.parquet"
    join = {}
    if jp.exists():
        t = pq.read_table(jp, columns=["ep", "ecot_path", "ecot_episode_id"]).to_pylist()
        join = {ecot_key(r["ecot_path"], int(r["ecot_episode_id"])): int(r["ep"]) for r in t if r["ecot_path"]}
    rows = build_rows(d, trajs, obs, matched, join)

    # Frames still needed: the image-check sample and the example chains.
    by_key = {r["raw_key"]: r for r in rows}
    nxt = {}
    for r in rows:
        s, t = r["raw_key"].rsplit("/traj", 1)
        nxt[r["raw_key"]] = f"{s}/traj{int(t) + 1}"
    sample = pick_sample(rows)
    sheet_chains = pick_sheet_chains(rows)
    want = set()
    for k in sample:
        want |= {(k, "last"), (nxt[k], "first")}
    for c in sheet_chains:
        for r in c:
            want |= {(r["raw_key"], "first"), (r["raw_key"], "last")}
    missing = sorted((k, w) for k, w in want if not (d / "images" / k / f"{w}.jpg").exists())
    (d / "image_keys.txt").write_text("".join(f"{k} {w}\n" for k, w in missing))
    print(f"   frames wanted {len(want):,}, still to fetch {len(missing):,} (image_keys.txt)", flush=True)

    write_parquet(pa.Table.from_pylist(rows, schema=SCHEMA), d / "sessions.parquet")

    # The report.
    src_tot = collections.Counter(r["source"] for r in rows)
    links = [r for r in rows if r["link_next"] in MEASURED]
    checked = [r for r in links if r["image_change"] is not None]
    by_src = {}
    for s in sorted(src_tot):
        rs = [r for r in rows if r["source"] == s]
        ls = [r for r in rs if r["link_next"] in MEASURED]
        c = collections.Counter(r["link_next"] for r in rs)
        arm_ok = [r for r in ls if r["arm_dist_m"] < ARM_POS and r["arm_rot_rad"] < ARM_ROT]
        chk = [r for r in ls if r["image_change"] is not None and r["link_next"] != "repeat"]
        chk_arm = collections.Counter((r["arm_dist_m"] < ARM_POS and r["arm_rot_rad"] < ARM_ROT,
                                       r["image_change"] <= MAX_CHANGE) for r in chk)
        by_src[s] = dict(trajectories=len(rs), sessions=len({r["session_id"] for r in rs}), links=dict(c),
                         arm_continuous_share=round(len(arm_ok) / max(1, len(ls)), 3),
                         median_gap_arm_continuous=float(np.median([r["gap_s"] for r in arm_ok])) if arm_ok else None,
                         median_gap_all=float(np.median([r["gap_s"] for r in ls])) if ls else None,
                         image_checked=len(chk),
                         scene_kept_given_arm_continuous=round(chk_arm[(True, True)] / max(1, chk_arm[(True, True)] + chk_arm[(True, False)]), 3),
                         scene_kept_given_arm_jump=round(chk_arm[(False, True)] / max(1, chk_arm[(False, True)] + chk_arm[(False, False)]), 3),
                         n_checked_arm_continuous=chk_arm[(True, True)] + chk_arm[(True, False)],
                         n_checked_arm_jump=chk_arm[(False, True)] + chk_arm[(False, False)])
    gaps = [r["gap_s"] for r in links]
    report = dict(
        raw_trajectories=len(trajs), with_states=len(obs), sessions=len({r["session_id"] for r in rows}),
        match=dict(mstats), matched_train=sum(1 for r in rows if r["tfds_split"] == "train"),
        matched_val=sum(1 for r in rows if r["tfds_split"] == "val"),
        with_episode_index=sum(1 for r in rows if r["episode_index"] is not None),
        links=dict(collections.Counter(r["link_next"] for r in rows)),
        gap_quantiles=dict(zip(["p10", "p25", "p50", "p75", "p90", "p99"],
                               np.round(np.quantile(gaps, [.1, .25, .5, .75, .9, .99]), 1).tolist())) if gaps else {},
        negative_gaps=sum(1 for g in gaps if g < 0),
        image_checked=len(checked),
        image_change_quantiles=np.round(np.quantile([r["image_change"] for r in checked], [.1, .25, .5, .75, .9]), 4).tolist()
        if checked else [],
        by_source=by_src,
        strict=chain_stats(rows, {"continuous"}),
        loose=chain_stats(rows, {"continuous", "arm_jump"}),
        estimated=chain_stats(rows, estimated_test(rows, by_src)),
        sheets=[[r["raw_key"] for r in c] for c in sheet_chains],
        thresholds=dict(arm_pos_m=ARM_POS, arm_rot_rad=ARM_ROT, max_change=MAX_CHANGE))
    atomic_write_json(d / "report.json", report)
    if checked:
        draw_checks(d, rows, d / "image_check_sheet.png")
    if not missing:
        for i, c in enumerate(sheet_chains):
            draw_chain(d, c, d / "sheets" / f"chain_{i:02d}.png", c[0]["session_id"])
        print(f"   wrote {len(sheet_chains)} sheets", flush=True)
    print(json.dumps({k: report[k] for k in ("raw_trajectories", "sessions", "match", "links", "image_checked")}, indent=1))


if __name__ == "__main__":
    main()
