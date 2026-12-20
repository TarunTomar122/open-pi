# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "orjson==3.13.0"]
# ///
"""P3: join every IPEC episode to its entry in the ECoT and steering label files (docs/data.md, section 4).

The IPEC copy of Bridge keeps no key back to the original files, and its episode order is locally
shuffled against the label files. So each IPEC episode is matched by content:
  1. candidates: ECoT training episodes with the same instruction and the same length
     (IPEC length L = ECoT n_steps - 2, because IPEC dropped the first and last raw step);
  2. fingerprint: ECoT's own move-primitive rule applied to the IPEC states must reproduce ECoT's
     stored primitives exactly. IPEC frame j is raw step j + 1, so IPEC primitive j is compared
     with ECoT primitive j + 1 ("offset 1");
  3. if several candidates match perfectly, keep the one whose steering index lies near the IPEC
     index, within a window around the local offset between the two orders;
  4. each label is used once: unique matches are assigned first, their keys are removed from the
     other candidate lists, and the rest is resolved again.

The strict rules of docs/data.md, 4.5, are all here: every score is saved, only a perfect score
(1.0) matches, near misses (0.95 <= best < 1.0) are counted, an episode shorter than 4 frames
cannot be matched, the ECoT list length is asserted, the tie-break window is local, and no ECoT
key is given to two IPEC episodes.

Run from the repo root (reading the ECoT file takes about 8 GB of memory):
  uv run stages/00-set-the-table/data/p3_join.py --sample    # the 2,153-episode 4% sample first
  uv run stages/00-set-the-table/data/p3_join.py             # then all 53,192 episodes
Outputs: derived/join/ipec_to_ecot.parquet, derived/join/unmatched.csv, derived/join/join_log.json
(the sample run writes the same files under derived/join/sample/).
"""
import argparse
import bisect
import collections
import csv
import functools
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from common import (ECOT_FILE, JOIN_SAMPLE_SIZE, N_EPISODES, STATE_KEEP, Checks, Paths, atomic_write_json, banner,
                    ecot_key, ecot_rel_path, is_scripted, join_sample, n_cpus, read_ipec_episodes, write_parquet)

NEIGHBOURS = 50        # matched episodes used to estimate the local offset between the two orders
# docs/data.md, 4.2 step 3, proposed a margin of 300. On the 4% sample that margin missed the true
# candidate in 5 of 15 ties: the shuffle between the two orders is not a smooth drift, and the
# distance of a uniquely matched episode from its local median offset reached 869 (99th
# percentile 700). So two margins are tried in turn. The tight one, 750, sits just above the
# spread seen; the wide one, 1,500, is used only when the tight one resolves nothing more. A tie
# is resolved only when exactly one free candidate lies inside the margin, so a wider margin can
# leave a tie unmatched but cannot by itself pick a label that a tighter one would reject.
WINDOW_MARGINS = (750, 1500)
NEAR_MISS = 0.95


# ---------- ECoT's move-primitive rule ----------
# Copied from ECoT's scripts/generate_embodied_data/primitive_movements.py (MIT licence),
# github.com/MichalZawalski/embodied-CoT. describe_move is unchanged apart from taking a tuple.
NAMES = [
    {-1: "backward", 0: None, 1: "forward"},
    {-1: "right", 0: None, 1: "left"},
    {-1: "down", 0: None, 1: "up"},
    {-1: "tilt down", 0: None, 1: "tilt up"},
    {},
    {-1: "rotate clockwise", 0: None, 1: "rotate counterclockwise"},
    {-1: "close gripper", 0: None, 1: "open gripper"},
]


@functools.lru_cache(maxsize=None)
def describe_move(move_vec: tuple) -> str:
    move_vec = list(move_vec)
    xyz_move = [NAMES[i][move_vec[i]] for i in range(0, 3)]
    xyz_move = [m for m in xyz_move if m is not None]
    description = "move " + " ".join(xyz_move) if xyz_move else ""
    if move_vec[3] == 0:
        move_vec[3] = move_vec[4]  # roll and pitch are both called "tilt"
    if move_vec[3] != 0:
        description += (", " if description else "") + NAMES[3][move_vec[3]]
    if move_vec[5] != 0:
        description += (", " if description else "") + NAMES[5][move_vec[5]]
    if move_vec[6] != 0:
        description += (", " if description else "") + NAMES[6][move_vec[6]]
    return description or "stop"


def ipec_primitives(state: np.ndarray) -> list[str]:
    """ECoT's classify_movement, vectorised, on the 7 state numbers at frames j and j + 3, for
    j = 0 .. L - 4. ECoT ran it on float32 states with NumPy 1.x, so the arithmetic is kept in
    float32 where NumPy 1.x kept it, and in float64 where NumPy 1.x promoted a float32 scalar
    (the size test and the scale factor). This only matters for a number that sits exactly on a
    threshold; the near-miss count would show it if it did."""
    s = state[:, STATE_KEEP].astype(np.float32)
    if len(s) < 4:
        return []
    d = s[3:] - s[:-3]                                        # move[-1] - move[0]
    size = np.abs(d[:, :3]).sum(axis=1, dtype=np.float32)     # np.sum(np.abs(diff[:3])), a float32 scalar
    big = size.astype(np.float64) > 3 * 0.03                  # scalar vs Python float: compared in float64
    factor = np.ones(len(d), np.float64)
    factor[big] = (3 * 0.03) / size[big].astype(np.float64)
    d[:, :3] *= factor.astype(np.float32)[:, None]            # in-place on float32: the factor is cast to float32
    d[:, 3:6] /= np.float32(10)
    vec = (d > np.float32(0.03)).astype(np.int8) - (d < np.float32(-0.03)).astype(np.int8)
    return [describe_move(tuple(int(x) for x in v)) for v in vec]


# ---------- Reading the inputs ----------
def load_ecot(paths: Paths):
    """All ECoT training episodes: key, instruction, n_steps and the move primitives."""
    t0 = time.time()
    raw = orjson.loads((paths.raw_ecot / ECOT_FILE).read_bytes())
    out = []
    for abs_path, eps in raw.items():
        rel = ecot_rel_path(abs_path)
        if rel.split("/")[-2] != "train":   # the label file also covers Bridge's validation files; IPEC has none
            continue
        for ep_id, e in eps.items():
            m = e["metadata"]
            prims = e["features"]["move_primitive"]
            assert int(ep_id) == m["episode_id"]
            assert len(prims) == m["n_steps"], f"{rel}#{ep_id}: {len(prims)} primitives for {m['n_steps']} steps"
            out.append(dict(key=ecot_key(rel, m["episode_id"]), rel=rel, episode_id=m["episode_id"],
                            instruction=m["language_instruction"], n_steps=m["n_steps"], prims=prims))
    del raw
    print(f"   ECoT: {len(out)} training episodes read in {time.time() - t0:.0f} s", flush=True)
    return out


def load_steering(paths: Paths):
    """ECoT key -> steering traj_idx, and the set of traj_idx that carry steering subtasks."""
    m = orjson.loads((paths.raw_steering / "traj_idx_key_map.json").read_bytes())["traj_idx_to_key"]
    key_to_traj = {ecot_key(ecot_rel_path(p), int(e)): int(t) for t, (p, e) in m.items()}
    labelled = {int(t) for t in orjson.loads((paths.raw_steering / "step_to_subtask_dict.json").read_bytes())}
    return key_to_traj, labelled


def _read_chunk(args):
    root, eps = args
    paths = Paths(root)
    out = {}
    for ep in eps:
        t = pq.read_table(paths.ipec_parquet(ep), columns=["observation.state", "frame_index", "episode_index"])
        st = t.column("observation.state").combine_chunks()
        state = st.values.to_numpy(zero_copy_only=False).reshape(len(t), -1)
        assert (t.column("frame_index").to_numpy() == np.arange(len(t))).all(), f"episode {ep}: frame_index is not 0..L-1"
        assert (t.column("episode_index").to_numpy() == ep).all()
        out[ep] = state
    return out


def read_states(paths: Paths, eps: list[int]):
    by_chunk = collections.defaultdict(list)
    for ep in eps:
        by_chunk[ep // 1000].append(ep)
    states = {}
    with ProcessPoolExecutor(min(n_cpus(), 16)) as pool:
        for part in pool.map(_read_chunk, [(str(paths.root), v) for v in by_chunk.values()]):
            states.update(part)
    return states


# ---------- The join ----------
def score_group(fp_ipec: np.ndarray, fp_ecot: np.ndarray):
    """Fraction of equal primitives for every (IPEC, ECoT) pair of one candidate group."""
    out = np.empty((len(fp_ipec), len(fp_ecot)), np.float32)
    step = max(1, 20_000_000 // max(1, fp_ecot.size))   # bounds the memory of the comparison
    for i in range(0, len(fp_ipec), step):
        out[i:i + step] = (fp_ipec[i:i + step, None, :] == fp_ecot[None, :, :]).mean(-1)
    return out


def local_offset(assigned_eps, assigned_offsets, ep):
    """Median of traj_idx - episode_index over the NEIGHBOURS matched episodes nearest to ep."""
    if not assigned_eps:
        return 0
    i = bisect.bisect_left(assigned_eps, ep)
    lo, hi = max(0, i - NEIGHBOURS // 2), min(len(assigned_eps), i + NEIGHBOURS // 2)
    return float(np.median(assigned_offsets[lo:hi]))


def resolve(perfect: dict, key_traj: dict):
    """Steps 3 and 4 of docs/data.md, 4.2. perfect: IPEC episode -> set of perfectly matching ECoT keys.
    Returns IPEC episode -> (key, resolution), plus (local offset, margin) for each window match."""
    first_unique = {ep for ep, ks in perfect.items() if len(ks) == 1}
    assigned, owner, window_info = {}, {}, {}
    margin_i = 0          # index into WINDOW_MARGINS; widened only when the tighter one stalls
    while True:
        # Assign every episode that has exactly one candidate left. If two episodes are left with
        # the same single key, neither gets it here.
        claims = collections.defaultdict(list)
        for ep, ks in perfect.items():
            if ep not in assigned:
                free = [k for k in ks if k not in owner]
                if len(free) == 1:
                    claims[free[0]].append(ep)
        progress = False
        for k, eps in claims.items():
            if len(eps) == 1:
                ep = eps[0]
                assigned[ep] = (k, "unique" if ep in first_unique else "assigned")
                owner[k] = ep
                progress = True
        if progress:
            continue
        # Nothing simple is left: break ties by position, using the local offset between orders.
        done = sorted(assigned)
        offs = np.array([key_traj[assigned[e][0]] - e for e in done if key_traj.get(assigned[e][0]) is not None])
        done = [e for e in done if key_traj.get(assigned[e][0]) is not None]
        claims = collections.defaultdict(list)
        for ep, ks in perfect.items():
            if ep in assigned:
                continue
            free = [k for k in ks if k not in owner]
            if not free:
                continue
            off = local_offset(done, offs, ep)
            margin = WINDOW_MARGINS[margin_i]
            inside = [k for k in free if key_traj.get(k) is not None and abs(key_traj[k] - ep - off) <= margin]
            if len(inside) == 1:
                claims[inside[0]].append(ep)
                window_info[ep] = (off, margin)
        for k, eps in claims.items():
            if len(eps) == 1:
                assigned[eps[0]] = (k, "window")
                owner[k] = eps[0]
                progress = True
        if progress:
            margin_i = 0      # new assignments may free simpler resolutions; start tight again
        elif margin_i + 1 < len(WINDOW_MARGINS):
            margin_i += 1
        else:
            return assigned, window_info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", action="store_true", help=f"run on the fixed {JOIN_SAMPLE_SIZE}-episode sample only")
    ap.add_argument("--episodes", default=None, help="for tests: join only these episodes, e.g. 0-39,1000-1019, "
                    "and write the result where the full join goes, so later steps can be tried on them")
    args = ap.parse_args()
    paths = Paths()
    banner("P3 join" + (" (4% sample)" if args.sample else ""), paths)
    out_dir = paths.join / "sample" if args.sample else paths.join
    checks = Checks("p3_join", paths, out_name="p3_join_sample" if args.sample else "p3_join")
    t0 = time.time()

    ipec = read_ipec_episodes(paths)
    if args.episodes:
        run = sorted({e for part in args.episodes.split(",") for e in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)})
    else:
        run = join_sample() if args.sample else list(range(N_EPISODES))
    partial = args.sample or bool(args.episodes)
    print(f"-> reading the states of {len(run)} IPEC episodes", flush=True)
    states = read_states(paths, run)
    for ep in run:
        assert len(states[ep]) == ipec[ep]["length"], f"episode {ep}: Parquet length differs from episodes.jsonl"
    print(f"-> reading the label files", flush=True)
    ecot = load_ecot(paths)
    key_traj, steered = load_steering(paths)
    ecot_by_key = {e["key"]: e for e in ecot}
    missing_traj = sum(1 for e in ecot if e["key"] not in key_traj)
    checks.check("every ECoT training key is in the steering map", missing_traj == 0, f"{missing_traj} missing")

    if not partial:
        a = collections.Counter((r["instruction"], r["length"]) for r in ipec)
        b = collections.Counter((e["instruction"], e["n_steps"] - 2) for e in ecot)
        checks.check("the (instruction, length) multisets of IPEC and ECoT are identical", a == b,
                     f"{sum((a - b).values())} IPEC and {sum((b - a).values())} ECoT pairs without a partner")

    # Step 1: candidate groups. Step 2: fingerprints, scored for every pair in a group.
    vocab = {}
    code = lambda s: vocab.setdefault(s, len(vocab))
    groups = collections.defaultdict(list)
    for e in ecot:
        groups[(e["instruction"], e["n_steps"] - 2)].append(e)
    rows = {}
    perfect = {}
    by_group = collections.defaultdict(list)
    for ep in run:
        by_group[(ipec[ep]["instruction"], ipec[ep]["length"])].append(ep)
    print(f"-> scoring {len(run)} episodes in {len(by_group)} candidate groups", flush=True)
    fps = {}
    for (instr, L), eps in by_group.items():
        cands = groups.get((instr, L), [])
        for ep in eps:
            rows[ep] = dict(ep=ep, length=L, n_candidates=len(cands), best_score=np.nan, second_best_score=np.nan,
                            n_perfect=0, reason=None)
        if L < 4:
            for ep in eps:
                rows[ep]["reason"] = "too_short"      # an empty fingerprint would match anything
            continue
        if not cands:
            for ep in eps:
                rows[ep]["reason"] = "no_candidates"
            continue
        A = np.array([[code(p) for p in ipec_primitives(states[ep])] for ep in eps], np.int32)
        assert A.shape == (len(eps), L - 3)
        B = np.array([[code(p) for p in c["prims"][1:L - 2]] for c in cands], np.int32)   # ECoT j + 1
        assert B.shape == (len(cands), L - 3), "exactly L - 3 primitives are compared"
        S = score_group(A, B)
        for i, ep in enumerate(eps):
            fps[ep] = A[i]
            srt = np.sort(S[i])[::-1]
            r = rows[ep]
            r["best_score"] = float(srt[0])
            r["second_best_score"] = float(srt[1]) if len(srt) > 1 else np.nan
            hits = np.flatnonzero(S[i] == 1.0)
            r["n_perfect"] = len(hits)
            if len(hits):
                perfect[ep] = {cands[h]["key"] for h in hits}
            else:
                r["reason"] = "no_perfect"

    # Steps 3 and 4.
    assigned, window_info = resolve(perfect, key_traj)
    for ep, r in rows.items():
        if ep in assigned:
            k, how = assigned[ep]
            e = ecot_by_key[k]
            L = r["length"]
            p = [code(x) for x in e["prims"]]
            r.update(resolution=how, ecot_key=k, ecot_path=e["rel"], ecot_episode_id=e["episode_id"],
                     traj_idx=key_traj.get(k), src="bridge_scripted" if is_scripted(e["rel"]) else "bridge_teleop",
                     score_offset0=float((fps[ep] == np.array(p[0:L - 3])).mean()),
                     score_offset1=float((fps[ep] == np.array(p[1:L - 2])).mean()),
                     score_offset2=float((fps[ep] == np.array(p[2:L - 1])).mean()),
                     window_offset=window_info.get(ep, (np.nan, np.nan))[0],
                     window_margin=window_info.get(ep, (np.nan, np.nan))[1])
        else:
            r.update(resolution="unmatched", ecot_key=None, ecot_path=None, ecot_episode_id=None, traj_idx=None,
                     src=None, score_offset0=np.nan, score_offset1=np.nan, score_offset2=np.nan, window_offset=np.nan,
                     window_margin=np.nan)
            if r["reason"] is None:
                r["reason"] = "tie_or_conflict"

    # Write the table and the list of unmatched episodes.
    order = sorted(rows)
    cols = ["ep", "length", "ecot_path", "ecot_episode_id", "traj_idx", "n_candidates", "best_score",
            "second_best_score", "n_perfect", "resolution", "score_offset0", "score_offset1", "score_offset2",
            "window_offset", "window_margin", "src"]
    table = pa.table({c: [rows[ep][c] for ep in order] for c in cols})
    table = table.cast(pa.schema([(c, pa.int64() if c in ("ep", "length", "ecot_episode_id", "traj_idx", "n_candidates", "n_perfect")
                                   else pa.float64() if "score" in c or c.startswith("window") else pa.string()) for c in cols]))
    write_parquet(table, out_dir / "ipec_to_ecot.parquet")
    unmatched = [(ep, rows[ep]["reason"]) for ep in order if rows[ep]["resolution"] == "unmatched"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "unmatched.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ep", "reason"])
        w.writerows(unmatched)

    # Checks of docs/data.md, 4.8 (and the sample rule of P3).
    matched = [rows[ep] for ep in order if rows[ep]["resolution"] != "unmatched"]
    n, n_m = len(order), len(matched)
    too_short = sum(1 for ep in order if rows[ep]["reason"] == "too_short")
    reasons = collections.Counter(r for _, r in unmatched)
    resolutions = collections.Counter(r["resolution"] for r in matched)
    near = sum(1 for ep in order if NEAR_MISS <= rows[ep]["best_score"] < 1.0 and rows[ep]["resolution"] == "unmatched")
    near_any = sum(1 for ep in order if NEAR_MISS <= rows[ep]["best_score"] < 1.0)
    checks.info("resolutions", dict(resolutions))
    checks.info("unmatched by reason", dict(reasons))
    checks.check("1a. every matched row has score_offset1 == 1.0", all(r["score_offset1"] == 1.0 for r in matched))
    m0 = float(np.median([r["score_offset0"] for r in matched])) if matched else np.nan
    m2 = float(np.median([r["score_offset2"] for r in matched])) if matched else np.nan
    checks.check("1b. median score at offsets 0 and 2 is far below 1 (research: about 0.59)",
                 0.4 <= m0 <= 0.75 and 0.4 <= m2 <= 0.75, dict(offset0=round(m0, 3), offset2=round(m2, 3)))
    keys = [r["ecot_key"] for r in matched]
    checks.check("2. no ECoT key is assigned twice", len(keys) == len(set(keys)))
    n_steer = sum(1 for r in matched if r["traj_idx"] in steered)
    n_scripted = sum(1 for r in matched if r["src"] == "bridge_scripted")
    checks.info("near misses (0.95 <= best score < 1.0)", dict(unmatched=near, all_episodes=near_any))
    if partial:
        checks.check("sample: every episode that can be fingerprinted matches", n_m == n - too_short,
                     f"{n_m} of {n} matched; {too_short} too short to fingerprint")
        checks.info("sample: rows with a steering-labelled traj_idx", n_steer)
        checks.info("sample: scripted rows", n_scripted)
    else:
        checks.check("3. 38,454 rows map to a steering-labelled traj_idx, minus any dropped",
                     38_454 - (n - n_m) <= n_steer <= 38_454, n_steer)
        checks.check("4. 8,674 rows are scripted, minus any dropped", 8_674 - (n - n_m) <= n_scripted <= 8_674, n_scripted)
        checks.check("5. at least 99.5% of episodes match", n_m >= 0.995 * n, f"{n_m} of {n} ({100 * n_m / n:.3f}%)")
        checks.check("unmatched episodes are at most 266 (docs/data.md, 4.7)", n - n_m <= 266, n - n_m)
    log = dict(episodes=n, matched=n_m, unmatched=n - n_m, too_short=too_short, resolutions=dict(resolutions),
               unmatched_reasons=dict(reasons), near_misses_unmatched=near, near_misses_all=near_any,
               median_offset0=m0, median_offset2=m2, steering_rows=n_steer, scripted_rows=n_scripted,
               window_margins=WINDOW_MARGINS, neighbours=NEIGHBOURS, distinct_primitives=len(vocab),
               seconds=round(time.time() - t0, 1))
    atomic_write_json(out_dir / "join_log.json", log)
    print(f"matched {n_m} of {n} in {time.time() - t0:.0f} s; outputs in {out_dir}")
    checks.finish()


if __name__ == "__main__":
    main()
