# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "orjson==3.13.0", "huggingface_hub==2.8.0"]
# ///
"""P13 pilot, laptop only: fetch the episodes of the reasoning pilot without the full Bridge download.

On the cluster, P13 reads the frame store (D1), the episode table and the join from steps P3-P5.
This script builds the same files for a small set of episodes on a machine that has none of them,
so the pilot can run anywhere:
  1. reads the ECoT file and the steering index map (both downloaded by P1, or by --download);
  2. picks the pilot's chains. With --sessions (the P14 table), these are runs of trajectories in
     one recording session, in true recording order, joined by "continuous" links (the arm did not
     move across the gap), whose instructions change at every step. Without it, the old rule: runs
     of consecutive ECoT episode ids, which P14 showed are shuffled within a session, so they are
     rarely recorded back to back. Both stratify over task folders, skip the held-out scenes, keep
     up to --per-run episodes of each run and add --singles single episodes;
  3. finds each one's IPEC episode with the P3 fingerprint (same instruction and length, ECoT's
     move primitives reproduced exactly from the IPEC states, at offset 1);
  4. downloads those episodes' Parquet and video files (pinned commit) and runs P4 on them
     (p4_frames.py --only-present), which writes the usual frame-store chunks;
  5. writes meta/episode_table.parquet for those episodes (split "train": the pilot skips the
     held-out scenes, and the 4% val draw needs the whole dataset) and derived/reason/pilot.json.

Run from the repo root with OPI_DATA pointing at an empty folder:
  uv run stages/00-set-the-table/data/p13_pilot_fetch.py --download --runs 30 --per-run 4
  uv run stages/00-set-the-table/data/p13_pilot_fetch.py --download --sessions <sessions.parquet> --runs 20 --singles 10
"""
import argparse
import collections
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from common import (CHUNK_SIZE, ECOT_FILE, REVISIONS, Paths, atomic_write_json, banner, default_scene_group, ecot_key,
                    ecot_rel_path, env_key, is_scripted, normalise_instruction, read_env_map, read_ipec_episodes,
                    write_parquet)
from p3_join import ipec_primitives

IPEC = "IPEC-COMMUNITY/bridge_orig_lerobot"
HELD_OUT = {"robot_desk", "tool_chest", "realkitchen1"}   # p5_splits.HELD_OUT_SCENES
SEARCH = 2500     # IPEC indices searched on each side of the steering index (the local shuffle reaches about 900)


def download_labels(paths: Paths):
    from huggingface_hub import hf_hub_download
    ecot, steer = "Embodied-CoT/embodied_features_bridge", "Embodied-CoT/steering_features_bridge"
    hf_hub_download(ecot, ECOT_FILE, repo_type="dataset", revision=REVISIONS[ecot], local_dir=paths.raw_ecot)
    for f in ("traj_idx_key_map.json", "step_to_subtask_dict.json"):
        hf_hub_download(steer, f, repo_type="dataset", revision=REVISIONS[steer], local_dir=paths.raw_steering)
    for f in ("meta/episodes.jsonl", "meta/info.json"):
        hf_hub_download(IPEC, f, repo_type="dataset", revision=REVISIONS[IPEC], local_dir=paths.raw_ipec)


def read_files(paths: Paths):
    """Teleoperated training files: rel path -> [(episode id, raw instruction, n_steps, primitives)]."""
    raw = orjson.loads((paths.raw_ecot / ECOT_FILE).read_bytes())
    files = {}
    for p, eps in raw.items():
        rel = ecot_rel_path(p)
        if rel.split("/")[-2] != "train" or is_scripted(rel):
            continue
        files[rel] = sorted((int(k), e["metadata"]["language_instruction"], e["metadata"]["n_steps"],
                             e["features"]["move_primitive"]) for k, e in eps.items())
    return files


def runs_of(lst):
    """Maximal runs of consecutive episode ids with an instruction that changes at every step."""
    out, cur = [], [lst[0]]
    for a, b in zip(lst, lst[1:]):
        if (b[0] == a[0] + 1 and a[1].strip() and b[1].strip()
                and normalise_instruction(a[1]) != normalise_instruction(b[1])):
            cur.append(b)
        else:
            out.append(cur)
            cur = [b]
    out.append(cur)
    return out


def pick(files, env_map, n_runs, per_run, n_single, seed):
    rng = random.Random(seed)
    by_folder, singles = collections.defaultdict(list), []
    for rel, lst in sorted(files.items()):
        key = env_key(rel)
        if env_map.get(key, default_scene_group(key)) in HELD_OUT:
            continue
        for r in runs_of(lst):
            if len(r) >= 2:
                by_folder[rel.split("/")[-4]].append((rel, r))
            elif r[0][1].strip():
                singles.append((rel, r))
    folders = sorted(by_folder, key=lambda f: -len(by_folder[f]))
    for f in folders:
        rng.shuffle(by_folder[f])
    chosen = []
    while len(chosen) < n_runs and any(by_folder[f] for f in folders):
        for f in folders:                       # round robin over task folders
            if by_folder[f] and len(chosen) < n_runs:
                rel, r = by_folder[f].pop()
                s = rng.randrange(0, max(1, len(r) - per_run + 1))
                chosen.append((rel, r[s:s + per_run]))
    rng.shuffle(singles)
    chosen += singles[:n_single]
    return chosen


def pick_sessions(table: Path, files, env_map, n_runs, per_run, n_single, seed, sources):
    """Chains in true recording order, from the P14 sessions table: runs of trajectories in one
    session joined by "continuous" links (the arm did not move across the gap), all in ECoT's train
    files, with an instruction that changes at every step. Round robin over task folders."""
    rng = random.Random(seed)
    rows = [r for r in pq.read_table(table).to_pylist() if r["source"] in sources]
    by_key = {}
    for rel, lst in files.items():
        for e in lst:
            by_key[ecot_key(rel, e[0])] = (rel, e)
    sess = collections.defaultdict(list)
    for r in rows:
        sess[r["session_id"]].append(r)
    by_folder, singles = collections.defaultdict(list), []
    for sid, lst in sorted(sess.items()):
        lst.sort(key=lambda r: r["order"])
        ok = [r for r in lst if r["ecot_key"] in by_key and r["tfds_split"] == "train" and r["instruction"].strip()]
        if not ok:
            continue
        rel0 = by_key[ok[0]["ecot_key"]][0]
        key = env_key(rel0)
        if env_map.get(key, default_scene_group(key)) in HELD_OUT:
            continue
        good = {r["order"]: r for r in ok}
        runs, cur = [], []
        for r in lst:
            if r["order"] not in good:
                if cur:
                    runs.append(cur)
                cur = []
                continue
            if cur and not (cur[-1]["link_next"] == "continuous" and cur[-1]["order"] + 1 == r["order"]
                            and normalise_instruction(cur[-1]["instruction"]) != normalise_instruction(r["instruction"])):
                runs.append(cur)
                cur = []
            cur.append(r)
        if cur:
            runs.append(cur)
        for run in runs:
            item = [by_key[r["ecot_key"]] for r in run]
            if len(run) >= 2:
                by_folder[rel0.split("/")[-4]].append((sid, run, item))
            else:
                singles.append((sid, run, item))
    folders = sorted(by_folder, key=lambda f: -len(by_folder[f]))
    for f in folders:
        rng.shuffle(by_folder[f])
    chosen, raw = [], {}
    while len(chosen) < n_runs and any(by_folder[f] for f in folders):
        for f in folders:
            if by_folder[f] and len(chosen) < n_runs:
                sid, run, item = by_folder[f].pop()
                s = rng.randrange(0, max(1, len(run) - per_run + 1))
                chosen.append(item[s:s + per_run])
                raw.update({ecot_key(rel, e[0]): r["raw_key"] for (rel, e), r in zip(item[s:s + per_run], run[s:s + per_run])})
    rng.shuffle(singles)
    for sid, run, item in singles[:n_single]:
        chosen.append(item)
        raw[ecot_key(item[0][0], item[0][1][0])] = run[0]["raw_key"]
    # (rel, [episodes]) per chain; episodes of one session can sit in different ECoT files only if
    # the folder changed, which cannot happen inside a session, so one rel per chain.
    return [(item[0][0], [e for _, e in item]) for item in chosen], raw


def match(paths: Paths, chosen, ipec):
    """ECoT key -> IPEC episode, by the P3 fingerprint. Downloads the candidates' Parquet files."""
    from huggingface_hub import snapshot_download
    m = orjson.loads((paths.raw_steering / "traj_idx_key_map.json").read_bytes())["traj_idx_to_key"]
    key_traj = {ecot_key(ecot_rel_path(p), int(e)): int(t) for t, (p, e) in m.items()}
    by_pair = collections.defaultdict(list)
    for r in ipec:
        by_pair[(r["instruction"], r["length"])].append(r["ep"])
    want, cands = {}, {}
    for rel, run in chosen:
        for eid, instr, n, prims in run:
            k = ecot_key(rel, eid)
            t = key_traj.get(k)
            c = [ep for ep in by_pair.get((instr, n - 2), []) if t is None or abs(ep - t) <= SEARCH]
            want[k] = prims
            cands[k] = c
    eps = sorted({ep for c in cands.values() for ep in c})
    print(f"   {len(want)} ECoT episodes, {len(eps)} IPEC candidates to fingerprint", flush=True)
    snapshot_download(IPEC, repo_type="dataset", revision=REVISIONS[IPEC], local_dir=paths.raw_ipec,
                      allow_patterns=[f"data/chunk-{e // CHUNK_SIZE:03d}/episode_{e:06d}.parquet" for e in eps])
    fp = {}
    for ep in eps:
        t = pq.read_table(paths.ipec_parquet(ep), columns=["observation.state"])
        st = t.column("observation.state").combine_chunks()
        fp[ep] = ipec_primitives(st.values.to_numpy(zero_copy_only=False).reshape(len(t), -1))
    out, used = {}, set()
    for k, prims in want.items():
        hits = [ep for ep in cands[k] if ep not in used and len(fp[ep]) and fp[ep] == prims[1:1 + len(fp[ep])]]
        if len(hits) == 1:
            out[k] = hits[0]
            used.add(hits[0])
    return out, key_traj


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download", action="store_true", help="download the label files and IPEC metadata first")
    ap.add_argument("--runs", type=int, default=30, help="candidate chains (runs of consecutive episodes)")
    ap.add_argument("--per-run", type=int, default=4, help="episodes kept from each run")
    ap.add_argument("--singles", type=int, default=0, help="extra single episodes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sessions", type=Path, default=None,
                    help="P14 sessions.parquet: pick chains in true recording order (else consecutive ECoT ids)")
    ap.add_argument("--sources", default="rss,bridge_data_v2,icra", help="with --sessions: raw sources to pick from")
    args = ap.parse_args()
    paths = Paths()
    banner("P13 pilot fetch", paths)
    t0 = time.time()
    if args.download:
        download_labels(paths)
    files = read_files(paths)
    env_map = read_env_map()
    raw_keys = {}
    if args.sessions:
        chosen, raw_keys = pick_sessions(args.sessions, files, env_map, args.runs, args.per_run, args.singles, args.seed,
                                         set(args.sources.split(",")))
    else:
        chosen = pick(files, env_map, args.runs, args.per_run, args.singles, args.seed)
    ipec = read_ipec_episodes(paths)
    ecot_to_ep, key_traj = match(paths, chosen, ipec)
    print(f"   matched {len(ecot_to_ep)} of {sum(len(r) for _, r in chosen)} episodes", flush=True)

    from huggingface_hub import snapshot_download
    eps = sorted(ecot_to_ep.values())
    snapshot_download(IPEC, repo_type="dataset", revision=REVISIONS[IPEC], local_dir=paths.raw_ipec,
                      allow_patterns=[f"videos/chunk-{e // CHUNK_SIZE:03d}/observation.images.image_0/episode_{e:06d}.mp4"
                                      for e in eps])
    chunks = sorted({e // CHUNK_SIZE for e in eps})
    here = Path(__file__).resolve().parent
    subprocess.run(["uv", "run", str(here / "p4_frames.py"), "--chunks", ",".join(map(str, chunks)),
                    "--only-present", "--force"], check=True)

    rows = []
    for rel, run in chosen:
        for eid, instr, n, _ in run:
            k = ecot_key(rel, eid)
            if k not in ecot_to_ep:
                continue
            key = env_key(rel)
            rows.append(dict(episode_index=ecot_to_ep[k], src="bridge_teleop", instruction=normalise_instruction(instr),
                             has_instruction=bool(instr.strip()), length=n - 2, env_key=key,
                             scene_group=env_map.get(key, default_scene_group(key)), split="train", fold=-1,
                             traj_idx=key_traj.get(k, -1), success=1, ecot_key=k))
    rows.sort(key=lambda x: x["episode_index"])
    schema = pa.schema([("episode_index", pa.int64()), ("src", pa.string()), ("instruction", pa.string()),
                        ("has_instruction", pa.bool_()), ("length", pa.int32()), ("env_key", pa.string()),
                        ("scene_group", pa.string()), ("split", pa.string()), ("fold", pa.int8()),
                        ("traj_idx", pa.int64()), ("success", pa.int8()), ("ecot_key", pa.string())])
    write_parquet(pa.Table.from_pylist(rows, schema=schema), paths.store_meta / "episode_table.parquet")
    atomic_write_json(paths.root / "derived" / "reason" / "pilot.json",
                      dict(runs=[[ecot_key(rel, e[0]) for e in run] for rel, run in chosen],
                           matched=len(rows), episodes=sum(len(r) for _, r in chosen), seed=args.seed,
                           order="sessions" if args.sessions else "ecot_ids", raw_keys=raw_keys))
    print(f"P13 pilot fetch: {len(rows)} episodes in {len(chunks)} chunks, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
