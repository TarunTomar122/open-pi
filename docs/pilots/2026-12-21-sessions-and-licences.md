# Pilots, 21 December 2026: Bridge sessions and dataset licences

Two cheap CPU-only pilots for the version-2 plan. Pilot 1 rebuilds the BridgeData V2 recording sessions at full scale and says which episodes follow on from which. Pilot 2 checks the licence of every dataset the plan might add.

## Pilot 1: Bridge recording sessions

### Headline

- **Every episode now has a place in its recording.** We matched 50,351 of the 50,418 raw teleoperated trajectories (99.87%) to their ECoT key, and so to our store. That covers 44,507 of the store's 44,518 teleoperated episodes (99.98%).
- **The order in the label files is not the recording order.** The Bridge conversion merged every session under a task folder into one file and shuffled it. Only 3.9% of episodes with consecutive ECoT ids are neighbours in the recording. `p13_chains.py` assumes the opposite, so its candidate links are almost all wrong (details below).
- **About 70% of the raw trajectories sit in a chain of two or more episodes whose scene carries over.** Our best estimate is 34,744 trajectories in 3,129 chains across 1,382 of the 2,379 sessions, with a median chain of 8 subtasks and 150 seconds. Every one of them comes from `bridge_data_v2`, `rss` or `icra`. The `bridge_data_v1` and `flap` sessions repeat one task with a reset by hand between tries, so they hold no chains.
- **The chains are play, not planned tasks.** The ten example sheets show the scene carrying over cleanly from one episode to the next, but the instructions read like "move the can to the upper side of the table, then move the purple cloth to the middle". A few short runs build on each other (stack a cylinder, put the cup on the tower, put the ball in the cup); none looks like "open drawer → put X in drawer → close drawer".

### How we did it

We never downloaded the 441 GB raw zip. Its central directory lists every file with its offset, and the server answers byte-range requests, so we fetched only small files:

1. **The index.** We reused the trajectory list that an earlier research pass had built from the central directory: 50,420 teleoperated trajectories in 2,379 timestamped session folders, median 20 per session. The `index` mode of `p14_sessions_fetch.py` rebuilds the same list; we have not run that mode end to end.
2. **States and instructions for all 50,420.** `obs_dict.pkl` (about 11 KB) and `lang.txt` for every trajectory, with no sampling: 628 requests of 70 trajectories each, two at a time with a 3-second pause, 25 minutes in total, no 429 answers. Two trajectories have no `obs_dict.pkl` in the zip. We keep the time stamps, the 7-number arm state at every step and the instruction (300 MB of JSON lines).
3. **Camera frames for the image check.** The last frame of one episode and the first frame of the next, for a stratified sample of 5,000 links (500 per source and arm class, topped up at random), plus every frame the example sheets need: 10,481 frames shrunk to 160 × 120, 421 requests, 22 minutes. A check of all 48,000 links would take about 96,000 frames and three to four hours at this pace, so we kept the sample.

The server limits request rates (it answered 429 to a burst early on) and sends the whole file if a request asks for overlapping ranges. So the fetcher merges nearby ranges, caps every response at the expected size, waits and retries on a 429, and checks every file against the CRC-32 in its zip header.

### a. From raw trajectory to our store

ECoT keys (and the TFDS `episode_metadata.file_path` behind them) name a converted file, `<source>/.../<task>/<NN>/{train,val}/out.npy`, not a session. The conversion pooled every session under `<NN>/` into that file, shuffled the pool and drew the validation tenth at random. Across 1,456 folders, the rank correlation between the recording order and the ECoT episode id has a median of −0.01. In one session, for example, traj2, traj5 and traj8 became episodes 2, 1 and 11, and traj1 and traj13 went to validation. The brief's reading, that the first 90% of each session went to train, does not hold.

So we match by content inside each folder:

| Rule | Trajectories |
|---|---|
| ECoT `n_steps` = raw steps − 1; ECoT's move primitives, recomputed from the raw arm states with `p3_join.ipec_primitives`, agree exactly at offset 0 (all but the last one, which uses the last raw state); same instruction | 44,112 |
| The same, but `n_steps` = raw steps − 2 and offset 1: some `bridge_data_v1` folders also dropped the first raw step | 5,974 |
| No exact match; the unique best candidate with the same length and instruction agrees on at least 90% of primitives | 265 |
| Unmatched | 67 |
| No `obs_dict.pkl` in the zip | 2 |

Ties (50) are identical twins: same length, instruction and primitives. We give each ECoT key to one trajectory only. The matched set splits into 44,507 TFDS-train episodes (our store holds 44,518 teleoperated ones) and 5,844 TFDS-val episodes (5,845 exist), which our store does not hold. The store's 8,674 scripted episodes have no session in the raw zip.

The last step, from ECoT key to our `episode_index`, is the P3 join. `p14_sessions.py` reads `derived/join/ipec_to_ecot.parquet` and fills the `episode_index` column from it. We ran it against the 420-episode join sample only (349 rows filled), so the full fill happens when it runs next to the full join.

**What this means for `p13_chains.py`.** Its candidate links are ECoT episodes `A` and `A + 1` in the same file. Of 47,175 such pairs, only 1,849 (3.9%) are neighbours in the recording. On the reasoning pilot's 83 candidates, 2 were neighbours and 81 were other episodes from the same session; of the 8 links it kept, 2 were neighbours. The "one candidate in five continues the scene" finding comes from that mix. Its candidates should come from the sessions table instead (section e).

### b. Gaps and arm continuity, all pairs

For every trajectory and the next one in its session (47,901 measured pairs), we take the gap between the last time stamp of one and the first of the next, and the arm's change across the gap.

| Source | Trajectories | Sessions | Arm still across the gap (< 1 cm, < 0.05 rad) | Median gap, arm still | Median gap, all |
|---|---|---|---|---|---|
| `bridge_data_v2` | 24,827 | 859 | 70.8% | 3.0 s | 4.9 s |
| `rss` | 9,162 | 466 | 79.0% | 2.4 s | 2.6 s |
| `icra` | 2,294 | 119 | 76.8% | 4.8 s | 5.7 s |
| `bridge_data_v1` | 13,192 | 815 | 0.8% | 9.3 s | 18.9 s |
| `flap` | 945 | 120 | 1.9% | 4.4 s | 17.4 s |

These agree with the earlier 247-pair sample (69%, 88%, 82% and 0%). Over all pairs the gap has quantiles p10 2.3 s, p50 8.2 s, p90 47.8 s and p99 213 s. On links with the arm still, the median is 2.7 s, the 90th percentile 10.4 s, and 1.2% exceed 60 s. One gap is negative (a clock step).

### c. Link classes

Each trajectory's link to the next one gets one class:

| Class | Rule | Count |
|---|---|---|
| `continuous` | same session, arm still, and the scene unchanged (or not checked) | 25,147 |
| `arm_jump` | same session, the arm moved, the scene unchanged (or not checked) | 8,172 |
| `scene_change` | same session, the image check says the scene changed | 324 |
| `repeat` | same session, the next episode has the same instruction | 14,258 |
| `end` | last trajectory of its session | 2,379 |
| `missing` | the next trajectory number is absent | 140 |

In the brief's three classes: continuous 25,147, arm jump within the same scene 8,172, and cut 17,101 (`scene_change`, `repeat`, `end`, `missing`).

**The image check.** We reuse `p13_chains.change` (mask the dark arm, count the 64 × 64 cells whose brightness changed by more than 25 levels after matching exposure) but grow the arm mask by 6 cells instead of 2 and cut at 0.05 instead of 0.035. With the original mask, a far arm move often counted as a scene change through its edges and shadow. By eye, on 30 random arm jumps in `bridge_data_v2`, 22 kept the scene; the wider mask misread 4 pairs where the original misread 8.

| Source | Scene unchanged, arm still (checked) | Scene unchanged, arm moved (checked) |
|---|---|---|
| `bridge_data_v2` | 98.8% (864) | 78.6% (576) |
| `rss` | 99.8% (649) | 78.8% (533) |
| `icra` | 100% (558) | 84.6% (500) |

**The `repeat` class.** Without it, the image check kept 30% of `bridge_data_v1` arm jumps. By eye, most of those were resets too: in one sheet the potato sits on the plate at the end of one try and back beside it at the start of the next, a change too small for the cell count. Every link in `bridge_data_v1` and `flap` turns out to repeat the instruction, because those sessions record one task many times. In `bridge_data_v2`, 1,158 links (4.8%) repeat the instruction; some of those may be honest continuations, so this rule trades a few real links for clean chains.

### d. Chains

A chain is a run of trajectories in one session joined by links that keep the scene. We give three views:

- **strict:** only `continuous` links;
- **estimated:** `continuous` and `arm_jump` links, where every unchecked link survives with the checked share for its source and arm class (a seeded draw), our best guess;
- **loose:** every `continuous` and `arm_jump` link, an upper bound.

| View | Chains of 2+ | Trajectories in them | Sessions with one | Median length | Median duration |
|---|---|---|---|---|---|
| strict | 5,551 | 30,698 | 1,305 | 4 | 43 s |
| estimated | 3,129 | 34,744 | 1,382 | 8 | 150 s |
| loose | 1,740 | 35,059 | 1,383 | 20 | 255 s |

**Length in subtasks** (number of chains; length 1 counts the trajectories outside any chain):

| Length | 1 | 2 | 3 | 4 | 5 | 6–7 | 8–10 | 11–15 | 16–20 | 21–30 | 31–50 | 51+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| strict | 19,722 | 1,726 | 1,044 | 642 | 474 | 528 | 476 | 301 | 275 | 69 | 11 | 5 |
| estimated | 15,676 | 324 | 301 | 297 | 211 | 329 | 371 | 395 | 586 | 247 | 64 | 4 |
| loose | 15,361 | 63 | 55 | 96 | 52 | 83 | 96 | 133 | 614 | 324 | 207 | 17 |

**Duration**, first step to last step (chains of 2+):

| Seconds | 0–29 | 30–59 | 60–119 | 120–239 | 240–479 | 480–959 | 960–1,919 | 1,920+ |
|---|---|---|---|---|---|---|---|---|
| strict | 1,858 | 1,678 | 1,134 | 696 | 136 | 37 | 11 | 1 |
| estimated | 293 | 454 | 602 | 943 | 560 | 219 | 50 | 8 |
| loose | 56 | 102 | 144 | 501 | 524 | 246 | 135 | 32 |

**By source** (estimated view): `bridge_data_v2` 2,177 chains holding 23,411 trajectories; `rss` 769 and 9,055; `icra` 183 and 2,278; `bridge_data_v1` and `flap` none. A session holds 20 trajectories at the median, and the bump at 16–20 in the loose view is whole sessions.

**Seen from our store.** The store holds TFDS train only, so each of the 5,844 validation episodes inside a session breaks its chain in two. Counting train episodes only: strict 6,167 chains holding 26,074 episodes, estimated 5,089 chains holding 30,054 (about two thirds of the store's teleoperated episodes), loose 4,281 chains holding 30,597. Adding the TFDS validation split (O2 in docs/data.md, 15.4 GB) would rejoin them.

**The ten example sheets** (`docs/pilots/2026-12-21-sessions/chain_00.jpg` … `chain_09.jpg`; each row is one episode's first and last frame with its instruction and the link to the next):

| Sheet | Session | What we see |
|---|---|---|
| 00 | `bridge_data_v2`, toy kitchen 2, `many_skills` | 8 episodes. Each starts exactly where the last ended: move the black object, the spatula, the cloth with the can, the black object again, the spatula, the cloth, the can, the spatula |
| 01 | `icra`, toy kitchen 6, reset-free combo | 5 episodes on the stove: can, orange pot, green cloth, orange cup; the last instruction is just "take" |
| 02 | `rss`, toy kitchen 2, `pnp_push_sweep` | 8 episodes; the arm returns home between most, the objects stay put: pot, butter dish, pepper, cloth, pot onto towel, cheese, pot, towel |
| 03 | `bridge_data_v2`, dark wood table, `drawer_pnp` | 3 episodes: doll, green object, plush toy; the drawer is never used |
| 04 | `icra`, dark wood table, reset-free push and sweep | 8 episodes: cloth, blue object, can, can, cloth, can. Two labels are wrong: "the robotic arm did not move", and "put the wooden spatula in the left side of the sink" with no sink in view |
| 05 | `rss`, toy kitchen 7, `pnp_sweep` | 8 episodes with some sense: pot on cloth, spoon, pan, orange into the pot, towel, fork, orange onto the towel, pot |
| 06 | `bridge_data_v2`, toy kitchen 2, `stack_blocks` | 8 episodes that build on each other: grab the ball, cylinder on the arch, ball, cup on the tower, ball in the cup, move the cup with the ball, cylinder on cylinder, ball in cup |
| 07 | `icra`, toy sink 1, reset-free | 8 episodes, one gap of 227 s with the scene untouched; "put it between the two right burners" in a sink scene is a wrong label |
| 08 | `rss`, toy kitchen 6, `pnp_sweep` | 8 episodes on the stove: tomato, fork, tomato, pot, fork, cloth, pot, tomato onto the cloth |
| 09 | `bridge_data_v2`, dark wood table, `many_skills` | 8 episodes: lid on pot, can, fork, lid off, can, pot, fork, lid back on |

So the chains are real: in all ten, each episode's first frame matches the previous one's last frame, and the scene carries over. They suit memory of what moved where and what comes next in the scene, but not long tasks with a goal, and some labels are wrong or empty. Across all trajectories, 6,611 have no instruction. `image_check_sheet.jpg` in the same folder shows 48 checked links sorted by score, with the ones above the cut in red.

### e. The sessions table

`$DATA_ROOT/derived/sessions/sessions.parquet`, 50,420 rows (one per raw teleoperated trajectory), 2.3 MB:

| Column | Meaning |
|---|---|
| `raw_key` | `<source>/.../<YYYY-MM-DD_HH-MM-SS>/traj<i>` |
| `session_id` | the timestamped folder |
| `source` | `bridge_data_v2`, `bridge_data_v1`, `rss`, `icra`, `flap` |
| `order` | trajectory number in the session |
| `n_steps` | raw steps (ECoT `n_steps` + 1, or + 2 where the first step was dropped) |
| `instruction` | first line of `lang.txt` |
| `ecot_key` | `<rel path>#<episode id>`, null if unmatched |
| `tfds_split` | `train` (in our store) or `val` |
| `episode_index` | our store's episode, from the P3 join; null until that join is present |
| `t_start`, `t_end` | Unix time of the first and last step |
| `link_next` | the class of the link to the next trajectory (section c) |
| `gap_s`, `arm_dist_m`, `arm_rot_rad`, `grip_change` | the measures across that link |
| `image_change` | the image score, null if not checked |

The table holds folder names and instructions only, no frames. The run also writes `report.json` (every number above) and the sheets under `$DATA_ROOT/derived/sessions/`.

### Next steps we suggest

- Point `p13_chains.py` at the sessions table: link `A` to `B` when `B` follows `A` in the session and `link_next` is `continuous` (or `arm_jump` with its image check passed).
- Run the image check on every link on the cluster, from the frame store (D1) instead of the raw zip, so no link relies on the estimate. Only the 5,844 validation episodes would still need frames from the zip.
- Decide whether to add the TFDS validation split, which rejoins chains at no labelling cost.

### How to rerun

```
uv run stages/00-set-the-table/data/p14_sessions_fetch.py index     # or copy an existing trajs.jsonl
uv run stages/00-set-the-table/data/p14_sessions_fetch.py obs       # about 25 minutes
uv run stages/00-set-the-table/data/p14_sessions.py                 # writes image_keys.txt
uv run stages/00-set-the-table/data/p14_sessions_fetch.py images --keys $DATA_ROOT/derived/sessions/image_keys.txt
uv run stages/00-set-the-table/data/p14_sessions.py                 # repeat these two until no frames are missing
```

The last two steps repeat because the script picks the example chains from chains whose links pass the image check; when a check breaks a picked chain, the next run picks another and asks for its frames. Three rounds sufficed here.

## Pilot 2: licences

We read each licence on the dataset's own page, card, repository or paper, and we quote it. "OK" means the terms allow open Apache-2.0 code and fully open weights: no non-commercial (NC) or no-derivatives (ND) clause. CC BY 4.0 is OK with attribution; we never redistribute the data itself.

### Summary

- **OK:** DROID, Fractal / RT-1, BC-Z, Taco Play, Language-Table (with a caveat), RoboVQA, the Cosmos-Reason1 Bridge annotations, the LeRobot SO-100/101 community sets, and every Open X-Embodiment subset in the table below.
- **Excluded:** EgoPlan-IT (CC BY-NC 4.0, built on Epic-Kitchens, which is also NC) and Something-Something v2 (research-use licence from Qualcomm).
- **In by approval, for the value expert only (updated 24 December):** SOAR. The code says MIT and the data release still states no licence, but we now have approval to use it. It never trains the policy and we never redistribute it ([pilot](2026-12-24-soar.md)).
- **Unclear:** ShareRobot (no licence on the card; the RoboBrain code repository is Apache-2.0, which does not clearly cover the data). We would ask the authors before using it.
- **One correction to our own notes:** docs/data.md lists DROID as Apache-2.0, which is the Hugging Face card of the LeRobot copy. The DROID paper releases the data under CC BY 4.0. Both allow our use, but attribution follows CC BY.
- **One correction to the brief:** the Open X-Embodiment spreadsheet has no licence column. The project's README puts "all other materials" (everything that is not software) under CC BY 4.0. Per-dataset tags exist only on third-party copies, so the table below gives the umbrella licence, the LeRobot copy's tag and, where we found one, the original authors' own statement.

### Candidate datasets

| Dataset | Licence and source | Quote | Verdict | Download size and format |
|---|---|---|---|---|
| SOAR | Code: MIT ([GitHub README badge](https://github.com/rail-berkeley/soar)). Data: no licence on the [release folder](https://rail.eecs.berkeley.edu/datasets/soar_release/), in its `dataset_info.json`, on the [project page](https://auto-improvement.github.io/) or in the [paper](https://arxiv.org/abs/2407.20635). A Hugging Face copy (`Gaugou/Soar`) says Apache-2.0, but a third party wrote that | README: "License: MIT" (badge) | **In by approval** (24 December), for the value expert only; never redistributed. The release itself states no licence | RLDS 1.0.0: 45.8 GB success + 99.0 GB failure (1,536 TFRecord shards, `dataset_info.json`); a NumPy zip of 25 GB. 30,582 WidowX episodes |
| Fractal / RT-1 (`fractal20220817_data`) | Open X-Embodiment umbrella: CC BY 4.0 ([OXE README](https://github.com/google-deepmind/open_x_embodiment#license-and-disclaimer)); the RT-1 code repository is Apache-2.0 | "All other materials are licensed under the Creative Commons Attribution 4.0 International License (CC-BY)." | **OK.** Note: docs/data.md keeps the Google robot out of training for the stage-6 test; adding Fractal or BC-Z ends that | RLDS 111.1 GB, 73,499 episodes (OXE sheet); LeRobot copy `IPEC-COMMUNITY/fractal20220817_data_lerobot` 21.9 GB |
| DROID | CC BY 4.0 ([paper](https://arxiv.org/abs/2403.12945)); LeRobot copy `lerobot/droid_1.0.1` tagged Apache-2.0 | "We open-source the full DROID dataset under CC-BY 4.0 license" | **OK** (attribution). Drop `collector_id` and `building` on arrival (docs/data.md, 1d) | RLDS 1.7 TB, 92,233 episodes (OXE sheet); LeRobot v2 copy 415 GB |
| LeRobot SO-100/101 community sets | `HuggingFaceVLA/community_dataset_v1`, `_v2`, `_v3` cards: Apache-2.0. Individual uploads vary: of the first 1,000 Hub sets matching "so100", 824 say Apache-2.0, 170 state nothing, 4 MIT; for "so101", 814 Apache-2.0, 170 nothing, 14 MIT and 2 non-commercial (CC BY-NC, CC BY-NC-SA). A random 40 of the 128 sets inside v1 all say Apache-2.0 | v1 card: `license: apache-2.0` | **OK** for the curated v1 to v3 aggregations. For any set taken directly from the Hub, keep only those tagged Apache-2.0, MIT or CC BY | v1 259 GB (128 sets), v2 264 GB (340 sets), v3 758 GB (46 robot types); LeRobot format (Parquet plus MP4) |
| Taco Play | CC BY 4.0 on the authors' [Kaggle page](https://www.kaggle.com/datasets/oiermees/taco-robot) (the homepage in the TFDS catalogue) | Kaggle licence field: "Attribution 4.0 International (CC BY 4.0)" | **OK** | RLDS 47.8 GB, 3,242 episodes (OXE sheet); Kaggle original 78.9 GB; LeRobot copy 1.1 GB |
| BC-Z | CC BY 4.0 on Google's [Kaggle page](https://www.kaggle.com/datasets/google/bc-z-robot) | Kaggle licence field: "Attribution 4.0 International (CC BY 4.0)" | **OK** (Google robot: see the Fractal note) | RLDS 80.5 GB, 39,350 episodes (OXE sheet); Kaggle original 36.8 GB; LeRobot copy 15.4 GB |
| Language-Table | The [repository](https://github.com/google-research/language-table) is Apache-2.0; its README states no separate data licence. OXE umbrella: CC BY 4.0 | LICENSE file: "Apache License, Version 2.0" | **OK**, reading the data as covered by the OXE umbrella or the repository licence; neither allows NC limits | RLDS 399.2 GB, 442,226 episodes (OXE sheet); LeRobot copy 81.0 GB |
| Cosmos-Reason1 SFT, Bridge part | CC BY 4.0 ([card](https://huggingface.co/datasets/nvidia/Cosmos-Reason1-SFT-Dataset)) | "The use of this dataset is governed by CC-BY-4.0" and "This dataset is ready for commercial/non-commercial use." | **OK.** The card releases text only for Bridge; the videos come from Bridge itself (CC BY 4.0) | `bridgev2/` 1.22 GB in 2 JSON files (understanding, reasoning), 258k SFT pairs |
| RoboVQA | Code Apache-2.0, everything else CC BY 4.0 ([repository README](https://github.com/google-deepmind/robovqa)) | "All other materials are licensed under the Creative Commons Attribution 4.0 International License (CC-BY)." | **OK** | Videos and TFRecords, about 87 GB (docs/data.md, 1d); the Cosmos-Reason1 copy is 81.7 GB of tar.gz plus JSON |
| EgoPlan-IT | CC BY-NC 4.0 ([paper](https://arxiv.org/abs/2312.06722), licence section); built on Epic-Kitchens-100 (CC BY-NC 4.0) and Ego4D (own licence). The code repository is BSD-3-Clause | "EgoPlan-Bench datasets, including EgoPlan-Val, EgoPlan-Test, and EgoPlan-IT, are also released under the CC BY-NC 4.0 License" | **Excluded** (NC) | One JSON of 50K samples on Google Drive ([repository](https://github.com/ChenYi99/EgoPlan)); the videos must come from Epic-Kitchens-100 and Ego4D |
| ShareRobot | No licence on the [card](https://huggingface.co/datasets/BAAI/ShareRobot) (no `license` field, no licence text); the [RoboBrain repository](https://github.com/FlagOpen/RoboBrain) is Apache-2.0 | (none) | **Unclear**, so not used (as docs/data.md already says). Its frames come from Open X-Embodiment sets, which are CC BY | 351 GB on Hugging Face (planning, affordance and trajectory folders; JSON plus images) |
| Something-Something v2 | Qualcomm "Data License Agreement – Research Use" ([Qualcomm page](https://www.qualcomm.com/developer/software/something-something-v-2-dataset); the Hugging Face card links the same document) | Card: "License is a one-page document as defined by QualComm"; the dataset page says it "is available for research purposes" | **Excluded** (research use only) | 220,847 WebM clips in a split TGZ archive, 19.4 GB (Qualcomm page) |

### Open X-Embodiment subsets

The spreadsheet gives episodes and sizes but no licence. Every subset falls under the OXE umbrella, CC BY 4.0. The LeRobot column is the `license` tag on the `lerobot/<name>` copy, where one exists; LeRobot's porters chose it, so it is a hint, not a source. The last column names the original authors' own statement where we found one. None of the subsets carries an NC or ND clause anywhere we looked, so all are **OK** with attribution. Sizes are the RLDS download in the OXE sheet.

| Subset (registered name) | Robot | Episodes | RLDS GB | LeRobot tag | Original authors' statement |
|---|---|---|---|---|---|
| `fractal20220817_data` | Google Robot | 73,499 | 111.1 | (no copy) | RT-1 code Apache-2.0 |
| `bridge` | WidowX | 25,460 | 387.5 | (no copy) | CC BY 4.0 (Bridge site) |
| `bc_z` | Google Robot | 39,350 | 80.5 | (no copy) | CC BY 4.0 (Kaggle) |
| `kuka` | Kuka iiwa | 580,392 | 778.0 | (no copy) | none found |
| `taco_play` | Franka | 3,242 | 47.8 | CC BY 4.0 | CC BY 4.0 (Kaggle) |
| `jaco_play` | Jaco 2 | 976 | 9.2 | CC BY 4.0 | none found |
| `berkeley_cable_routing` | Franka | 1,482 | 4.7 | Apache-2.0 | none found |
| `roboturk` | Sawyer | 2,144 | 45.4 | Apache-2.0 | none found |
| `viola` | Franka | 135 | 10.4 | none | code MIT |
| `berkeley_autolab_ur5` | UR5 | 896 | 76.4 | CC BY 4.0 | none found |
| `toto` | Franka | 901 | 127.7 | MIT | none found |
| `language_table` | xArm | 442,226 | 399.2 | (no copy) | repository Apache-2.0 |
| `stanford_hydra_dataset_converted_externally_to_rlds` | Franka | 550 | 72.5 | MIT | none found |
| `austin_buds_dataset_converted_externally_to_rlds` | Franka | 50 | 1.5 | MIT | none found |
| `nyu_franka_play_dataset_converted_externally_to_rlds` | Franka | 456 | 5.2 | MIT | none found |
| `furniture_bench_dataset_converted_externally_to_rlds` | Franka | 5,100 | 110 | none | code MIT |
| `ucsd_kitchen_dataset_converted_externally_to_rlds` | xArm | 150 | 1.3 | MIT | none found |
| `austin_sailor_dataset_converted_externally_to_rlds` | Franka | 250 | 18.9 | MIT | code MIT |
| `austin_sirius_dataset_converted_externally_to_rlds` | Franka | 600 | 6.6 | MIT | code MIT |
| `dlr_edan_shared_control_converted_externally_to_rlds` | DLR EDAN | 100 | 3.1 | MIT | none found |
| `iamlab_cmu_pickup_insert_converted_externally_to_rlds` | Franka | 520 | 50.3 | Apache-2.0 | none found |
| `utaustin_mutex` | Franka | 1,500 | 20.8 | MIT | none found |
| `berkeley_fanuc_manipulation` | Fanuc Mate | 415 | 8.9 | MIT | none found |
| `cmu_stretch` | Hello Stretch | 135 | 0.7 | MIT | none found |
| `fmb` | Franka | 1,804 | 356.5 | Apache-2.0 | none found |
| `dobbe` | Hello Stretch | 5,208 | 21.1 | (no copy) | code MIT |
| `droid` | Franka | 92,233 | 1,670 | Apache-2.0 (`droid_1.0.1`) | CC BY 4.0 (paper) |

All OXE subsets come as RLDS (TFRecord) shards; the LeRobot copies are Parquet plus MP4.
