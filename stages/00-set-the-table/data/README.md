# Stage 0: the Bridge data pipeline

This folder turns the public BridgeData V2 copy on Hugging Face into the files every later stage trains on: a JPEG frame store, the label join, the splits, the normalisation statistics, per-frame subtask labels and the stage-1 text embeddings. It follows [docs/data.md](../../../docs/data.md), steps P0 to P9 and P12 (the stage-2 image-text data).

Each step is one script with its own dependencies written at the top (PEP 723), so `uv run` builds the right environment. Only `p7_text.py`, `p8_latents.py`, `p9_loader_test.py` and `p12_verify.py` need PyTorch. Every script writes its checks to `derived/checks/<step>.json` and exits with an error if an automatic check fails, so a chain of jobs stops at the first problem. Every step skips work that is already finished and writes each file under a temporary name before renaming it, so any step can rerun after a failure.

## Where the data goes

All data lives under one root folder, named by the environment variable `OPI_DATA` (default `~/open-pi-data`). docs/data.md calls it `$DATA_ROOT`.

```
raw/ipec/                       the IPEC copy: meta/, data/ (one Parquet file per episode), videos/ (image_0 only)
raw/labels/ecot/                embodied_features_bridge.json
raw/labels/steering/            the four steering label files
raw/weights/<org>--<name>/      Qwen3-1.7B-Base, SigLIP 2 base and large, FAST, the Wan 2.1 VAE; torchvision/resnet18-*.pth
datasets/bridge_jpeg/
  frames/chunk-XXX.tar          the JPEG bytes, one tar member per frame (XXX = 000 ... 053)
  data/chunk-XXX.parquet        one row per frame: the IPEC columns, the frame's offset and size in the tar,
                                pixel_std and jpeg_psnr
  labels/chunk-XXX.parquet      raw_step, subtask, subtask_src (P7)
  reports/chunk-XXX.json        what P4 measured for each chunk
  meta/episode_table.parquet  splits.json  env_map.csv  stats.json
  meta/text_siglip2_base.npy  text_siglip2_base.parquet
raw/image_text/                 P12 downloads: cauldron/<config>/*.parquet, sat/SAT_static.parquet, vg/*.zip, manifest.json;
                                robot_extra/{robopoint,refspatial,libero}/ and robot_extra/manifest.json (group F)
datasets/bridge_latents/        P8: shards/shard-XXX.npy (float16 latents) and .parquet/.json, index.parquet, plan, report.json
derived/imagetext/              P12 output: images/<task>.tar, records/<task>.parquet, reports/<task>.json,
                                prep/vg_*.parquet, index.parquet (all records), manifest.json (licences, counts)
derived/join/                   ipec_to_ecot.parquet, unmatched.csv, join_log.json (and sample/ for the 4% run)
derived/checks/                 the checks of every step, and picture sheets to look at
```

## How to run it

On the cluster, from the login machine, one command submits the whole chain as Slurm jobs that wait for each other:

```
bash cluster/run-data-pipeline.sh                # download in a CPU job, then everything
bash cluster/run-data-pipeline.sh --chunk0       # or first: P2 and P4 on chunk 0 only, to measure size and time
bash cluster/run-data-pipeline.sh --no-download  # if the download ran on the login machine instead
```

The job scripts in `cluster/` are kept out of the repository because they name the cluster's partitions and cards. The chain is: P1 → P2 → P3 and P4 (P4 is an array of 54 tasks, 8 at a time) → P4 check → P5 → P6, and P7 → P7 text → P9.

The image-text data (P12) has its own chain, because only its Bridge part needs the Bridge pipeline:

```
bash cluster/run-imagetext-pipeline.sh                    # download, build, Bridge grounding, check
bash cluster/run-imagetext-pipeline.sh --p3 ID --p5 ID    # the Bridge part waits for these jobs
```

The chain is: P12 download → P12 build (an array of 98 tasks, 8 at a time); P3 and P5 → P12 Bridge; both → P12 check. All of it runs on CPUs only. The second-detector check of the Bridge boxes (P12 verify) runs after P12 Bridge as its own job on one 71 GB GPU slice; fetch its weights on the login machine first with `bash cluster/opi-data-p12-verify.sbatch --fetch`, then `sbatch cluster/opi-data-p12-verify.sbatch`.

The large Bridge grounding set (about 2 million questions, docs/data.md D7) has its own three jobs, after P3, P4 and P5:

```
sbatch cluster/opi-data-p12-bridge-big.sbatch                    # CPU: build the shards
J=$(sbatch --parsable cluster/opi-data-p12-verify-big.sbatch)    # GPU array on 11 GB cards: OWLv2 on the boxes
sbatch --dependency=afterok:$J cluster/opi-data-p12-verify-big-merge.sbatch   # CPU: the checked shards into records/d7/
```

Any step also runs on its own from the repo root, for example `uv run stages/00-set-the-table/data/p3_join.py --sample`. Most steps have a test option (`--episodes`, `--only-present` or `--partial`) so the chain can be tried on a few episodes on a laptop.

The download goes through `huggingface_hub`. The IPEC copy is about 106,000 small files, and the Hub limits how many files one client may fetch per few minutes, so this step takes hours rather than minutes. It is resumable: `p1_download.py` restarts the download after a network error, and a rerun skips files that are complete.

## The steps, what they make, and their checks

**P0, `p0_setup.py`.** Creates the folders and checks that PyAV can decode AV1 and Pillow can write JPEG. It records the package versions and the pinned repository commits in `versions.json`. (The simulator packages of docs/data.md P0 belong to the simulator setup, not here.)

**P1, `p1_download.py`.** Downloads R1 (the IPEC copy: `meta/`, `data/` and the `image_0` videos), R2 (ECoT), R3 (steering), R5 and R6 (model weights), each pinned to a fixed commit. Checks: 53,192 Parquet files and 53,192 videos; `meta/info.json` says 1,893,026 frames and format v2.0; the ECoT file's size equals the Hub listing and its SHA-256 equals the one we recorded; the checksums of all label files are written to `raw/labels/checksums.json`.

**P2, `p2_format_checks.py`.** Checks that the IPEC copy is LeRobot format v2.0 (no current LeRobot release reads it, which is why this project has its own loader), and that episode 0's video decodes to exactly 26 frames, its Parquet length. It saves a sheet of frames for the squash-or-crop question, which needs a person to compare it with simulator frames.

**P3, `p3_join.py`.** Matches every IPEC episode to its ECoT and steering labels, as docs/data.md section 4 describes, with all the strict rules of section 4.5. Run it with `--sample` first: on the fixed 2,153-episode sample every episode that is long enough to fingerprint must match. Checks after the full run (docs/data.md 4.8): every match scores 1.0 at offset 1 and about 0.59 at offsets 0 and 2; no ECoT key is used twice; 38,454 rows map to steering labels and 8,674 are scripted, less any unmatched; at least 99.5% match and at most 266 do not; the near-miss count is reported.

**P4, `p4_frames.py` and `p4_check.py`.** Decodes the `image_0` video of every episode once and stores each frame as a JPEG at quality 90, at its own 256 × 256 pixels, in one tar file per chunk of 1,000 episodes. Each frame also gets its pixel standard deviation and the PSNR between the JPEG and the decoded video frame. Checks: the decoded frame count equals the Parquet length for all 53,192 episodes; fewer than 0.1% of frames are blank (pixel standard deviation below 2); 200 random frames, read back through the tar index, are within 38 dB PSNR of a fresh decode of the video; the store's size. Two sheets need a person: 20 random first frames, and strips of frames around the moment the gripper is told to close, for 20 episodes (the image half of the alignment test in docs/data.md 4.6). After everything passes and the sheets look right, `p4_check.py --delete-videos` removes the 11.34 GB of videos.

**P5, `p5_splits.py`.** Gives each episode an environment key from its ECoT path and a scene group from `env_map.csv`, then makes the splits: `test_env` holds the scene groups `robot_desk`, `tool_chest` and `realkitchen1`; `val` is 4% of the rest, stratified by source and by whether there is an instruction; `train` is everything else; `fold` is a fixed hash of the ECoT key, mod 2. It writes `meta/episode_table.parquet` and `meta/splits.json`. Checks: no scene group is in both `test_env` and `train` or `val`; one row per matched episode; `test_env` is 2,523 episodes. Two sheets need a person: one first frame per scripted folder (a folder that shows a held-out scene must be moved to it in `env_map.csv`), and first frames of the held-out scenes, to compare with the simulator's background photographs.

**P6, `p6_stats.py`.** Computes the mean, standard deviation, 1st and 99th percentiles, minimum and maximum of every action and state number on the training split of the stage 1–4 set, and writes `meta/stats.json`. Checks: on 100 episodes each action equals the next state minus the current one, within 1e-5 (so the standard Bridge fix is present exactly once); the percentiles of a random 10% of episodes agree within 3% of the range; over 95% of normalised values fall in −1 … 1.

**P7, `p7_labels.py` and `p7_text.py`.** Writes the per-frame `subtask` and `subtask_src` columns, read at raw step `j + 1`: the cleaned steering subtask, or for instruction episodes without steering labels the cleaned ECoT subtask (unless it is only movement words), or nothing. Then `p7_text.py` caches one SigLIP 2 text embedding per distinct instruction for stage 1, and counts the subtask's length in Qwen3 tokens. Checks: the episode-0 unit test of docs/data.md 4.6 (frame 5 gives "grasp the spoon in the basket" and the ECoT primitive "close gripper"; frame 0 gives "reach for the spoon in the basket"); about 1,298,818 frames carry a steering subtask; one finite embedding per instruction.

**P8, `p8_latents.py` and `latents.py`.** Encodes the stage-3 subset (about 9,000 whole training episodes and 300 validation episodes, spread evenly over scenes and instructions; about 316,000 frames) with the frozen Wan 2.1 VAE, one frame at a time, in float16, and stores normalised 16 × 32 × 32 latents in shards of 128 episodes. It runs as an array of GPU jobs and skips finished shards. On one-frame clips it runs each causal 3D convolution as the equal 2D one, which cuts the work per frame from 436 to 153 GFLOP with the same result. Fetch the weights and write the plan on the login machine with `bash cluster/opi-data-p8-latents.sbatch --fetch`; the job script's header lists the benchmark, encode and merge commands. Checks: float16 against float32 (`--bench`); row count, no non-finite or all-zero rows, channel means near 0; 200 decoded latents next to their originals on four sheets, for a person. `latents.LatentCache` reads the cache, and `loader.BridgeFrames(split, latents=True)` adds `future_latents` (frames j + 5 and j + 10) to each sample. `test_latents.py` tests both on a fake data root.

**P9, `p9_loader_test.py`.** Draws 10,000 random samples from each of `train`, `val` and `test_env` through a PyTorch DataLoader with 8 workers. Checks: zero failures, correct shapes, every number finite and normalised, the action chunk padded with no motion past an episode's end; it reports samples per second. The loader itself is `loader.py` (no PyTorch inside), and training code will use the same class.

**P12, the stage-2 image-text data.** Six scripts; docs/data.md, step P12, gives the targets and the reasons.

- `imagetext.py` holds what they share: the sources and their pinned commits, the licences, the record format, the image transform and the text format of boxes and points. The docstring at its top is the reference for all three.
- `p12_download.py` downloads The Cauldron's `vqav2`, `localized_narratives`, `aokvqa`, `visual7w`, `vsr` and 9 of 24 `clevr` shards, SAT's `SAT_static.parquet`, and Visual Genome 1.2 over HTTP (in 512 MiB segments over 8 connections, each resumable). It turns the Visual Genome JSON files into three Parquet tables and writes `raw/image_text/manifest.json` with every file, size, commit or checksum, and licence. Checks: every file has the size the Hub or the server lists.
- `p12_build.py` turns each source into records, one task per Cauldron shard, one for SAT and one per 10,000 Visual Genome images. Every image is resized to 256 × 256 (a plain resize, no crop or padding) and stored as JPEG in one tar per task, as in the frame store. It keeps a fixed 1-in-83 slice of VQAv2 images apart as the held-out set of the stage-2a gate.
- `p12_bridge.py` builds the Bridge grounding records (D7) from the ECoT boxes and gripper positions. The records point into the frame store, so no JPEG is copied. Checks: training records come only from `train` episodes and held-out ones only from `val`; every coordinate is on the 0–1000 grid; the gripper's pixel position correlates with the robot state; a sheet of 24 records with the answers drawn on the frames, for a person.
- `p12_verify.py` checks every Bridge box question with a second detector, OWLv2, and drops the boxes it does not confirm: a box stays only if OWLv2 finds the named object with score at least 0.1 and overlap (IoU) at least 0.5. It runs in shards of 5,000 records on a GPU in bfloat16, resumes after an interruption, and keeps the raw detections, so `--merge-only --iou X --min-score Y` tries other thresholds in seconds. It writes `records/bridge_verified.parquet`, `reports/bridge_verify.json` (kept and dropped per object name, overlap and score histograms) and a sheet of 48 kept and 48 dropped boxes (`derived/checks/p12_verify_sheet.png`). The loader reads the verified file in place of the index's Bridge rows when it exists, so P12 check need not run again. `--fetch` downloads the pinned weights.
- `p12_bridge_big.py` builds the large Bridge grounding set: about 2.3 million questions before the box check, in nine kinds (boxes, the gripper now and in 1 second, future traces and traces through the present, object lists, left or right, closer to the gripper, the next move), on every second frame of the `train` episodes, plus a held-out shard of 6,000 questions from `val`. It writes one shard per frame-store chunk under `records/bridge_big/` (records, plus a `.boxes.parquet` with every box a record relies on), `records/bridge_big/index.json` (the shard list) and a sheet of 45 records with the answers drawn (`derived/checks/p12_bridge_big_sheet.png`). A rerun skips finished shards. `p12_verify.py --set big` then checks the boxes, all object names of a frame in one detector pass, as an array over 11 GB cards, and its `--merge-only` run writes the checked training shards to `records/d7/`, which the image-text loader reads, and the held-out shard to `records/d7_heldout/`. `--mode track` checks only 3 frames per (episode, object) instead of every frame; `--simulate-track` reports what that rule would keep.
- `grip_frozen.py` finds the gripper tracks that sit still on something else while the robot moves: mostly the blue and yellow power tool in the lower left corner of the toy kitchens. It compares the points in the records with the robot's own positions and writes `grip_frozen.csv` (episode, first and last frame): 327 episodes whose whole track is frozen and 395 with a frozen run in the corner, of 49,292. Under `--recipe v2` the loader leaves the training questions out that use those frames (`frozen_grip=True`; v1 keeps its records): 6,494 of 2,219,701 (point 2,399, point in 1 second 2,184, trace 711, path 375, closer 825). By eye on 26 December: of 36 random episodes of each kind, all 36 runs and 35 whole tracks were wrong (1 unclear), and none of 50 episodes seen before with the gripper really in the corner, or really still, is on the list. Questions with only one or two corner points stay, and roughly half of those are wrong too.
- `grip_camera.py` finds the gripper points that disagree with the camera. ECoT fitted one camera per episode, and where its detector followed a toy or a bottle, the points of the whole episode, or of a part of it, are in the wrong place though they move. Each point is compared with the cameras of up to six other groups of episodes whose pictures show the same view: 2,589 cameras, 38,457 of 48,583 episodes judged. A point more than 150 units (of 1,000) from all of them is wrong: 33,066 of 1,116,792, in 5,704 episodes. In two kitchens every point in the lower left corner is on the power tool and goes. By eye on 26 December: 44 of 48 random dropped points were wrong (the other 4 close to right or unclear), and 95 of 96 random kept ones right. 10,126 episodes have no such neighbours and are not judged. The reasoning labels hold the same points; `reason_ends.load_clean` takes them out there.
- `record_fixes.py` holds run v2's other repairs of the training records (`ImageTextRecords(fixes=True)`, on under `--recipe v2`; v1 and the held-out records are untouched). Left out, of 2,213,207 Bridge questions: 32,950 with a gripper point from `grip_camera.csv`; 22,501 of the 24,134 "stop" answers to "how will the robot move", where the arm does move 0.8 cm or 0.05 rad or more (ECoT counts from 3 cm; `bridge_rest.csv` lists the true ones); 85,686 of 150,099 object lists, with one name only (60,579) or a name that no checked box of the episode confirms; and 43,317 questions asked twice about the same frame. Rewritten: 69,491 Visual7W turns lose a doubled "Question: " and "Answer: ", 8,437 of 16,923 A-OKVQA turns a doubled "Answer: ", and 18,005 of 910,784 RefSpatial 2D turns are taken out of their records: 17,802 like "You are a hiker ..." with a point or a decimal number, which a model wrote from points in another axis order, and 203 more that say "point coordinates", most of them with the point left out ("located at point coordinates, so ..."). The 43,683 other scene turns, without a number, stay.
- `p12_check.py` joins every table into `derived/imagetext/index.parquet`, marks as `excluded` any training image within 4 bits of a held-out VQAv2 image's hash (the same COCO photo appears in several sources), counts against the targets, runs the loader on 2,000 records and draws a sheet per group. The loader is `imagetext_loader.py`; like `loader.py`, it has no PyTorch in it.

- `p12_robot_download.py` and `p12_robot_build.py` add group F, grounding on robot and simulated scenes that are not Bridge (docs/data.md, R18–R20 and P12, "Varied robot scenes"): RoboPoint's synthetic kitchens (part 00 of its `object_ref` and `region_ref` archives), RefSpatial's simulated tabletops, and LIBERO-90, whose segmentation masks give exact object boxes, gripper points and traces. The download (about 100.5 GB) only downloads, so it can run on a machine with internet and no spare CPUs. The build reads each image archive as a gzip stream without unpacking it, cuts it into shards of 10,000 images (LIBERO: 16 TFRecord files per shard, read by a small TFRecord parser of our own, so there is no TensorFlow), drops near-duplicate images by their hash, and skips finished shards on a rerun. It writes `reports/robot_extra.json` with every shard and the counts, and a sheet of 30 records with the answers drawn (`derived/checks/p12_robot_sheet.png`). `p12_check.py` adds the group-F shards to the index when that report exists. Job: `bash cluster/opi-data-p12-robot-extra.sbatch --fetch` on the login machine, then `sbatch cluster/opi-data-p12-robot-extra.sbatch`. The loader gives group F no weight until the stage-2b mix names it.

- `eo_grounding.py` packs group G, boxes and points on pictures of real robots other than Bridge's, from EO-Data1.5M at a pinned commit: 91,407 records with 198,075 questions, 54,629 of the records boxes (AgiBot World, BC-Z, Language Table, Kuka, FMB) and 36,778 points (mostly Fractal). **Private only:** 28% of the records show AgiBot World frames (CC BY-NC-SA 4.0), so the set stays on the private data volume, in a folder of its own (`derived/grounding/eo`), and is never pushed to a public repository. A robot gives boxes only if at most 15% of those looked at were wrong after the filters (`BOX_SCORES`); that leaves out DROID, Fractal, RoboMIND, FurnitureBench, Bridge and every robot nobody looked at. Weighted by what is packed, about 7% of the boxes are wrong. Kuka and Language Table are at most 10% of the records each. No Bridge picture is taken, and the pack stops if any picture is within 4 bits of the hash of one of the 794 held-out Bridge box pictures: over the whole set, the closest picture from another robot is 5 bits away, and Bridge's own pictures come down to 0. Pictures from the validation episodes of run v2's robot stores are left out too (`eo_val_overlap.csv`): 910 records that would otherwise be packed, found by comparing the pictures, since EO-Data names no episodes. The second side camera of DROID and FMB is not in our stores, so a validation episode seen from there would not be found. No mix draws on the set yet. To use it, name its bucket in the mix (`eo_grounding=<share>` in `imagetext_loader.MIXES`) and lower the other shares by as much, or all are scaled down; over about 0.08, its records are seen more than 22 times in 24 million draws. On Modal: `stages/02-base-vla/modal/v2_eo_grounding.py`, `::count` for a trial that writes nothing to the volume, `::pack` for the set. Tests: `test_eo_grounding.py`.

**Repairs of single questions, `turn_fixes.py`.** Under `--recipe v2` the loader also repairs training questions as it reads them. The records on disk, the held-out records and v1's runs keep every question as it was. Counts on the real records, 26 December 2026, after the rules above:

| Rule | Questions | What is wrong | What the loader does |
|---|---|---|---|
| LIBERO boxes | 1,438 | a side more than 1.5 times the usual one for that object in that scene (`libero_boxes.csv`) | leaves them out |
| RefSpatial 2D, side | 4,625 | the text says left and the point is on the right, or the like | leaves them out |
| Bridge comparisons | 2,254 | one name holds the other ("the green cube" and "the cube") | leaves them out |
| RefSpatial 2D, prompts | 29,095 | two prompts run together in one question | keeps the second |
| RefSpatial simulated | 138,353 | asks for several points, the answer is one | asks for one point |
| Bridge object lists | 150,099 | "What objects are in the scene?", but the list is not complete | asks "Name some objects visible in the scene." |

For a laptop test, `p12_download.py --sample 300` fetches only the first 300 rows of each source (by streaming Parquet batches and by HTTP range requests into the Visual Genome zips), in the same layout as the full download, and `p12_bridge.py --partial` and `p12_check.py --partial` skip the count checks. `p12_verify.py --max-records 400 --partial` checks 400 random box questions on a laptop's CPU or GPU. `p12_bridge_big.py --partial` scales its targets down to the frames present, and `p12_verify.py --set big --max-episodes 150 --partial --workers 0 --simulate-track` checks the boxes of 150 episodes (on a Mac, reading workers hang, so use `--workers 0`).

**P13 for run v2, `reason_v2.py`.** π1-style reasoning labels (docs/reasoning.md, section 7) on the v2 robot sets, read straight from the packed store (`datasets/v2/<source>/`): the robot tag and the instructions from `meta/episodes.parquet`, the main camera's frames from `frames/shard-*.tar`, and the hints (the gripper as the frame shows it, from the command and the measured jaws; the part-way jaw note on DROID; the arm's motion over the next second in words) from the state and action columns. The chains are single episodes and hint-free (no detector points), with a plan of 1 step for a single-part task and 2 to 5 steps, ticked off in order, for a task with several parts. `label --ids a,b,c` labels only the named chains. It needs only numpy, pyarrow, Pillow and requests, so the v2 training environment runs it; keep it to two cores and low priority on a shared machine. Outputs go to `derived/reason-v2/<source>/`: `chains.parquet`, `keyframes.parquet`, `chains.json`, and per run `label-<run>/` with `attempts.jsonl`, `replies.jsonl`, `status.json`, `reasoning.parquet` and `quality.json`; `derived/reason-v2/status-<run>.json` sums every source of a run. `test_reason_v2.py` tests it on a made-up store.

```
PY=<python with numpy, pyarrow, Pillow, requests>
cd <data root>/derived/reason-v2          # the code in code/: reason_v2.py, reason_format.py, common.py
nice -n 19 taskset -c 10,11 $PY code/reason_v2.py chains --source droid          # 5,000 episodes
nice -n 19 taskset -c 10,11 $PY code/reason_v2.py chains --source fractal        # 4,000, round-robin over instructions
nohup nice -n 19 taskset -c 10,11 $PY code/reason_v2.py label --sources droid,fractal --run off --workers 48 \
    > label-off.log 2>&1 < /dev/null &
$PY code/reason_v2.py status --run off
$PY code/reason_v2.py build --sources droid,fractal --run off                    # reasoning.parquet, quality.json
$PY code/reason_v2.py sheet --sources droid,fractal --run off --chains 5 --out sheet-off
```

The last 2,915 chains come from five packed sets (source names as in `datasets/v2/`):
- **2,000 Franka chains, the long-horizon slice.**
  - `hydra`: all 570 Stanford Hydra episodes (41 to 125 s).
  - `fmb`: 1,000 FMB episodes. The pack keeps only the multi-stage ones, 4,563 of them, so the pick is round-robin over its 15 objects.
  - `molmoact_household` and `molmoact_tabletop`: 310 and 120 MolmoAct episodes, in proportion to the two sets.
- **915 SO-101 chains**: every packed ArmnetBench episode, all successful (its failures are packed apart as `armnetbench_fail`).

`reason_v2.SELECT` holds the selection. What differs from DROID and Fractal:
- **The gripper is scaled to 0 = closed, 1 = open** from each set's `meta/stats.json` (1st and 99th percentiles). Hydra keeps it in metres and ArmnetBench in degrees.
- **SO-101 counts as open from 0.15 of its range**, since it opens only as far as a task needs. Its hint is the command alone, and its motion is in joint words with a 4 degree threshold.
- **FMB's gripper state is a copy of the command**, so its hint never says closing or opening.
- **Chains of 40 or more keyframes get up to three repair turns.** A Hydra chain has about 76 keyframes.

```
for s in hydra fmb molmoact_household molmoact_tabletop armnetbench; do nice -n 19 taskset -c 10,11 $PY code/reason_v2.py chains --source $s; done
(ulimit -n 4096; nohup nice -n 19 taskset -c 10,11 $PY code/reason_v2.py label --sources hydra,fmb,molmoact_household,molmoact_tabletop,armnetbench \
    --run off --workers 40 > label-off-more.log 2>&1 < /dev/null &)
# when it ends, the same label command with --retry-failed gives failed chains a fresh set of tries
$PY code/reason_v2.py build --sources hydra,fmb,molmoact_household,molmoact_tabletop,armnetbench --run off
```

The run of 24 December labelled 2,900 of the 2,915 chains (559 Hydra, 1,000 FMB, 309 and 117 MolmoAct, 915 ArmnetBench) after two retry passes; the [pilot report](../../../docs/pilots/2026-12-23-reasoning-v2-pilot.md) has the numbers.

In training, Hydra, FMB and the two MolmoAct sets share 9.5% of the reasoning draws, about in proportion to their chain counts (`REASON_MIX` in `stages/06-v2-data/v2_frames.py`).

If a pack uses another folder name, add it to `reason_v2.SELECT` and to `REASON_MIX` and `REASON_ROBOT` in `stages/06-v2-data/v2_frames.py`, which reads `derived/reason-v2/<source>/label-off/reasoning.parquet` for training. `reason_more.py export` writes `mismatched.json` beside each cleaned table: the episodes whose video does not show their instruction (episode and instruction only). The cleaned table has no rows of them, and the loader needs the list to leave them out.

`modal run stages/00-set-the-table/data/reason_modal.py::sensors` counts the steps whose text the gripper's readings contradict (`reason_sensors.py`); with `--write` it also writes `dropped_steps.json` beside each label file. The v2 loader and `reason_more.py export` leave out the reasoning of those steps, and of the later ones whose memory still has the wrong sentence. A source that would lose more than 30% of its episodes whole gets `{"refused": ...}` there instead: the loader then uses none of its reasoning and the export stops, until someone has looked and run it with `--allow-many`. Run it again after new labels, and after a change of its rules: the loader and the export stop at a list by older ones, or one that no longer fits the labels. Then rebuild the mix cache.

## Choices that differ from docs/data.md

- **Frames are stored in tar files, not inside one Parquet file per episode.** The shared filesystem is slow with many small files. One tar per chunk (54 files of about 0.75 GB) plus one Parquet table per chunk holds the same data; the table stores each frame's byte offset in the tar, so reading a frame is one seek and one read.
- **JPEG with full colour resolution (4:4:4).** At quality 90 with Pillow's default half-resolution colour (4:2:0), about 20% of frames fell below the 38 dB PSNR bar in our test, because the video is already stored with half-resolution colour and subsampling it a second time adds error. At 4:4:4 every tested frame passed, for about 17% more disk. `common.JPEG_SUBSAMPLING` switches it back.
- **The tie-break window of the join is wider.** docs/data.md proposed ±300 around the local offset. On the 4% sample that missed the true candidate in 5 of the ties, because the two episode orders are shuffled locally by up to about 870 positions around the local median. The join tries ±750 first and ±1,500 only when that resolves nothing more; a tie is resolved only when exactly one free candidate lies inside the window.
- **Environment keys for `icra/` and `flap/` use the scene folder one level down.** In those sources the first folder is a collection name, not a scene. This gives 50 teleoperated environment keys instead of the 46 that docs/data.md counted. Scripted folders get the key `scripted/<folder>`, so each folder can be moved into a held-out scene in `env_map.csv`.
- **The episode table is written by P5, not P7,** because every one of its columns is known at P5, and P6, P7 and the loader all read it.

## What we measured on a laptop

We ran every step on a small subset: 96 episodes with videos, the 4% sample for the join, and the full label files.

| What | Result |
|---|---|
| AV1 decode with PyAV's own wheels (dav1d) | 0.32 ms per frame, about 11 ms per episode, one core |
| JPEG encode, quality 90 | 0.28 ms per frame, one core |
| JPEG size, quality 90, 4:4:4 | 21.1 KB per frame on 96 episodes, so about 41 GB for all frames (4:2:0: 18.5 KB, about 35 GB) |
| JPEG PSNR to the video frame, 4:4:4 | minimum 38.3 dB, mean 40.6 dB |
| Join on the 4% sample | 2,150 of 2,150 episodes that can be fingerprinted matched (2,130 unique, 20 by the window); 3 were too short |
| Episode-0 unit test | passes |
| Reading the ECoT file | about 8 GB of memory, 5 seconds |
| Loader, one process | about 650–800 samples per second |

P12, on 300 rows of each web source and the 96-episode Bridge subset:

| What | Result |
|---|---|
| Resize to 256 × 256 and JPEG encode, one core | 3.3–4.4 ms per image (Pillow decodes JPEGs at reduced scale first) |
| JPEG size at 256 × 256, quality 90, 4:4:4 | 27–28 KB for COCO and Localized Narratives photos, 26 KB Visual Genome, 16 KB SAT, 7.6 KB CLEVR |
| Records built | 300 per Cauldron source; SAT 56 records holding 241 of the 300 questions; Visual Genome 558 records from 300 images; Bridge 9,899 training and 473 held-out records. No failures |
| ECoT boxes inside the 256 × 256 frame | 96.95% (the rest overshoot the edge by a few pixels and are clipped) |
| Gripper pixel x against the robot's y position | r = −0.76; pixel y against z: r = −0.40 |
| Image-text loader, one process | about 2,000 records per second |
| OWLv2 second detector, laptop GPU, 32-bit, batch 8 | 2.0 frames per second (200 episodes, 400 box questions) |
| Box questions that pass the second detector (score ≥ 0.1, IoU ≥ 0.5) | 325 of 400 (81%); at score ≥ 0.05, 91%; at ≥ 0.2, 64%. The overlap cut matters little: 0.3 → 83%, 0.7 → 77% |
| OWLv2 input prepared on the GPU against the reference processor | mean pixel difference 0.0003; top scores within 0.005 |
| Large Bridge set, 420-episode test slice (381 `train`, 16 `val`) | 18,400 training records on 6,543 distinct frames (2.8 per frame) and 1,532 held-out ones, in 10 s with the ECoT file read |
| OWLv2 with all names of a frame in one pass, laptop GPU, 32-bit | 1.91 frames per second at 1.74 names per frame, the same speed as one name per frame |
| Large set, boxes that pass OWLv2 (150 episodes, 3,563 frame and name pairs) | 79.8%; records kept: box questions 78.5%, closer 66.7%, left or right 58.1% (both boxes must pass) |
| Track mode (3 frames per episode and object) against checking every frame | runs 42% of the frames; on the boxes it does not run, 95.7% of what it keeps every-frame checking also keeps, and it loses 15% of what every-frame checking keeps |

P12 group F, on `p12_robot_download.py --sample 500` (the full question files, the first 500 MB of each image archive and 8 of the 256 LIBERO files), 8 processes:

| What | Result |
|---|---|
| Records built | RoboPoint 2,571 records (3,107 questions) on 2,571 images; RefSpatial 12,640 records (63,197 questions) on 6,320 images; LIBERO 1,394 records (2,456 questions) on 620 frames from 122 episodes. Every answer on the grid |
| JPEG size at 256 × 256 | 23.0 KB RoboPoint, 21.8 KB RefSpatial, 14.5 KB LIBERO |
| Near-duplicates dropped | RoboPoint none, RefSpatial 399 of 6,719 images (6%), LIBERO 257 of 877 frames (29%) |
| Reading the question files | RoboPoint 25 s and about 4 GB of memory; RefSpatial 25 s and about 5 GB |
| Build time | about 66 s for everything, including both question files |
| Same scene and camera in RoboPoint | 14 of 15 such pairs in the object sample lie within 2 bits of each other, hence the cap of 4 per hash |

P8, on 26 episodes (1,014 frames) of chunk 0, laptop GPU:

| What | Result |
|---|---|
| Work per frame, encode (stock 3D code / as 2D convolutions) | 436 / 153 GFLOP |
| Encode speed, 32-bit, batch 8 (stock / as 2D) | 4.3 / 18.8 frames per second; largest difference 5 × 10⁻⁶ |
| Encode speed, 16-bit, as 2D | 15–22 frames per second |
| 16-bit against 32-bit | no infinite or missing value; decode PSNR 33.495 against 33.496 dB |
| Decode PSNR of 200 cached latents | mean 34.6 dB, minimum 28.1 dB (a dish rack full of cutlery) |
| Channel means and standard deviations after Wan's normalisation | means −0.56 … 0.54; standard deviations 0.29 … 0.51 |
| Loader with `latents=True`, one process | about 1,800 samples per second |

The decoded frames keep the gripper's fingers, the spoons in the dish rack, the carrot and the other vegetables, and every block; fine texture such as wood grain and small reflections comes back softer.

The loader speed with several worker processes is not meaningful on the laptop, where passing images between processes is slow; P9 measures it on the cluster.

## Disk

About 21 GB of downloads (11.7 GB of Bridge, 1.6 GB of labels, 8.6 GB of weights), plus about 43 GB for the frame store and its tables. The peak is about 64 GB; deleting the videos after P4 passes brings it to about 53 GB.

P12 adds about 64 GB of downloads (46 GB of The Cauldron, 2.6 GB of SAT, 15.4 GB of Visual Genome) and about 12 GB of built image tars (estimated from the sample sizes above). Once P12 check passes, `raw/image_text/` can be deleted, which brings P12 down to about 12 GB. Group F adds about 100.5 GB of downloads (76.5 GB RoboPoint, 6.2 GB RefSpatial, 17.7 GB LIBERO) and about 5.3 GB of built image tars; we suggest downloading it only after the R13–R17 downloads are gone, so the peak stays near the old one. The large Bridge grounding set adds under 0.5 GB: text only, its records point into the frame store.

P8 adds about 0.5 GB of VAE weights and about 10.4 GB of latents.
