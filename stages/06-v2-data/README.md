# v2 robot data

Run v1 trains on BridgeData V2 alone. Run v2 trains on several robots. This folder downloads the extra robot data, packs it into frame stores like Bridge's, computes the normalisation statistics, and serves the samples in the format of [stages/02-base-vla/V2.md](../02-base-vla/V2.md), section 2. The choices behind it, with the measurements, are in [docs/pilots/2026-12-21-v2-data.md](../../docs/pilots/2026-12-21-v2-data.md).

| Source | Robot (tag) | Hub copy | Licence | Download | Packed |
|---|---|---|---|---|---|
| `bridge` | WidowX (`widowx`) | v1's store, unchanged | CC BY 4.0 | (v1) | (v1) |
| `bridge_ivy` | WidowX (`widowx`) | v1's store: teleoperated train episodes without an instruction, with one written by Ivy (GPT 6.1 Sol) | CC BY 4.0; the text is output of an OpenAI model | (v1) | 2.9 GB |
| `fractal` | Google robot (`google_robot`) | `IPEC-COMMUNITY/fractal20220817_data_lerobot` | CC BY 4.0 | 21.9 GB | about 69 GB |
| `bc_z` | Google robot (`google_robot`) | `IPEC-COMMUNITY/bc_z_lerobot` | CC BY 4.0 | 15.4 GB | about 48 GB |
| `taco_play` | Franka (`franka`) | `IPEC-COMMUNITY/taco_play_lerobot` | CC BY 4.0 | 0.8 GB | about 1.5 GB |
| `droid` | Franka (`franka`) | `lerobot/droid_1.0.1`, one camera | CC BY 4.0 | 167.5 GB | about 145 GB |
| `so100_v1`, `_v2`, `_v3` | SO-100 / SO-101 (`so100`, `so101`) | `HuggingFaceVLA/community_dataset_v1`, `_v2`, `_v3`, the sets of `so100_manifest.csv` marked `keep` | apache-2.0 per set | 58.5, 60.6, 226.5 GB | about 11, 13, 35 GB |
| `yam_abc` | two YAM arms (`yam`) | `lerobot/abc_130k_v3_train`, top camera, about 55 h of the episodes with subtask labels | Apache-2.0 | 212 GB and the wrist videos (on Modal) | 15.9 GB, wrist @WA |
| `yam_molmoact` | two YAM arms (`yam`) | `allenai/MolmoAct2-BimanualYAM-Dataset`, top camera, about 52 h, evenly spaced | Apache-2.0 | about 90 GB and the wrist videos (on Modal) | 22.8 GB, wrist @WM |
| `fineart` | two ALOHA arms (`aloha`) | `lerobot/FineART`, camera from above, at most 4 h of each task | CC BY 4.0 | @FD (on Modal) | @FG GB, wrist @FW GB |
| `agibot` | two AgiBot G1 arms (`agibot`) | `OpenWAM/AgiBotWorld-Beta`, head camera, about 350 h over 192 tasks | CC BY-NC-SA 4.0: non-commercial, private, never redistributed | @AD (on Modal) | @AG GB, wrist @AW GB |
| `droid_fail` | Franka (`franka`), value only | `lerobot/droid_1.0.1`, the failed episodes | CC BY 4.0 | (droid's videos) | about 6 GB with free-text tasks, about 35 GB if all are labelled [est] |
| `soar_fail` | WidowX (`widowx`), value only | SOAR's RLDS failure split from the RAIL server (not on the Hub) | not stated; attribute, never redistribute | 99.0 GB (about 54 GB on disk after compaction) | about 43 GB [est] |

The two failure sources (stage 5, [docs/pilots/2026-12-21-real-failures.md](../../docs/pilots/2026-12-21-real-failures.md)) feed the value expert and low-quality policy steps only: they are never positive demonstrations, never shape the FAST tokenizer, and borrow their statistics (`droid_fail` from `droid`, `soar_fail` from v1's Bridge) so V cannot tell a failure by its scaling. DROID's failures carry almost no instruction, so `droid_task_map.py` recovers the task the operator typed from DROID's raw metadata; only free text becomes an instruction. SOAR has no stated data licence: we record its attribution (`sources.SOAR_ATTRIBUTION`) and never redistribute it (`redistribute=False`; the HF backup skips it).

## Files

| File | What it does |
|---|---|
| `sources.py` | the sources: Hub repository and pinned revision, camera, rate, model step, chunk horizon, embodiment ids and tags |
| `so100_manifest.csv` | every set in the three community aggregations, its robot, rate, size, main camera and its original repository's licence, and whether we keep it (`build_manifest.py` writes it) |
| `so100_cameras.csv` | per kept community set, what the camera named `image` shows (scene, wrist or blank) and the camera we use instead; checked by eye, read by `build_manifest.py` |
| `fetch_v2.sh` | the box download, at the lowest CPU and disk priority, resumable, with disk-space checks; `--pack` packs each source when it is complete, `--delete-videos` then removes its raw videos |
| `fetch_helper.py` | the include patterns, sizes and the check of a finished download against the Hub listing |
| `lerobot_io.py` | reads LeRobot v2.0, v2.1 and v3.0 tables and videos without the lerobot package |
| `convert.py` | each robot's state and action into the shared 7 slots on the 5 Hz grid |
| `pack_v2.py` | decodes each source once into JPEG shards (256 × 256, quality 90) and Parquet tables |
| `stats_v2.py` | per-source statistics (per set for the community data) |
| `v2_frames.py` | `V2Frames` (like v1's `BridgeFrames`), `V2Source` (V2.md's `get` and `partner`), `V2Mix` (the weighted robot mix), `source` and `source_finish` for `train.py --v2-data`, and `chunks` for `fast_refit.py` |
| `soar.py` | SOAR's failure split: resumable fetch, compaction (goal images dropped, about half the bytes), the per-episode index, and the packing worker; actions relabelled as Bridge's (`convert.bridge_relabel`) |
| `tfrecord_io.py` | reads (and, for tests, writes) TFRecord files of `tf.train.Example` without TensorFlow |
| `droid_task_map.py` | DROID failures' instructions from DROID's raw metadata (`fetch` the 27 MB of failure metadata, then `build` a CSV of episode, task and kind) |
| `sample_fetch.py`, `bench_decode.py` | the small laptop sample and the decode benchmark |
| `load_options.py` | the loader's load-time fixes, each behind an `OPI_V2_*` variable and off by default (below) |
| `so100_calib.py` | per community set, whether shoulder_lift counts the other way (LeRobot's newer calibration): a verdict file for `OPI_V2_SO100_CALIB` |
| `filter_v2.py` | stage-1 filters: per-source keep and drop lists with reasons, and idle-end trims, for `OPI_V2_FILTER` and `OPI_V2_TRIM` |
| `frame_importance.py` | FrameSkip's per-frame scores (action change, visual-action coherence, progress, gripper) in one CPU pass, written to each store's `meta/frame_importance.parquet` for `train.py --frame-importance` (stage 2's V2.md, section 5d); `--estimate N` times the pass for N rows |
| `so100_sets.py`, `so100_ivy_sets.csv` | per community set, whether its text fits its video (Ivy's check, [the note](../../docs/pilots/2026-12-24-ivy-labels.md)) and what the loader does about it, for `OPI_V2_SO100_SETS` |
| `bridge_ivy.py` | packs `bridge_ivy` out of v1's Bridge frame store and Ivy's instructions, checks it row by row against `BridgeFrames`, and swaps it in; run it again when there are more labels |
| `yam.py`, `yam_modal.py` | the two-arm YAM sources: which episodes, the merged tasks, the mistake segments, the letterbox crop; and the Modal CPU jobs that pack and upload them |
| `bimanual.py`, `bimanual_modal.py` | the FineART and AgiBot sources: which episodes, what is left out and why, the check of pictures against joints; and the Modal CPU jobs that measure, pack and (FineART only) upload them |
| `smoke_fixes.py` | a quick loader check on the packed stores with the options of the environment (no torch) |
| `test_v2_data.py`, `test_v2_fixes.py`, `test_yam.py`, `test_bimanual.py`, `check_contract.py` | the tests (the second: the load-time fixes, on synthetic stores; the third: two arms, and one-arm robots unchanged; the fourth: FineART and AgiBot), and the check against the model side's own code |

## On the box

```
tmux new -d -s v2data 'stages/06-v2-data/fetch_v2.sh --pack --delete-videos 2>&1 | tee -a ~/v2-fetch.log'
stages/06-v2-data/fetch_v2.sh --all --pack --delete-videos      # also so100_v3 (212 GB), last
```

The failure sources pack after their sibling: `fetch_v2.sh droid droid_fail` packs `droid_fail` from droid's videos before they are deleted (set `DROID_TASK_MAP=<csv>` from `droid_task_map.py build`; without it only the ~55 failures with an instruction pack), and `fetch_v2.sh soar_fail` downloads and compacts SOAR, then packs it. Run `stats_v2.py --source droid_fail` after `droid`'s statistics exist and `stats_v2.py --source soar_fail` after v1's Bridge statistics exist; the loader warns if a failure store holds its own.

A Taco Play store packed before 21 December carries the wrong state gripper and the loader refuses it: pack it again (`pack_v2.py --source taco_play`, then `stats_v2.py`). Statistics made before then also lack the still-gripper fix for the community sets: run `stats_v2.py` on them again. A community store packed before the camera check (also 21 December) holds the wrist view of some sets and sets now left out; the loader and `pack_v2.py` refuse it: delete it and pack again. After editing `so100_cameras.csv`, run `build_manifest.py --cameras`.

It needs `uv` (the box setup installs it) and reads the HF token from `$HF_TOKEN` or `~/.config/open-pi/hf_token`. It keeps 400 GB free by default (`--reserve-gb`) and packs with 3 processes (`--workers`), leaving the rest of the CPUs to v1.

The store lands in `$OPI_DATA/datasets/v2/<source>/`:

```
meta/info.json  meta/episodes.parquet  meta/stats.json  meta/plan.json
data/shard-XXXX.parquet     one row per grid frame: episode, row, frame, state[7], action[7], jpeg_offset, jpeg_size, pixel_std
frames/shard-XXXX.tar       JPEG bytes
reports/shard-XXXX.json
```

A source with a wrist camera can add a sidecar next to `data/` and `frames/`, one pair per data shard, without repacking anything (the packing jobs write it; the format is theirs):

```
wrist/shard-XXXX.parquet    episode, row, wrist_offset, wrist_size, wrist_std (offset -1, size 0: no wrist view on that row)
wrist/shard-XXXX.tar        the wrist camera's JPEG bytes, the same size as the main frames
```

`V2Frames` joins it on (episode, row) right after reading each data shard, before the episode filters, the sort and `OPI_V2_TRIM`. A row the sidecar does not list (with a warning), or with `wrist_std` under 5, has no wrist view; a source without `wrist/` has none. `train.py --wrist 1` reads it (stages/02-base-vla/V2.md, section 5e).

## Two arms (YAM)

`yam_abc` and `yam_molmoact` have 14 numbers of state and action: the left arm in slots 0-6, the right in 7-13, each six joints and its gripper (slots 6 and 13). Joints are stored in degrees and grippers in 0 ... 100, so the joint thresholds of the filters and of `OPI_V2_IDLE` fit them as they fit SO-100. The loader always serves the arm targets relative to the state of the chunk's first row (`convert.RELATIVE`, with the `relative` part of `stats.json`) and the grippers absolute; every rule that looks at motion or at the gripper looks at both arms. In `yam_abc`, `skip_rows` of `episodes.parquet` marks the annotators' "mistake" segments: no drawn chunk touches one, but the rows stay as past frames and in the episode's length. The main frames are the top camera.

The wrist sidecar (`wrist/`, the format above) puts both wrist cameras in one 256 × 256 image: the left arm's view in the left half, the right arm's in the right half. **Each half is squeezed to 128 wide**, so objects look narrower than on one-arm robots.

ABC's videos hold a 4:3 or a 16:9 picture between black bars (28 or 49 of 224 rows); the bars are measured per episode and cut on every camera, then the picture is resized.

Share of train rows left out as near-still by `OPI_V2_IDLE=1`, before the change (radians, left arm only), with degrees alone, and now (degrees, both arms and both grippers):

| Source | Before | Degrees, left arm | Now |
|---|---|---|---|
| `yam_abc` | 49.8% | 9.6% | 0.3% (and 8.6% for touching a mistake) |
| `yam_molmoact` | 68.3% | 38.9% | 5.3% |

A FAST tokenizer fitted on these two alone gives 25.6 (`yam_abc`) and 21.9 (`yam_molmoact`) codes a chunk on average; 23% and 10% of chunks have more than 32 codes, 0.55% and 0.18% more than 48.

`yam_modal.py` packs them on Modal CPU containers (its header has the commands). The FAST tokenizer must be refitted with them in the mix.

## Two arms (FineART and AgiBot)

Both stores have the layout of the YAM ones: 14 numbers, the left arm first, grippers in slots 6 and 13 (0 ... 100, 100 = open), arm targets served relative to the chunk's first state, and both wrist cameras in one picture. In both sources the recorded action at a frame is the measured state of the next frame (checked on every row), so nothing is shifted again: the target of a 5 Hz row is the state at the next one.

`fineart`: six joints and a gripper per arm, in degrees.

- The slot the source names `gripper` is the sixth joint, the wrist's roll (-180 to 180 degrees). The gripper is `gripper_finger` (0 to 0.04 m).
- 597 of the 40,543 episodes run at 90 Hz, rows and video, although the dataset's info says 30 for all. `fps` and `step` in `episodes.parquet` are the episode's own.
- 496 episodes pair a whole 30 fps video with only the first third of its 90 Hz rows, so pictures and joints drift apart. They are left out. While packing, every episode's picture motion is compared with its joint motion, and one that fits a 90 Hz reading much better is refused (@FR).
- The first picture of nearly every video is black (up to three at 90 fps); the next one stands for it.
- The annotators' subtasks are kept as `subtask_rows` and `subtasks`, as in `yam_abc`. Misspelt and doubled task names are repaired (`FINEART_TASKS`).
- The source's card mentions success and quality notes, but its files hold none, so every episode counts as a demonstration.

`agibot`: this robot has seven joints per arm, which do not fit 14 numbers, so the store holds each hand's pose in the robot's base frame: x, y, z in centimetres, roll, pitch, yaw in degrees, then the gripper.

- Relative rotations are computed as rotations, never as differences of angles (`convert.ROTATIONS`): the loader serves the transpose of the state's rotation times the target's, as roll, pitch, yaw. Code that turns predictions back into poses must use `convert.absolute_target`.
- The raw gripper value grows as the jaws close; the store turns it over. The gripper target is the measured state, as for the arms.
- An episode is one annotated step of a demonstration with its own instruction (median 7.4 s).
- Left out: 19 tasks with dexterous hands, which have no gripper (67 h: 475, 536, 549, 554, 577, 578, 595, 608, 620, 622, 660, 679, 705, 710, 727, 730, 731, 749, 753); clips in which the base drives (110 h); clips with a jump of the pose (20 h); clips under two seconds (6 h).

Share of train rows that `OPI_V2_IDLE=1` leaves out as near-still: `fineart` @FI, `agibot` @AI. The FAST tokenizer must be refitted with both in the mix. `agibot` stays on the Modal volume (`open-pi-data/derived/bimanual/agibot/stage`): it is larger than the private quota on the Hub.

## Training with it

```
OPI_DATA=... PYTHONPATH=stages/06-v2-data uv run stages/02-base-vla/fast_refit.py --chunks v2_frames:chunks   # once, with the run's OPI_V2_* options set
PYTHONPATH=stages/06-v2-data uv run stages/02-base-vla/train.py --stage 2b --recipe v2 ... --v2-data v2_frames:source --fast-dir <refit folder>
PYTHONPATH=stages/06-v2-data uv run stages/02-base-vla/train.py ... --v2-data v2_frames:source_finish --fast-dir <refit folder>     # about 80% Bridge
```

`OPI_V2_MIX="bridge=0.4,droid=0.2,..."` overrides the mix and `OPI_V2_SOURCES=bridge,droid` limits the sources. With the failure stores present, `source` and `source_finish` add them at 6% each (2% each when finishing); `OPI_V2_FAILURES=off` leaves them out. `bridge_ivy` takes 2 points of Bridge's 30% (5.3 of 80% when finishing), about two thirds of Bridge's own draws per row; to switch it off, give its share back to `bridge` in `v2_frames.DEFAULT_MIX` and `FINISH_MIX`, or name a mix without it in `OPI_V2_MIX`. `OPI_V2_LABELS=off|drop|strict` sets which community episodes are left out for their instruction (default `drop`; the rules are in `sources.label_problem`). Without a refit tokenizer, only Bridge samples carry FAST codes (v1's tokenizer); once `fast_refit.py` has run, pass its folder with `--fast-dir` and every robot it knows gets codes. train.py stops at start if a behaviour-cloning source would get none, or if the refit's `tokenizers.json` says `all_pass: false`; it logs every source's coverage either way.

## Load-time fixes

Fixes that change what the stores serve without packing them again (`load_options.py`). Every one is off unless its variable is set, so a run without them reads the stores as before.

| Variable | What it does |
|---|---|
| `OPI_V2_SO100_CALIB=<json>` | turns shoulder_lift (slot 1) over, after scaling, on the community sets `so100_calib.py` marks `flip`; the 90 degree offset of the newer calibration needs nothing, since each set is scaled with its own statistics |
| `OPI_V2_FILTER=<folder>`, `OPI_V2_FILTER_IGNORE=a,b`, `OPI_V2_TRIM=1` | `filter_v2.py`'s lists: dropped episodes leave (except for the reasons ignored; `label_*` ignores every label rule); with `OPI_V2_TRIM` the idle ends are cut and the episode renumbered from 0 |
| `OPI_V2_TAGS=split` | one robot tag per source and rate (`sources.SPLIT_TAGS`: `google_robot_fractal`, `google_robot_bcz`, `franka_taco`, `franka_droid`) |
| `OPI_V2_FAST_STEPS=valid` | FAST codes cover only the source's horizon (Fractal's 5 steps); needs `OPI_V2_TAGS=split`. The flow and ViT losses already skip the padded steps (`action_mask`) |
| `OPI_V2_SO100_RELATIVE=1` | SO-100 arm targets as target minus the chunk's first state (gripper absolute), scaled with statistics computed at load time |
| `OPI_V2_STATE_DROPOUT=p` | in training draws the state is zeroed and its mask cleared with probability p (or `so100_v1=0.2,...` per source) |
| `OPI_V2_IDLE=1` | behaviour-cloning sources: samples whose chunk is near still and whose gripper does not change are not drawn |
| `OPI_V2_SO100_SETS=ivy` | the per-set text check of `so100_v1` and `so100_v2`: 26 sets with a wrong text and 10 unclear ones leave, 48 with a loose text get half the draws per row, and the sets whose default text ("grasp a lego block and put it in the bin") fits the video are no longer dropped for it (`label_template`). Without it the loader prints a warning |
| `OPI_V2_VIDEO_SECONDS=0.8,1.6`, `OPI_V2_VIDEO_PAST_END=drop`, `OPI_V2_FUTURE_IMAGES=1` | video targets in seconds (default 1, 2), no video on a sample whose target falls past the episode's end (Bridge and, with `--video-all 1`, every source), and the target frames themselves |

In a run with video, train.py's `--video-all 1` (on under `--recipe v2`) makes every source here carry its video targets as frames (`video_frames`: the current frame and the targets, not augmented), which the model side encodes with the frozen Wan VAE on each GPU in the step (stages/02-base-vla/V2.md, section 5c); Bridge keeps its latent cache. `--video-all 0` gives the earlier zeros with `has_video` False.

The order on the box: `so100_calib.py` and `filter_v2.py` (both read the stores only), then set the variables, `smoke_fixes.py`, `fast_refit.py --chunks v2_frames:chunks` once with the same variables, and train with `--fast-dir`:

```
uv run stages/06-v2-data/so100_calib.py --data $OPI_DATA/datasets/v2 --out <folder>/so100_calib.json
uv run stages/06-v2-data/filter_v2.py --data $OPI_DATA/datasets/v2 --out <folder>/filter --workers 2
uv run stages/06-v2-data/smoke_fixes.py --data $OPI_DATA/datasets/v2 [--fast-dir <refit folder>]
```

## Tests

```
uv run stages/06-v2-data/sample_fetch.py --out <folder>                       # about 0.8 GB
OPI_V2_SAMPLE=<folder> uv run stages/06-v2-data/test_v2_data.py
uv run stages/06-v2-data/test_v2_fixes.py                                     # synthetic stores only
uv run stages/06-v2-data/test_bimanual.py                                     # FineART and AgiBot, made-up data
OPI_V2_SAMPLE=<folder> uv run stages/06-v2-data/bench_decode.py
OPI_V2_STORE=<packed store> uv run stages/06-v2-data/check_contract.py       # model code from branch v2 (OPI_V2_REF); needs torch and the cached tokenizer
```
