# v2 robot data

Run v1 trains on BridgeData V2 alone. Run v2 trains on several robots. This folder downloads the extra robot data, packs it into frame stores like Bridge's, computes the normalisation statistics, and serves the samples in the format of [stages/02-base-vla/V2.md](../02-base-vla/V2.md), section 2. The choices behind it, with the measurements, are in [docs/pilots/2026-12-21-v2-data.md](../../docs/pilots/2026-12-21-v2-data.md).

| Source | Robot (tag) | Hub copy | Licence | Download | Packed |
|---|---|---|---|---|---|
| `bridge` | WidowX (`widowx`) | v1's store, unchanged | CC BY 4.0 | (v1) | (v1) |
| `fractal` | Google robot (`google_robot`) | `IPEC-COMMUNITY/fractal20220817_data_lerobot` | CC BY 4.0 | 21.9 GB | about 69 GB |
| `bc_z` | Google robot (`google_robot`) | `IPEC-COMMUNITY/bc_z_lerobot` | CC BY 4.0 | 15.4 GB | about 48 GB |
| `taco_play` | Franka (`franka`) | `IPEC-COMMUNITY/taco_play_lerobot` | CC BY 4.0 | 0.8 GB | about 1.5 GB |
| `droid` | Franka (`franka`) | `lerobot/droid_1.0.1`, one camera | CC BY 4.0 | 167.5 GB | about 145 GB |
| `so100_v1`, `_v2`, `_v3` | SO-100 / SO-101 (`so100`, `so101`) | `HuggingFaceVLA/community_dataset_v1`, `_v2`, `_v3`, the sets of `so100_manifest.csv` marked `keep` | apache-2.0 per set | 58.5, 60.6, 226.5 GB | about 11, 13, 35 GB |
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
| `droid_task_map.py` | DROID failures' instructions from DROID's raw metadata (`fetch` the 27 MB of failure metadata, then `build` a CSV of episode, task and kind); reads only each episode's own first row (below) |
| `droid_wrist.py` | on Modal CPUs: DROID's wrist camera (`wrist_left`) as a sidecar of the droid store (`wrist/shard-XXXX.tar` and `.parquet`, row for row), and `droid_fail` packed from the Hub with its sidecar (below) |
| `sample_fetch.py`, `bench_decode.py` | the small laptop sample and the decode benchmark |
| `load_options.py` | the loader's load-time fixes, each behind an `OPI_V2_*` variable and off by default (below) |
| `so100_calib.py` | per community set, whether shoulder_lift counts the other way (LeRobot's newer calibration): a verdict file for `OPI_V2_SO100_CALIB` |
| `filter_v2.py` | stage-1 filters: per-source keep and drop lists with reasons, and idle-end trims, for `OPI_V2_FILTER` and `OPI_V2_TRIM` |
| `frame_importance.py` | FrameSkip's per-frame scores (action change, visual-action coherence, progress, gripper) in one CPU pass, written to each store's `meta/frame_importance.parquet` for `train.py --frame-importance` (stage 2's V2.md, section 5d); `--estimate N` times the pass for N rows |
| `smoke_fixes.py` | a quick loader check on the packed stores with the options of the environment (no torch) |
| `test_v2_data.py`, `test_v2_fixes.py`, `check_contract.py` | the tests (the second: the load-time fixes, on synthetic stores), and the check against the model side's own code |

## On the box

```
tmux new -d -s v2data 'stages/06-v2-data/fetch_v2.sh --pack --delete-videos 2>&1 | tee -a ~/v2-fetch.log'
stages/06-v2-data/fetch_v2.sh --all --pack --delete-videos      # also so100_v3 (212 GB), last
```

The failure sources pack after their sibling: `fetch_v2.sh droid droid_fail` packs `droid_fail` from droid's videos before they are deleted (set `DROID_TASK_MAP=<csv>` from `droid_task_map.py build`; without it only the ~55 failures with an instruction pack), and `fetch_v2.sh soar_fail` downloads and compacts SOAR, then packs it. Run `stats_v2.py --source droid_fail` after `droid`'s statistics exist and `stats_v2.py --source soar_fail` after v1's Bridge statistics exist; the loader warns if a failure store holds its own.

`droid_fail` was not packed on the box before droid's raw videos went, so `droid_wrist.py` packs it on Modal straight from the Hub (pack_v2.py's own code: the external JPEGs come out byte for byte as on the box), with the task map rebuilt there; on 23 December that gave 3,186 failures (309,782 rows, 6.7 GB) and their wrist views (5.0 GB). Both DROID stores and both wrist sidecars are on the Hub (`<user>/open-pi-v2-droid`, `-droid-wrist`, `-droid-fail`, `-droid-fail-wrist`, as `hf_backup.py` names them). One trap in `lerobot/droid_1.0.1` at our revision: 70 of its 156 data files (chunk-000, file-086 to file-155) are not named by any episode's meta, and their rows reuse the episode numbers of other episodes, with other lengths, instructions and success flags (12,394 episodes have a stray copy with the other flag). pack_v2.py reads only the files the meta names, so the stores are right (checked on all 74,682 droid episodes); `droid_task_map.py` now also reads only each episode's own first row, at its meta's `dataset_from_index`.

A Taco Play store packed before 21 December carries the wrong state gripper and the loader refuses it: pack it again (`pack_v2.py --source taco_play`, then `stats_v2.py`). Statistics made before then also lack the still-gripper fix for the community sets: run `stats_v2.py` on them again. A community store packed before the camera check (also 21 December) holds the wrist view of some sets and sets now left out; the loader and `pack_v2.py` refuse it: delete it and pack again. After editing `so100_cameras.csv`, run `build_manifest.py --cameras`.

It needs `uv` (the box setup installs it) and reads the HF token from `$HF_TOKEN` or `~/.config/open-pi/hf_token`. It keeps 400 GB free by default (`--reserve-gb`) and packs with 3 processes (`--workers`), leaving the rest of the CPUs to v1.

The store lands in `$OPI_DATA/datasets/v2/<source>/`:

```
meta/info.json  meta/episodes.parquet  meta/stats.json  meta/plan.json
data/shard-XXXX.parquet     one row per grid frame: episode, row, frame, state[7], action[7], jpeg_offset, jpeg_size, pixel_std
frames/shard-XXXX.tar       JPEG bytes
reports/shard-XXXX.json
```

## Training with it

```
OPI_DATA=... PYTHONPATH=stages/06-v2-data uv run stages/02-base-vla/fast_refit.py --chunks v2_frames:chunks   # once, with the run's OPI_V2_* options set
PYTHONPATH=stages/06-v2-data uv run stages/02-base-vla/train.py --stage 2b --recipe v2 ... --v2-data v2_frames:source --fast-dir <refit folder>
PYTHONPATH=stages/06-v2-data uv run stages/02-base-vla/train.py ... --v2-data v2_frames:source_finish --fast-dir <refit folder>     # about 80% Bridge
```

`OPI_V2_MIX="bridge=0.4,droid=0.2,..."` overrides the mix and `OPI_V2_SOURCES=bridge,droid` limits the sources. With the failure stores present, `source` and `source_finish` add them at 6% each (2% each when finishing); `OPI_V2_FAILURES=off` leaves them out. `OPI_V2_LABELS=off|drop|strict` sets which community episodes are left out for their instruction (default `drop`; the rules are in `sources.label_problem`). Without a refit tokenizer, only Bridge samples carry FAST codes (v1's tokenizer); once `fast_refit.py` has run, pass its folder with `--fast-dir` and every robot it knows gets codes. train.py stops at start if a behaviour-cloning source would get none, or if the refit's `tokenizers.json` says `all_pass: false`; it logs every source's coverage either way.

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
OPI_V2_SAMPLE=<folder> uv run stages/06-v2-data/bench_decode.py
OPI_V2_STORE=<packed store> uv run stages/06-v2-data/check_contract.py       # model code from branch v2 (OPI_V2_REF); needs torch and the cached tokenizer
```
