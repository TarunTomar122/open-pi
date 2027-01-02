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
| `yam_abc` | two YAM arms (`yam`) | `lerobot/abc_130k_v3_train`, top camera, up to 5 h of each task: 899 h, 530 h of them with subtask labels | Apache-2.0 | about 1,470 GB and the wrist videos (on Modal) | 269 GB, wrist 320 GB |
| `yam_abc_mistake` | two YAM arms (`yam`) | the "mistake" segments of `yam_abc` beside as many clean rows of the same task; no store of its own, value only, in no mix yet | as `yam_abc` | nothing | nothing |
| `yam_molmoact` | two YAM arms (`yam`) | `allenai/MolmoAct2-BimanualYAM-Dataset`, top camera, about 52 h, evenly spaced | Apache-2.0 | about 90 GB and the wrist videos (on Modal) | 22.8 GB, wrist 20.3 GB |
| `fineart` | two ALOHA arms (`aloha`) | `lerobot/FineART`, camera from above, at most 4 h of each task | CC BY 4.0 | about 470 GB (on Modal) | 180.0 GB, wrist 189.6 GB |
| `agibot` | two AgiBot G1 arms (`agibot`) | `OpenWAM/AgiBotWorld-Beta`, head camera, about 350 h over 192 tasks | CC BY-NC-SA 4.0: non-commercial, private, never redistributed | about 3.9 TB, read as a stream (on Modal) | 127.9 GB, wrist 147.2 GB |
| `galaxea` | two Galaxea R1 Lite arms (`r1lite`) | `griffinlabs/Galaxea-Open-World-Dataset-LeRobot-v3.0`, the 76 arms-only sets, head camera, 129 h | CC BY-NC-SA 4.0: non-commercial, private, never redistributed; faces are in view | 535 GB (on Modal) | about 135 GB with the wrists [est] |
| `habit` | two Franka FR3 arms and a person (`fr3_two_arms`) | `configinc/HABIT`, 49 of 66 scenarios, front camera, 124 h | CC BY 4.0, but private and never uploaded: some faces in the wrist views are not blurred | 119 GB in about 33,000 files (on Modal) | about 145 GB with the wrists [est] |
| `raiden_teleop` | two YAM arms (`yam`; split `yam_raiden`) | `TRI-ML/raiden-multitask-teleop`, top camera, 1,800 demonstrations of 9 tasks, 22 h, for the policy only | CC BY-NC 4.0: non-commercial, private, never redistributed | on Modal | not measured |
| `raiden_paired` | as `raiden_teleop`, value only, wins and failures in pairs | `TRI-ML/raiden-multitask-eval-rollouts`, 135 pairs of its 2,327 rollouts, 4.7 h | as `raiden_teleop` | on Modal | not measured |
| `droid_fail` (at 0 in the mix, D2) | Franka (`franka`), value only | `lerobot/droid_1.0.1`, the failed episodes | CC BY 4.0 | (droid's videos) | about 6 GB with free-text tasks, about 35 GB if all are labelled [est] |
| `soar_fail` | WidowX (`widowx`), value only | SOAR's RLDS failure split from the RAIL server (not on the Hub) | not stated; attribute, never redistribute | 99.0 GB (about 54 GB on disk after compaction) | about 43 GB [est] |
| `molmoact_household`, `_tabletop` | Franka (`franka`; split `franka_molmoact`) | `allenai/MolmoAct2-MolmoAct-Dataset-Household`, `-Tabletop`, camera `primary` | Apache-2.0 copy of CC BY 4.0 data (Ai2) | 17.5, 3.6 GB | see "Tier-1 sets" |
| `fmb` | Franka (`franka`; split `franka_fmb`) | `IPEC-COMMUNITY/fmb_dataset_lerobot`, camera `image_side_1`, multi-stage clips only | CC BY 4.0 (FMB) | about 4 GB | see "Tier-1 sets" |
| `hydra` | Franka (`franka`; split `franka_hydra`) | `IPEC-COMMUNITY/stanford_hydra_dataset_lerobot`, camera `image` | MIT | 1.9 GB | see "Tier-1 sets" |
| `armnetbench`, `armnetbench_fail` | SO-101 (`so101`) | `armnet/armnetbench_v01_lerobot_so101`, camera `front`: wins, and failures (value only) | Apache-2.0 | 17.4 GB | see "Tier-1 sets" |
| `roboarena_fail` | Franka on DROID's platform (`franka`; split `franka_droid`), value only | `RoboArena/DataDump_07-17-2026`, binary_success 0, left exterior camera (else right) | MIT | about 6 GB | see "Tier-1 sets" |
| `human1m_real`, `human1m_studio` | tracked human hands (`human_hands`) | `nvidia/PhysicalAI-Human-1M-100K` (files in the bucket `nvidia/human-1m-100k-oss`), slices of 350 h and 200 h | CC BY 4.0 (NVIDIA) | windows cut out of the files (on Modal) | 130 GB; 66 GB, wrist 63 GB |
| `egodex` | tracked human hands (`human_hands`) | Apple's archives (`apple/ml-egodex`), a slice of about 150 h over all 118 task folders | CC BY-NC-ND 4.0: private use only, never uploaded | read in place, 335 GB | 34 GB |
| `epic_kitchens` | human hands, video only (`human_hand`) | EPIC-KITCHENS-100 from the University of Bristol's server, the labelled actions of the train and validation splits | CC BY-NC 4.0: private, on the packing volume only | read in place, 1,115 GB | 25 GB |
| `holoassist` | human hands, video only (`human_hand`) | HoloAssist from the project's server, a slice of its fine-grained actions | CDLA-Permissive-2.0: public, `tarat122/open-pi-v2-holoassist` | read in place, 153 GB | 24 GB |
| `ssv2` | human hands, video only (`human_hand`) | Something-Something v2, from Qualcomm's site after a login and a signed licence | Qualcomm research licence: internal non-profit research, never redistributed | 19.4 GB | **not used**: the licence forbids public weights (see "Human video") |
| `robocolosseum_franka` | Franka on DROID's platform (`franka`; split `franka_droid`), value only, wins and failures in pairs | `RoboColosseum/RoboColosseum-25K`, open track, left exterior camera | Apache-2.0 | about 73 GB of its files | 15.5 GB with the wrist views |
| `robocolosseum_yam` | two YAM arms (`yam`; split `yam_molmoact`), value only, wins and failures in pairs | the same, top camera | Apache-2.0 | about 112 GB of its files | 5.9 GB with the wrist views |
| `roboarena_paired` | Franka on DROID's platform (`franka`; split `franka_droid`), value only, wins and failures in pairs; replaces `roboarena_fail` | `RoboArena/DataDump_07-17-2026`, left exterior camera (else right) | MIT | about 4 GB | 10.4 GB with the wrist views |

The two failure sources (stage 5, [docs/pilots/2026-12-21-real-failures.md](../../docs/pilots/2026-12-21-real-failures.md)) feed the value expert only (`--fail-policy none`, run v2's default since 25 December): they are never positive demonstrations, never shape the FAST tokenizer, and borrow their statistics (`droid_fail` from `droid`, `soar_fail` from v1's Bridge) so V cannot tell a failure by its scaling. DROID's failures carry almost no instruction, so `droid_task_map.py` recovers the task the operator typed from DROID's raw metadata; only free text becomes an instruction. SOAR has no stated data licence: we record its attribution (`sources.SOAR_ATTRIBUTION`) and never redistribute it (`redistribute=False`; the HF backup skips it).

## Files

| File | What it does |
|---|---|
| `sources.py` | the sources: Hub repository and pinned revision, camera, rate, model step, chunk horizon, embodiment ids and tags |
| `so100_manifest.csv` | every set in the three community aggregations, its robot, rate, size, main camera and its original repository's licence, and whether we keep it (`build_manifest.py` writes it) |
| `so100_cameras.csv` | per kept community set, what the camera named `image` shows (scene, wrist or blank) and the camera we use instead; checked by eye, read by `build_manifest.py`; `fault` says what is wrong with the packed pictures of 10 sets, which the loader always leaves out (`sources.camera_faults`), as it does the 63 episodes of two Chojins sets recorded after their cameras were swapped (`sources.SWAPPED_EPISODES`) |
| `junk_text.py`, `junk_text.csv` | the instructions of Bridge and DROID that are not a task (no pictures loaded, "no action", a keyboard mash, a link); the loader takes them off, and leaves the episode out when it has no other one |
| `episode_fixes.py`, `episode_fixes.csv` | faults of single episodes in the two-arm sets, the YAM value pairs and Human-1M: which episodes leave, get their text put right or have rows skipped, and FineART's swapped wrist cameras ("Faults of single episodes") |
| `fetch_v2.sh` | the box download, at the lowest CPU and disk priority, resumable, with disk-space checks; `--pack` packs each source when it is complete, `--delete-videos` then removes its raw videos |
| `fetch_helper.py` | the include patterns, sizes and the check of a finished download against the Hub listing |
| `lerobot_io.py` | reads LeRobot v2.0, v2.1 and v3.0 tables and videos without the lerobot package |
| `convert.py` | each robot's state and action into the shared 7 slots on the 5 Hz grid |
| `pack_v2.py` | decodes each source once into JPEG shards (256 × 256, quality 90) and Parquet tables |
| `fix_bcz.py` | brings a `bc_z` store packed before 25 December to the present converter, without its pictures ("Rules for the sets above", at the end) |
| `stats_v2.py` | per-source statistics (per set for the community data) |
| `v2_frames.py` | `V2Frames` (like v1's `BridgeFrames`), `V2Source` (V2.md's `get` and `partner`), `V2Mix` (the weighted robot mix), `source` for `train.py --v2-data` (`source_cooldown` is the cool-down's mix from the first step, for tests), and `chunks` for `fast_refit.py` |
| `soar.py` | SOAR's failure split: resumable fetch, compaction (goal images dropped, about half the bytes), the per-episode index, and the packing worker; actions relabelled as Bridge's (`convert.bridge_relabel`) |
| `tfrecord_io.py` | reads (and, for tests, writes) TFRecord files of `tf.train.Example` without TensorFlow |
| `droid_text_check.py` | Whether the instruction alone tells DROID's failures from its wins (D2 below); exits with 1 above an AUROC of 0.6 |
| `shortcut_probe.py` | Whether the value prefix without its pictures (text, length, past frames, wrist view, real steps) tells a failure from a win or a wrong-instruction negative from a true draw, on training's own draws; and whether the place in the episode or the episode's length, alone or beside the task, tells a failure from a win; exits with 1 above an AUROC of 0.6 (0.55 for the place and the length alone, 0.05 for what they add to the task; the length is judged only where outcomes are matched by it, and told elsewhere) (V2.md, section 5b) |
| `droid_task_map.py` | DROID failures' instructions from DROID's raw metadata (`fetch` the 27 MB of failure metadata, then `build` a CSV of episode, task and kind) |
| `sample_fetch.py`, `bench_decode.py` | the small laptop sample and the decode benchmark |
| `load_options.py` | the loader's load-time fixes, each behind an `OPI_V2_*` variable; the quality filters, the symmetric action scale and the relative SO-100 targets are on by default, the rest off (below) |
| `so100_calib.py` | per community set, which joints count the other way (LeRobot's newer calibration) and whether the numbers can be used at all: a verdict file for `OPI_V2_SO100_CALIB` |
| `so100_scale.py` | measures the five degrees that scale the relative SO-100 targets on the packed stores, with the run's filters, and prints how much each store, set and joint goes past them (it reads no pictures) |
| `so100_v4_pack.py` | downloads, checks and packs `so100_v4`, the SO-100/101 sets of owners that no other store has, as one CPU job or a job array ("More SO-100/101 owners") |
| `so100_units.py`, `so100_views.py`, `so100_leaks.py` | its three checks: degrees or percent by the servo's step, scene and gripper camera by their still pixels, copies of test recordings by their states; `so100_calib.py` and `filter_v2.py` use the first and the last |
| `mix_cache_same.json` | the code files whose present contents build the same mix as an earlier commit for every run without `so100_v4` and `so101_sim`, so that its mix caches stay good (`mix_cache.py`) |
| `tier1.py` | the Tier-1 sets' rules: which episodes pack, their instructions (F1, F2, M2) and conversions; pack_v2.py calls it |
| `roboarena.py` | RoboArena's failures: the stripped index (R1), safe unpickling of its NPZ (R2), resumable fetch, packing |
| `relabel_so100.py` | Ai2's relabels of the community sets (`allenai/MolmoAct2-SO100_101-Dataset`): fetch, spot check, and apply to the stores' episode tables |
| `fetch_wrist.py` | the raw wrist-camera streams (`raw/v2/<set>/wrist/`, never deleted) of the Tier-1 sets, Taco Play and the community sets `so100_wrist.csv` marks `wrist`; `list` writes what wrist data the other sources hold and how big |
| `pack_wrist.py` | the wrist sidecar of a packed store (below) and its check; `--sheet 50` draws 50 random (external, wrist) pairs for the eye check |
| `so100_wrist.csv` | per community set and camera, the wrist audit's verdict (`view`: wrist or scene); `fetch_wrist.py` and `pack_wrist.py` use the `wrist` rows only |
| `filter_v2.py` | stage-1 filters: per-source keep and drop lists with reasons, and idle-end trims, for `OPI_V2_FILTER` and `OPI_V2_TRIM` |
| `frame_importance.py` | FrameSkip's per-frame scores (action change, visual-action coherence, progress, gripper) in one CPU pass, written to each store's `meta/frame_importance.parquet` for `train.py --frame-importance` (stage 2's V2.md, section 5d); `--estimate N` times the pass for N rows |
| `so100_modal.py` | packs `so100_v3` on Modal CPU containers, from the raw files to the public repository `open-pi-v2-so100-v3` (the steps are in its docstring) |
| `so100_audit.py` | the text check of `so100_v3`: Ivy's question put to Qwen 3.5 397B; its answers go into `so100_ivy_sets.csv` |
| `so100_sets.py`, `so100_ivy_sets.csv` | per community set, whether its text fits its video (Ivy's check for v1 and v2, [the note](../../docs/pilots/2026-12-24-ivy-labels.md); `so100_audit.py`'s for v3) and what the loader does about it, for `OPI_V2_SO100_SETS` |
| `bridge_ivy.py` | packs `bridge_ivy` out of v1's Bridge frame store and Ivy's instructions, checks it row by row against `BridgeFrames`, and swaps it in; run it again when there are more labels |
| `paired.py`, `paired_modal.py` | the paired value stores ("Paired rollouts"): which rollouts, how a win gets its failure, the packing of one, and the check of a finished store; and the CPU containers that pack and upload them |
| `roboarena_done.csv` | the 44 RoboArena rollouts scored as failures whose video shows the task done; the loader never loads them |
| `episode_faults.py`, `episode_faults.csv`, `fractal_failures.csv` | single episodes and sets with a fault no rule can see (audits of 26 December), and what the loader does about each: copies, wrong texts, dark or jumping episodes and staged failures leave, contradictory phrases are taken off, frozen wrist views are hidden, stale opening rows are cut |
| `fractal_rewards.py` | makes `fractal_failures.csv`: reads the reward of every Fractal episode out of the original public files (111 GB streamed, nothing kept, about 7.5 minutes with 8 workers) and finds each in the store |
| `human_video.py`, `human_segments.py`, `human_modal.py` | human video (below): which clips are packed, their instructions and the packing workers (the second: clips cut out of long recordings, EPIC-KITCHENS-100 and HoloAssist); the third runs them on Modal CPU containers |
| `paraphrase/` | `google_paraphrases.json`: other wordings of Fractal's and BC-Z's instructions, shown in 30% of their training draws |
| `yam.py`, `yam_modal.py` | the two-arm YAM sources: which episodes, the merged tasks, the mistake segments, the letterbox crop; and the Modal CPU jobs that pack and upload them |
| `yam_mistakes.py` | which rows of `yam_abc` the value-only view `yam_abc_mistake` draws |
| `bimanual.py`, `bimanual_modal.py` | the FineART and AgiBot sources: which episodes, what is left out and why, the check of pictures against joints; and the Modal CPU jobs that measure, pack and (FineART only) upload them |
| `galaxea.py`, `galaxea_modal.py` | the Galaxea source: which episodes and rows, the texts, the packing of a set, a review of each shard; and the Modal CPU jobs ("Galaxea R1 Lite") |
| `habit.py`, `habit_modal.py` | the HABIT source: which scenarios, the task and step texts, the pose check, the packing of a shard, a sheet per scenario; and the Modal CPU jobs ("HABIT") |
| `habit_scenarios.csv` | the audit of the pinned revision: per scenario its episodes, rows, source texts and steps, whether it is kept, and whether a person has held our text against its video (`checked`). The plan stops when it differs |
| `raiden.py`, `raiden_modal.py` | the two TRI Raiden sources: the cut of the frozen tail, the plan, the packing of a shard, a sheet per shard; and the Modal CPU jobs ("TRI Raiden") |
| `raiden_pairs.csv` | the 135 pairs of `raiden_paired`: episode numbers, start, task, policy, length, tail and length bin of each win and failure |
| `store_manifest.py` | `meta/manifest.json`, written last into a store of `sources.MANIFEST_LAST`; the loader refuses such a store when the manifest or a listed file is missing |
| `private_out.py` | stops a job that would write pictures of people into a git repository |
| `galaxea_sets.csv`, `galaxea_left_out.csv` | the audit of the pinned revision: per set its task, episodes and how many are kept; each left-out episode and why. The plan stops when it differs |
| `hours.py` | the hours of every source by group of the mix, packed and as the loader serves them |
| `smoke_fixes.py` | a quick loader check on the packed stores with the options of the environment (no torch) |
| `test_v2_data.py`, `test_v2_fixes.py`, `test_tier1.py`, `test_human_video.py`, `test_yam.py`, `test_paired.py`, `test_so100v3.py`, `test_bimanual.py`, `test_episode_faults.py`, `test_yam_mistakes.py`, `check_contract.py` | the tests (the second: the load-time fixes, the third: the Tier-1 rules and relabels, the fourth: human video; the fifth: two arms, and one-arm robots unchanged; the sixth: the paired stores; the seventh: `so100_v3`'s wrist list and text check; the eighth: FineART and AgiBot; the tenth: `yam_abc_mistake`; all but the first on synthetic data), and the check against the model side's own code |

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

`V2Frames` joins it on (episode, row) right after reading each data shard, before the episode filters, the sort and `OPI_V2_TRIM`. A row the sidecar does not list (with a warning), or with `wrist_std` under 5, has no wrist view; a source without `wrist/` has none. A two-arm store has `wrist_left/` and `wrist_right/` in place of `wrist/` ("Two wrist cameras" below). `train.py --wrist 1` reads it (stages/02-base-vla/V2.md, section 5e).

## Two arms (YAM)

`yam_abc` and `yam_molmoact` have 14 numbers of state and action: the left arm in slots 0-6, the right in 7-13, each six joints and its gripper (slots 6 and 13). Joints are stored in degrees and grippers in 0 ... 100, so the joint thresholds of the filters and of `OPI_V2_IDLE` fit them as they fit SO-100. The loader always serves the arm targets relative to the state of the chunk's first row (`convert.RELATIVE`, with the `relative` part of `stats.json`) and the grippers absolute; every rule that looks at motion or at the gripper looks at both arms. In `yam_abc`, `skip_rows` of `episodes.parquet` marks the annotators' "mistake" segments: no drawn chunk touches one, but the rows stay as past frames and in the episode's length.

`yam_abc` takes up to 5 hours of every task: episodes with subtask labels first, then episodes without, which `episodes.parquet` marks with `has_subtasks` = false. **Nobody marked the mistakes in the unlabelled episodes, so those mistakes stay in the training data.** In the labelled ones they are about 7% of the time. `OPI_V2_UNLABELLED=0` leaves the unlabelled episodes out and a number between 0 and 1 draws that share of their rows; it is off by default (1), so every episode is used.

`yam_abc_mistake` gives those mistakes to the value expert, and to nothing else (`v2_frames.MistakeView`, `yam_mistakes.py`). It reads the packed `yam_abc` store: nothing to fetch or pack, and `yam_abc`'s own draws stay as they are.

- **Episodes.** Only those with `has_subtasks` = true, and none with a "trim" label (29, where people reach in; 19 of them hold a mistake too).
- **Tasks.** Only those with at least 5 episodes with a mistake and 5 without: 124 of 176. `OPI_V2_MISTAKE_MIN_EPS` sets another number for a small store.
- **Balance.** Over all rows, the task alone tells a mistake with an AUROC of 0.73. The place in the episode tells it too: mistakes are common in the first second and rare in the last ones. So each mistake is matched with a clean stretch of the same length, from the same task and the same tenth of an episode, as near its own place as can be. Every task is half mistakes in each tenth, in its rows and in its draws. The clean stretches come mostly from other episodes, chosen so that each episode gives about as many clean rows as mistakes. A mistake that finds no match is left out (1.5% of the rows).
- **Clean rows.** None within 5 s after a mistake, where a past picture would show it.
- **Value.** A mistake counts as a failure and a clean row as a win, in a balance domain of their own (`yam_abc_mistake_paired`). A TD partner lies in the same segment and the same tenth, so no pair goes from a mistake to a clean row.
- **Size.** 25.2 hours of mistakes in the training split, before the near-still rows leave, and as many clean ones.

It is in no mix yet. To try it, name it in `OPI_V2_MIX`; to put it in for good, give it a share in the value pool of `v2_frames.MIX_GROUPS`. `OPI_V2_FAILURES=off` takes it out with the others. When `yam_abc` is there and the view cannot be made (no labels, no task with enough episodes, trims packed among the mistakes), `build_mix` stops.

The spike rule of `filter_v2.py` differs on two arms: a jump of the command counts only when the measured arm does not follow it. With the one-arm rule, 30% of the first `yam_abc` episodes and 16% of `yam_molmoact`'s would leave for one fast motion, and the arm really made 95% and 99% of those motions. Now 0.8% of the full `yam_abc` leaves for it (264 of 33,133 episodes). The rule is off on every store that trains the value expert alone (`sources.value_only`: `soar` and the paired sets), one arm or two, since real failures hold collisions and jerks.

The main frames are the top camera.

Each arm's wrist camera has a sidecar of its own ("Two wrist cameras" below).

ABC's videos hold a picture between black bars in several shapes (mostly 28, 42 or 49 of 224 rows); the bars are measured per episode and cut on every camera, then the picture is resized.

Share of train rows left out as near-still by `OPI_V2_IDLE=1`, before the change (radians, left arm only), with degrees alone, and now (degrees, both arms and both grippers):

| Source | Before | Degrees, left arm | Now |
|---|---|---|---|
| `yam_abc`, its first 55 hours | 49.8% | 9.6% | 0.3% |
| `yam_abc`, all 899 hours | not measured | not measured | 0.5% (and 5.0% for touching a mistake) |
| `yam_molmoact` | 68.3% | 38.9% | 5.3% |

A FAST tokenizer fitted on these two alone gives 25.6 (`yam_abc`) and 21.9 (`yam_molmoact`) codes a chunk on average; 23% and 10% of chunks have more than 32 codes, 0.55% and 0.18% more than 48.

`yam_modal.py` packs them on Modal CPU containers (its header has the commands). The FAST tokenizer must be refitted with them in the mix.

## Two arms (FineART and AgiBot)

Both stores have the layout of the YAM ones: 14 numbers, the left arm first, grippers in slots 6 and 13 (0 ... 100, 100 = open), arm targets served relative to the chunk's first state, and a sidecar per wrist camera ("Two wrist cameras" below). In both sources the recorded action at a frame is the measured state of the next frame (checked on every row), so nothing is shifted again: the target of a 5 Hz row is the state at the next one.

`fineart`: six joints and a gripper per arm, in degrees.

- The slot the source names `gripper` is the sixth joint, the wrist's roll (-180 to 180 degrees). The gripper is `gripper_finger` (0 to 0.04 m).
- 597 of the 40,543 episodes run at 90 Hz, rows and video, although the dataset's info says 30 for all. `fps` and `step` in `episodes.parquet` are the episode's own.
- 496 episodes pair a whole 30 fps video with only the first third of its 90 Hz rows, so pictures and joints drift apart. They are left out. While packing, every episode's picture motion is compared with its joint motion, and one that fits a 90 Hz reading much better is refused (2 more were).
- The first picture of nearly every video is black (up to three at 90 fps); the next one stands for it.
- The annotators' subtasks are kept as `subtask_rows` and `subtasks`, as in `yam_abc`. Misspelt and doubled task names are repaired (`FINEART_TASKS`).
- The source's card mentions success and quality notes, but its files hold none, so every episode counts as a demonstration.

`agibot`: this robot has seven joints per arm, which do not fit 14 numbers, so the store holds each hand's pose in the robot's base frame: x, y, z in centimetres, roll, pitch, yaw in degrees, then the gripper.

- Relative rotations are computed as rotations, never as differences of angles (`convert.ROTATIONS`): the loader serves the transpose of the state's rotation times the target's, as roll, pitch, yaw. Code that turns predictions back into poses must use `convert.absolute_target`.
- The raw gripper value grows as the jaws close; the store turns it over. The gripper target is the measured state, as for the arms.
- An episode is one annotated step of a demonstration with its own instruction (median 7.4 s).
- Left out: 19 tasks with dexterous hands, which have no gripper (67 h: 475, 536, 549, 554, 577, 578, 595, 608, 620, 622, 660, 679, 705, 710, 727, 730, 731, 749, 753); clips in which the base drives (110 h); clips with a jump of the pose (20 h); clips under two seconds (6 h).

Share of train rows that `OPI_V2_IDLE=1` leaves out as near-still: `fineart` 3.8%, `agibot` 4.7%. The FAST tokenizer must be refitted with both in the mix. `agibot` stays on the Modal volume (`open-pi-data/derived/bimanual/agibot/stage`): it is larger than the private quota on the Hub.

## Steps that people wrote

With `train.py --reasoning`, a robot store can have the policy write its annotators' steps as `<subtask>...</subtask>`, as the tracked hands do. The store must ask for it: `"step_texts": true` in `meta/info.json`, and in `episodes.parquet` per episode `subtask_rows` (the packed row each step starts at, rising) and `subtasks` (its text). Without that word nothing changes, columns or not: `yam_abc` and `fineart` have the columns and stay as they are.

- A draw writes the step in force at its row, and nothing else: no `<think>`, memory or motion, because nobody wrote any (`subtask_only`). `--reason-split` says how often, and a step of more than 48 tokens is left out, never cut.
- The instruction stays the task. Hands show the step as the instruction in half of their draws, but they have no value entry. A robot's return and TD partner are the whole task's.
- A step that only repeats the task counts as none, and so does an empty one. A packer uses either for "no label".
- A draw of the source's reasoning view has its label, not the step.
- The mix's hash holds the steps, so a run does not resume on a store whose steps changed.

`galaxea` and `habit` declare their steps.

## Galaxea R1 Lite

`galaxea` is the arms-only part of Galaxea's Open-World dataset: homes and offices, 15 fps, a head camera and two wrist cameras. The robot (`r1lite_bimanual`, id 12, tag `r1lite`) and its converter `convert.r1lite` belong to the R1 Lite, not to this source: the next R1 Lite set uses them as they are. The layout is the two-arm one above.

**The tag is shared, the scale is not.** Every store has its own `stats.json`, so under one tag the same normalised number would be two different angles. A second R1 Lite source (BodenAI's) needs `stats_from="galaxea"` in `sources.py`, or a split tag of its own in `SPLIT_TAGS`. `test_galaxea.py` stops until it has one of the two.

- **Grippers are 0 to 100 in the source** (100 = open). `convert.yam` would multiply them by 100 again. `finish` stops when the store's grippers are not in 0 ... 100.
- **Actions** are the leader arms' commands, 4 frames ahead of the joints in the median, usually 2 to 6. In 312 episodes they do not match the joints or run at the wrong time. Those are left out: the whole Bedside_Console set (109), 139 of the 201 in `Pour_Water_20250806_011`, 64 elsewhere. 18 more go for smaller faults, and one for the steps of another task. 7,012 of 7,343 episodes stay.
- **Misfiled episodes.** Episode 94 of `Connect_Router_Cables_20250625_002` fills a fridge. `misfiled` finds such an episode from the step texts alone, before any video is downloaded: under a quarter of its words (without everyday ones such as "pick" or "table") are in the set's task or in at least two, and 2%, of the set's other episodes. Every other episode with enough words to judge knows at least half of them. It cannot judge an episode with fewer than three such words or no step texts (426 of 7,234), nor see a whole set, or a large part of one, that is filed wrongly. Most of the 426 are in four sets, so look at their sheets: `Put_The_Glasses_In_The_Glasses_Case_20250722_008` (all 67), `Lift_The_Steamer_Lid20250618_001` (96 of 100), `Put_The_Phone_Back_In_place_20250716_006` (54 of 56) and `Organize_Dried_Fruit_And_Meat_Shelves_20250702_003` (168).
- **Rows never trained on.** An episode is packed whole. Rows that the source marks "unqualified" (6.05%), in which the base drives or the torso moves (0.5%), or whose label says nothing happens are its `skip_rows`. The loader draws no chunk that touches one, so no chunk joins the two sides of a gap. They stay as past frames.
- **Texts.** The source's task is a folder name, so each set has a sentence (`TASKS`, 52 different ones). The annotators' steps are in `subtask_rows` and `subtasks`. Where a step says nothing about the arms, it is the task's text.
- **Table files.** For the first episode of a set's second table file, `meta/episodes` names the first file. The plan reads the file off the tables.
- **Video files.** The videos have no episode numbers in them, so a wrong file or time in `meta/episodes` would give an episode another one's pictures. `plan` stops when the episodes of a video file do not fill it one after the other, and names the file with every episode in it (the times do not tell which one is wrong). After a look at the file, `--allow-odd-videos` plans all the same. The plan's report keeps the list (`odd_video_times`).

```
modal run stages/06-v2-data/galaxea_modal.py::pilot --out <folder>        # two sets into a store of their own; sheets and stats.json
modal run stages/06-v2-data/galaxea_modal.py::plan                        # stops unless 7,012 episodes and 2,324,348 rows, or when a video file is odd
modal run --detach stages/06-v2-data/galaxea_modal.py::shards             # 75 sets, 95 shards; a done shard is skipped; --sets a,b for some
modal run stages/06-v2-data/galaxea_modal.py::finish
```

`plan` prints 222 left out of 7,234 episodes, not 331 of 7,343: Bedside_Console has nothing to pack, so its 109 are never planned.

**Nothing is lost quietly.** An episode or a wrist view that does not decode makes its set a failed one, and its shard is not done: run `shards` again and that shard is downloaded and packed again. `finish` stops, before it writes anything, while a shard, an episode or a wrist view is missing, or when the plan does not hold all 7,012 episodes. Its message lists what is missing. After a person has looked, `--accept-missing <set>/<episode>,...` on `shards` and `finish` goes on without the named ones, and `info.json` keeps the list (`accepted_missing`). A shard of which nothing decodes, or none of one camera's pictures, cannot be accepted this way.

**The sheets show people's faces.** `--out` (and `--root` of `galaxea.py`) stops at a folder inside any git repository, `outputs/` included.

**At most four downloads at once.** One function reads the Hub. It has at most `HF_WORKERS` (4) containers, and each reads one file at a time. Two runs do not share that limit, so never start two, and none beside another packer that reads the Hub.

**Look at the pilot before the rest.** In the sheets a red frame marks a skipped row. `reports/review-shard-XXXX.json` has the near-blank frames of each camera, the state's range, and the episodes whose pictures and joints are more than three frames apart. It only reports: nothing is dropped by it.

**After `finish`,** the store is on the private volume (`open-pi-data/derived/bimanual/galaxea/stage`). It is in `IN_VOLUME` and in the mix (1.45%) since 28 December. The steps that a new store takes before a run draws on it:

1. Add `"galaxea": "derived/bimanual/galaxea/stage/datasets/v2/galaxea"` to `IN_VOLUME` in `v2_gates.py`. Not before: `v2_text_embed.py` stops when a store of that list is missing.
2. Run `filter_v2.py`, `text_embed.py` and `frame_importance.py` on it.
3. Refit FAST, with every new store there.
4. Give it a share in `MIX_GROUPS` (or `OPI_V2_MIX`), and build the mix cache again.

## HABIT

`habit` is `configinc/HABIT` (`full/`): two Franka FR3 arms at a table with a person opposite, 10 fps, one upright front camera and two wrist cameras. The robot is `fr3_bimanual`, id 13, tag `fr3_two_arms`. The layout is the two-arm one, with hand poses as AgiBot has them.

- **Poses** are measured, in centimetres and degrees, each in its own arm's base frame (AgiBot's two hands share one). `robot0` is the left arm.
- **The hand frame is tilted by 45 degrees** about its own y axis (`convert.FR3_TILT`). In the source's frame a jaw that points sideways has a pitch near 90 degrees, and roll and yaw jump: 962 jumps over 45 degrees in the 1,554 audited episodes, 4 in the tilted frame. To drive the robot, turn a predicted rotation back with the transpose of `FR3_TILT`.
- **Grippers** are 0 = open and 1 = shut in the source, and turned over: 100 = open in the store. On most frames where the command changes, the measured column holds the new command. `convert.clean_grip` reads those frames between their neighbours.
- **Targets.** The arm's is the measured pose at the next row, the gripper's the last command in the window. The recorded action is small scaled steps, and the recorded target poses are wrong by up to 7 m, so nothing reads either.
- **Gestures.** A scenario leaves when a robot step depends on what the person points at or asks for, and our text does not say it: 17 of 66 scenarios, 2,323 episodes. The step texts decide, because the task texts rarely mention it. 8,240 episodes stay.
- **Pose check.** The audit read 1,554 tables; `check` reads every one before its videos are fetched. A hand that moves over 20 cm or turns over 45 degrees between two frames leaves the episode out. `info.json` names each (`dropped`), and `finish` stops above 1%.
- **"Recovered" episodes** (595 of those that stay) are finished demonstrations. They train like all others and are no failures.
- **Texts.** Many task texts name the person's part ("pour a drink"), so each scenario has a sentence about the robot's (`TASKS`). The operator's steps are in `subtask_rows` and `subtasks`, reworded (`STEPS`). An episode in which a pedal press is missing has none (`no_step_labels`).

```
modal run stages/06-v2-data/habit_modal.py::pilot --out <folder>          # two small scenarios into a store of their own; sheets and stats.json
modal run stages/06-v2-data/habit_modal.py::plan                          # stops unless 8,240 episodes and 2,238,408 rows
modal run --detach stages/06-v2-data/habit_modal.py::shards               # 82 shards; a done shard is skipped; --sets S5780,S6754 for some
modal run stages/06-v2-data/habit_modal.py::finish
modal run stages/06-v2-data/habit_modal.py::sheets --out <folder>         # 49 sheets and index.csv
```

**Look at all 49 sheets after a new packing.** On 28 December every task text was held against the video of at least three episodes, and nine scenarios whose texts name a side against 42. Two were wrong: S5243 (the bag goes to the left) and the steps of S9242 (the cans come in any order). Each sheet has our text and the source's above six episodes, and says when the text is unchecked. To repair one, change `TASKS` or `STEPS` and run `finish` again: the store keeps the steps' numbers, so nothing is packed again. Then set `checked` in `habit_scenarios.csv` to 1. `info.json` lists the rest (`texts_not_checked`).

**Steps that the person did** (`human_steps.py`, part of `filter_v2.py`): a step whose text is about handling something, in which both grippers stay over 95% open and neither hand's positions span 10 cm. Its rows go into the filter list's `skip_rows`, and the loader draws no chunk that touches them. An episode of such steps alone leaves, and so does a scenario with more than half of its rows in them (`human_done`). `habit_modal.py::screen --out <folder>` is a dry run that writes nothing to the volume. On the packed store of 27 December it finds none: where both hands stay open (S5696, S8186, a few of S8097), the robot spreads, presses or shuts the box with open hands.

**The limit is the number of requests.** One function reads the Hub, in at most four containers that each read one file at a time (`OPI_HABIT_DOWNLOADS` makes it fewer). Never start two runs, and none beside another packer that downloads from the Hub.

Losses, `--accept-missing` and the ban on `--out` inside a repository are Galaxea's. `finish` makes the lists and statistics in a temporary folder and puts them into `meta/` when all of them are right, `info.json` last: a store without it is not finished.

**After `finish`,** do as for Galaxea (`IN_VOLUME` and the share, 1.45%, are in since 28 December): `"habit": "derived/bimanual/habit/stage/datasets/v2/habit"` in `IN_VOLUME` (not before), then the filters, the text embeddings, FAST, a share, and the mix cache.

## TRI Raiden

Two stores from one lab with two YAM arms at 30 fps, both private (`raiden.py`). `raiden_teleop` holds demonstrations and trains the policy only: its `policy_type` is `teleoperated`, so the loader takes no value data from it. `raiden_paired` holds rollouts of four policies, one win and one failure from the same recorded start, and trains the value expert only. It is scaled by `raiden_teleop`'s statistics, so pack that one first and keep both side by side.

- **Numbers.** `observation.state` and `action` are 20 end-effector numbers in this source and are never read. The 14 joints are `joint_state` and `joint_action`. Grippers are clipped to 0 ... 1.
- **Tail.** The last 1 to 3 s of every rollout repeat one row of joints exactly while the pictures show the arms driving home. The episode ends where the joints freeze. Demonstrations have no such tail and are packed whole.
- **Wrists.** The wrist pictures are upright in the source. Nothing is rotated.
- **Pairs.** Failures run longer than wins. In the first list of 208 pairs the length alone told the outcome (AUROC 0.61). `raiden_pairs.csv` is a new choice of 135 pairs from 128 starts (121 in the training split, 14 in the validation split). Within each split, each task has as many wins as failures in every length bin, and as many of each policy. In the training split the episode's length now gives 0.51, and the policy, the task and the start give 0.50. Policy and task together give about 0.6 over the rows they are counted on, which is no leak: outcomes swapped at random within the pairs give about 0.7 there, and fitted on the training split they give 0.52 on the validation split.
- **A lost rollout.** The loader counts the length bins. When one is uneven, a run whose mix or `OPI_V2_SOURCES` names `raiden_paired` stops, and any other run leaves the store out with a warning. So a filter list may not remove a single rollout, and a rollout that cannot be packed means choosing the pairs again. `finish` accepts no losses.
- **Other pairs.** The plan keeps the sha256 of the `raiden_pairs.csv` it was made from. When the file changes, every step on that store stops: remove the store and plan it again, or put the old list back.
- **Personal fields.** The source's tables name stations, runs, checkpoints and dates and hold notes. Only the columns in `EPISODE_COLUMNS` and `ROLLOUT_COLUMNS` are read, and `finish` refuses a store with a column that is not in `STORE_COLUMNS`.

```
modal run stages/06-v2-data/raiden_modal.py::pilot --source raiden_teleop --out <folder>     # two data files; sheets and stats.json
modal run stages/06-v2-data/raiden_modal.py::pilot --source raiden_paired --out <folder>
mkdir -p <folder>/stores                                                                     # outside every git repository, like --out
modal volume get opi-data open-pi-data/derived/raiden/pilot/stage/datasets/v2/raiden_paired <folder>/stores/
uv run stages/06-v2-data/filter_v2.py --data <folder>/stores --out <folder>/lists --sources raiden_paired
modal run --detach stages/06-v2-data/raiden_modal.py::pack --source raiden_teleop            # refused before its pilot is finished
modal run --detach stages/06-v2-data/raiden_modal.py::pack --source raiden_paired            # refused before raiden_teleop is finished
```

**Run `filter_v2.py` on the `raiden_paired` pilot before the full pack** (the three lines after the pilots). `raiden_paired.csv` must say `keep` = `yes` on all 8 rows. A `no` (`blank_frames`, `frozen_video` or `short`) shows a rule that takes real rollouts away, and one lost rollout is enough to make the full store useless: look at the pictures and settle it first. The pilot holds only 4 of the 135 pairs, so run the filter again on the full store right after its `finish`, before it goes into `IN_VOLUME`.

At most two containers download at once. Never start two runs, and none beside another packer that downloads from the Hub. `--out` must be outside every git repository.

**After `finish`,** do as for Galaxea, with `"raiden_teleop": "derived/raiden/full/stage/datasets/v2/raiden_teleop"` and the same for `raiden_paired` in `IN_VOLUME` (not before; both are in since 28 December, with 0.85% and 0.5% of the draws). `meta/manifest.json` lists the size of every file. Run `raiden.py finish` again when a listed file changes, or to list one that was added later, such as the text embeddings. Then run `shortcut_probe.py` on the new mix.

## Training with it

```
OPI_DATA=... PYTHONPATH=stages/06-v2-data uv run stages/02-base-vla/fast_refit.py --chunks v2_frames:chunks   # once, with the run's OPI_V2_* options set
PYTHONPATH=stages/06-v2-data uv run stages/02-base-vla/train.py --stage 2b --recipe v2 ... --v2-data v2_frames:source --fast-dir <refit folder>
```

`OPI_V2_REASON_PASSES` (default 16) limits how often a labelled row is drawn over the launch run, its plain draws counted (V2.md, section 5f). `OPI_V2_MIX="bridge=0.4,droid=0.2,..."` overrides the mix and `OPI_V2_SOURCES=bridge,droid` limits the sources. The default mix is balanced across robots (Franka 20.09%, Google robot 12.79%, WidowX 6.14%, SO-100/101 10.96%, Bimanual 25.02%, human video 15%, value pool 10%; the table is in stages/02-base-vla/V2.md, section 5f). A source that is missing is skipped with a loud warning; its share goes to its own group, and to the other groups only when nothing of its group is here. The reasoning draws move inside a robot group too: until the new labels of `so100_v1` (run `sensors15`) are published, it gives no reasoning, and `armnetbench` gets its share, 29.1% of the reasoning draws in place of 3.3% (before the caps and the repeat limit). train.py stops at that ("so100_v1 has no reasoning labels"); do not launch with `--allow-mix-drift` before they are published. train.py also refuses to start if a source ends above 1.5 times its share or a group above 1.25 times; `--allow-mix-drift` overrides that. `OPI_V2_FAILURES=off` leaves the value pool out. In the last 12% of the steps (`train.py --cooldown-frac`) the same loader moves to the cool-down mix by itself: robot demonstrations at 91.5%, value pool at 4%, human video at 4.5%, reasoning at 35%. To switch `bridge_ivy` off, give its 0.59% back to `bridge` in `v2_frames.MIX_GROUPS`, or name a mix without it in `OPI_V2_MIX`. With `--reasoning`, every source with labels in `$OPI_V2_REASON_DIR` (default `<data root>/derived/reason-v2`, `<source>/label-off/reasoning.parquet`, written by `stages/00-set-the-table/data/reason_v2.py`, with `mismatched.json` beside a cleaned table) and Bridge with `--reasoning-parquet` get a view of their labelled rows, `<source>+reason`, that takes `OPI_V2_REASON_SHARE` (default 0.25) of the draws, split by robot as `v2_frames.REASON_MIX` says (56.7% WidowX, 14.1% Franka, 29.1% SO-100/101) and taken out of the source's own share, at most 75% of it; the plain sources then carry no reasoning. `OPI_V2_LABELS=off|drop|strict` sets which community episodes are left out for their instruction (default `drop`; the rules are in `sources.label_problem`). Without a refit tokenizer, only Bridge samples carry FAST codes (v1's tokenizer); once `fast_refit.py` has run, pass its folder with `--fast-dir` and every robot it knows gets codes. train.py stops at start if a behaviour-cloning source would get none, or if the refit's `tokenizers.json` says `all_pass: false`; it logs every source's coverage either way.

## Quality filters

Six filters are on without setting anything (`load_options.py`). train.py stops at start if one is off, if its file is missing, or if a list does not cover every episode of a store.

| Filter | Variable (default) |
|---|---|
| broken, blank and badly labelled episodes | `OPI_V2_FILTER` (`<data root>/derived/v2-quality/filter`) |
| idle starts and ends cut | `OPI_V2_TRIM` (on; the trims are in the filter's lists) |
| near-still chunks not drawn | `OPI_V2_IDLE` (1; every robot source, Bridge included, wins and failures alike) |
| SO-100 calibration: flipped sets turned over, unsure and bad sets out | `OPI_V2_SO100_CALIB` (`<data root>/derived/v2-quality/so100_calib.json`) |
| SO-100 sets whose text does not fit the video | `OPI_V2_SO100_SETS` (`ivy`) |
| unusable SO-100 instructions | `OPI_V2_LABELS` (`drop`) |

Set a variable to `off` to turn its filter off. train.py then starts only with `OPI_V2_RESEARCH_UNFILTERED=1`, which prints every problem in a banner; use it for research, never for the main run.

Two of them need files made from the packed stores, on the CPU. Make them again whenever a store is added or packed again:

```
uv run stages/06-v2-data/so100_calib.py --data $OPI_DATA/datasets/v2 --out $OPI_DATA/derived/v2-quality/so100_calib.json
uv run stages/06-v2-data/filter_v2.py --data $OPI_DATA/datasets/v2 --out $OPI_DATA/derived/v2-quality/filter --workers 2
uv run stages/06-v2-data/frame_importance.py --sources all --workers 8        # FrameSkip's scores, for --frame-importance
uv run stages/06-v2-data/smoke_fixes.py --data $OPI_DATA/datasets/v2 [--fast-dir <refit folder>]
```

Then run `fast_refit.py --chunks v2_frames:chunks` once. It reads the filtered data, since it uses the same defaults; a tokenizer fitted before 24 December saw the unfiltered chunks. One fitted before the padding fix of 25 December (no motion past an episode's end) learned its codes and passed its check on the repeated deltas: fit it again. `stats.json` does not change, since its percentiles are over rows, not padded chunks.

RoboArena's deny list (`roboarena_done.csv`) is always applied and has no switch. So are the lists of `episode_faults.py` and these repairs of 26 December, all at load time, with nothing to pack again:

- **Turns.** An arm action that is a difference of roll, pitch and yaw has huge numbers for a small turn when the hand is level (pitch near ±90 degrees). `convert.short_turns` writes such rows small on DROID, MolmoAct, FMB, Hydra and BC-Z. `filter_v2.py`'s spike rule counts the true angle there, which brings back 1,369 good DROID episodes. A row stays as it was when the small numbers lose more to the clip (17% of DROID's mended rows, 61% of `molmoact_household`'s). The loader refuses lists of these sources, and of the SO-100 ones, made before that (they have no `spike_rule` column).
- **Hydra's main camera** runs one row late (`v2_frames.MAIN_LATE`): each row takes the main picture of the next one. State, action and wrist picture stay.
- **Bridge, in v2 only**: listed copies and wrong texts leave, yaw steps across ±180 degrees are wrapped, and scene names leave the texts ("put knife in pot cardboard fence") and the reasoning labels. In 318 labelled episodes the reasoning takes the name for a thing to work towards or around ("topple the metal pot onto the cardboard fence"): they train everything but reasoning. v1 calls the same `BridgeFrames` without these switches and reads what it always read.
- **`bridge_ivy`** keeps only episodes whose text the labeller was at least 85% sure of and that finish.

A listed episode counts only while the store's episode of that number has the listed length. After another packing it does not, and train.py stops until the list is made again.

**After taking this version**, once and in this order:

1. `so100_calib.py` (the command above), or put its new file in place as `so100_calib.json`. The filter reads it, because it keeps one copy of a recording and that must not be one the loader leaves out later. It does not run on the SO-100 sources without the file or with one from before 26 December.
2. The reasoning labels: `reason_motion.py rehint --sources so100_v3`, then `reason_sensors.py --sources <every labelled source> --drops` (both in `stages/00-set-the-table/data/`, or `reason_modal.py`).
3. `filter_v2.py` for `droid`, `fmb`, `hydra`, `molmoact_household`, `molmoact_tabletop`, `bc_z`, `droid_fail` and the three SO-100 sources, these three in one call. SO-100 lists from an earlier commit of 26 December have the `spike_rule` column too, so the loader cannot tell them apart: make them again.
4. `text_embed.py --sources bridge`: 22 texts get a row at the end of Bridge's table (about a minute on a CPU).
5. `frame_importance.py`, if the run uses `--frame-importance`: the scores follow the scaled actions, and Hydra's follow the pictures one row later.
6. `fast_refit.py`: the actions have changed, and SO-100's are relative over one scale in degrees now.
7. The mix cache, then the fixed validation set (`val-index.json`), then the staged reads (`stages/02-base-vla/modal/v2_stage_reads.py`), if the run uses them. A pack of reads from before does not hold what is read now: Hydra shows the next row's main picture and starts later in 362 episodes, listed episodes are gone, and RefSpatial has fewer turns.

**SOAR's `info.json`.** A `soar` store packed before 24 December says `"domain": "real"`. The loader reads it as `soar_paired` and warns; change the field to `"soar_paired"` in the store's `meta/info.json` (nothing needs packing again).

## Load-time fixes

Fixes that change what the stores serve without packing them again (`load_options.py`). The quality filters above are on by default, and so are the symmetric action scale and the relative SO-100 targets; every other one is off unless its variable is set.

| Variable | What it does |
|---|---|
| `OPI_V2_SO100_CALIB=<json>`, `OPI_V2_SO100_UNSURE=keep` | the calibration check of the community sets. `so100_calib.py` gives every set one verdict: `keep`; `flip` (the joints named in its `slots` are turned over after scaling: shoulder_lift, and on 18 sets elbow_flex too); `unsure` (left out, train and val; `OPI_V2_SO100_UNSURE=keep` keeps them); or `bad` (the arm's targets do not lead to its states, or its lift angle jumps by 360 degrees: always left out). A strong lift and elbow correlation decides alone; otherwise two of three signs must agree (that correlation, the range of the lift, and which way of counting keeps the gripper's tilt steadier); an arm that seems to count both joints the other way is `unsure` when the tilts are close (`paszea/so100_lego_mix`). The 90 degree offset of the newer calibration needs nothing: the targets are relative to the state, and the state is scaled with each set's own statistics. On the real stores (26 Dec), 928 sets: 675 keep, 239 flip, 3 unsure, 11 bad. A file made before 26 Dec (format 1) is refused at the start of a run, since it leaves out 10.9 good hours and leaves 4.6 hours of 19 sets with the lift the wrong way round (on 18 the elbow too): make it again (4 seconds, no pictures needed). `sim_server.py --robot-store` reads the same file and turns the slots back on the way to the arm; what a run turned over is in its checkpoints (`so100_record`), and the server and a resume refuse a file that turns the set another way |
| `OPI_V2_FILTER=<folder>`, `OPI_V2_FILTER_IGNORE=a,b`, `OPI_V2_TRIM=1` | `filter_v2.py`'s lists: dropped episodes leave (except for the reasons ignored; `label_*` ignores every label rule); with `OPI_V2_TRIM` the idle ends are cut and the episode renumbered from 0 |
| `OPI_V2_TAGS=split` | one robot tag per source and rate (`sources.SPLIT_TAGS`: `google_robot_fractal`, `google_robot_bcz`, `franka_taco`, `franka_droid`) |
| `OPI_V2_FAST_STEPS=valid` | FAST codes cover only the source's horizon (Fractal's 5 steps); needs `OPI_V2_TAGS=split`. The flow and ViT losses already skip the padded steps (`action_mask`) |
| `OPI_V2_ACTION_SCALE=symmetric` (default) or `range` | how the arm slots that are a movement are scaled: the deltas of the end-effector sources (Bridge too) and the relative targets of the two-arm sets and the tracked hands. `symmetric` maps −m … m to −1 … 1, m the larger of \|p01\| and \|p99\|, so "do not move" is 0 on every source. `range` maps p01 … p99, as before 26 December. Grippers, states and absolute targets are not touched. `stats.json` stays as it is. The choice is in the checkpoint and in the FAST tokenizer record: a change needs a refit ([V2.md](../02-base-vla/V2.md), section 2, "The action scale") |
| `OPI_V2_SO100_RELATIVE=1` (default) or `0` | the arm targets of the SO-100 family (the three community stores, ArmnetBench and its failures) as target minus the chunk's first state; the gripper stays absolute. On by default since 26 December. `0` gives absolute targets on each set's p01 … p99, as before. `OPI_V2_ACTION_SCALE=range` turns it off, and is refused beside `1` |
| `OPI_V2_SO100_SCALE=58,98.2,94.1,67.9,61.5` (default), other five numbers, or `symmetric` | how the relative targets are scaled. Five degrees (pan, lift, elbow, wrist, roll) count as 1 on every set, so the same number is the same motion everywhere and an arm that nobody recorded needs no statistics. `so100_scale.py` measures them on the packed stores; the default is `load_options.SO100_SCALE`. Sets counted in percent are converted (`v2_frames.SO100_DEGREES`), so the loader needs the calibration file. `symmetric` gives each set its own −m … m instead, from the train episodes left after the filters. `range` is refused. The choice is in the checkpoint, the FAST tokenizer record and the mix hash: a change needs a refit and a new run |
| `OPI_V2_HIDE_STITCHED_WRISTS=1` | off by default; the same as `train.py --hide-stitched-wrists`: a row of a two-arm store whose wrist views are only in an old stitched picture has no wrist view |
| `OPI_V2_STATE_DROPOUT=p` | in training draws the state is zeroed and its mask cleared with probability p (or `so100_v1=0.2,...` per source) |
| `OPI_V2_IDLE=1` | every robot source, wins and failures alike: samples whose chunk is near still and whose gripper does not change are not drawn |
| `OPI_V2_UNLABELLED=<0 to 1>` | the share of the rows drawn from episodes marked `has_subtasks` = false (`yam_abc`); 0 leaves them out, default 1 |
| `OPI_V2_MISTAKE_MIN_EPS=n` | `yam_abc_mistake` takes only tasks with at least n labelled episodes with a mistake and n without (default 5; 1 with `train.py --smoke`) |
| `OPI_V2_DROID_REASONING=1`, `OPI_V2_YAM_REASONING=1`, `OPI_V2_SO100_V3_REASONING=1`, `OPI_V2_FRACTAL_REASONING=1` | DROID, `yam_abc`, `so100_v3`, Fractal (each once labels of its count, `reason_ends.ASKS`; none do now): gives reasoning again, with the shares from before (default: none, `reason_ends.NO_REASONING`). DROID also takes `pick`: its pick-and-place tasks alone (`reason_articulated.py`), from the labels of `sensors15`; also read by `reason_more.py` and `reason_modal.py` |
| `OPI_V2_AGIBOT_STATIC_WEIGHT=x` | how often a row of an AgiBot episode in which one arm is not used is drawn, against a row of an episode that uses both arms (default 1: alike; 0.05 to 1). **Unset for the launch**, see below. Under 0.5 the loader prints a warning |
| `OPI_V2_TASK_TEMP=t`, `OPI_V2_TASK_MAX_RATIO=r` | a task's share of its source's draws goes with its rows to the power t (default 1: every row alike; 0: every task alike), no row drawn more than r times (default 3) as often as the source's average. A task is the top-level instruction. One number is for `yam_abc`, `fineart`, `fractal` and `bc_z`; `fractal=0.7,bc_z=0.5` names the sources; a source whose failures are a store of their own (`droid`) is refused |
| `OPI_V2_ROW_PASSES=n` | with either of these: neither raises an episode's rows above n expected plain draws each over the launch run (default 10; 0: no limit) |
| `OPI_V2_SO100_SETS=ivy` | the per-set text check of `so100_v1` and `so100_v2`: 26 sets with a wrong text and 10 unclear ones leave, 48 with a loose text get half the draws per row, and the sets whose default text ("grasp a lego block and put it in the bin") fits the video are no longer dropped for it (`label_template`). In `so100_v3` (checked with Qwen 3.5 397B, then corrected by eye) 14 wrong sets and 3 whose scene camera sits on the gripper leave, and 79 loose ones get half. With `off` the loader prints a warning |
| `OPI_V2_PARAPHRASES=off` or `<json>` | the Google instructions' paraphrases (default: `paraphrase/google_paraphrases.json`, in 30% of Fractal's and BC-Z's training draws; a missing file or instruction keeps the original); the value task and typical time follow the original |
| `OPI_V2_VIDEO_SECONDS=1,2`, `OPI_V2_VIDEO_PAST_END=drop`, `OPI_V2_FUTURE_IMAGES=1` | video targets in seconds (default 0.8, 1.6 since 24 December; 1, 2 before), no video on a sample whose target falls past the episode's end (Bridge and, with `--video-all 1`, every source), and the target frames themselves |

**Draw weights** (the last three rows of the table, off by default, 26 December). They change how often the rows of a source are drawn in training, never which rows there are: every episode, and so every subtask text, stays in the draws, every source keeps its share, and a TD pair is always two rows of one episode, which have one weight. An episode with reasoning labels is never raised, since its view repeats it already. Wrong-instruction negatives take their texts as often as the true draws show them. Validation draws every row alike. The weights are part of the mix's hash in the checkpoint, so a resume with other ones stops, and of the mix cache's name. The checkpoint also keeps the values, and the message names both sides. The start-up lines `v2 draw weights (train)` say what they did. Tasks are counted in rows, not episodes, because draws are per row: YAM ABC's most frequent task is 5% of its episodes but 0.6% of its hours, so `OPI_V2_TASK_TEMP` hardly changes that source.

*When an arm counts as used* (`V2Frames.arm_parts`; from the measured poses in memory, about 2 s at the start). One of three is enough:

- **It goes somewhere.** The box around the hand's places in the clip is at least 12 cm from corner to corner, or the hand turns at least 60 degrees from its first pose (the middle one of the first three). Speed does not matter, so a slow lift counts. An idle hand that drifts, draws back a little or leans with the body does not, and one bad reading is left out.
- **Its jaw moves.** The jaw is over 25 points of 100 away from where it mostly is, for 1.2 s without a break. Bad readings here and there do not count.
- **It holds something.** The jaw (0 = closed, 100 = open) is not open for at least half of the clip, whether the hand moves or not. AgiBot's clips are single steps of a longer job, so the grasp is often in the clip before: one hand holds the bottle still while the other unscrews its cap.

"Not open" is 20 points under this robot's own open reading, for each arm by itself: the middle of the clips' largest readings, of those above 50. So a robot type whose open jaw reads 80 gets 60 as its line, not 80. The store has one robot type (`agibot_g1`) and does not say which machine made a clip, so machines that differ share one line; the histogram below would show them as a second peak.

The clip's length does not matter. The start-up line says how many clips use both arms (also for the short, middle and long third of the clips) and how many only by a jaw that is not open. It counts the jaws of all still arms in tens from closed to open; a peak just under the open line would mean that the line is wrong. It also names up to 40 clips to look at, ten of each kind: one arm nearest the line, both arms nearest the line, any one-arm ones, and both arms only by a jaw that is not open. Each comes with the arm that decides, its best rule, its score (used from 1) and its jaw: `71623 (L hold 1.94, 5)`. Equal scores are in no order, the same at every start, and different tasks and scores come first.

*Checked on the real AgiBot store (27 December).* One reader looked at the head and wrist pictures of 190 clips.

- **A still hand with a jaw that is not open holds something.** 45 of 45 did, 24 of them with the jaw closed all the way; none was an empty, parked hand. An earlier rule called these arms unused, which was wrong for 27,585 episodes (20.6%). AgiBot parks its idle hands open: the still arms' jaws are mostly near closed or fully open, with almost none from 80 to 90.
- **An open hand that covers 4 to 12 cm or turns 20 to 60 degrees is idle.** 37 of 39 were, and the other two have a jaw reading that is stuck. So the lines are 12 cm and 60 degrees. The 1.2 s for the jaw rests on 3 clips only.
- **How right the rule is.** 40 of 40 clips drawn at random, and 49 of the 50 entries picked at the edges. The lines were chosen partly on these clips, so expect a little less on others.

*The launch leaves `OPI_V2_AGIBOT_STATIC_WEIGHT` unset.* With the holding arms counted, 36.2% of AgiBot's 133,754 training episodes use both arms, and they are 41.3% of its draws without any weight. So there is little to repair, and no weight has been tested in training. If one is ever tried, use 0.5, not 0.25:

| Weight | Share of AgiBot's draws from episodes that use both arms |
|---|---|
| unset (1.0) | 41.3% |
| 0.5 | 58.5% |
| 0.25 | 73.8% |

*Some jaw readings are stuck at 100* while the pictures show the jaw closed on something. The clips were found by eye, so their number is an estimate: about 220 episodes (0.16%) have an instruction to grasp, pick up, pass, grab or take and never show a jaw under 80. Their gripper states and targets are wrong too. The loader does nothing about it.

*What the limit on passes promises.* It holds for the expected number of plain draws of an episode's rows over the planned run (`v2_frames.REASON_RUN`: 750,000 steps of 256, main phase and cool-down together; a resume does not start it again). It is not a count per row: chance, TD partners and whole slots put single rows a little above it. A source whose average row is above the limit already is not lowered. Reasoning draws are not in it; labelled episodes are held at the average instead. `train.py` prints the passes for its own `--steps` and warns above the limit. `--turn-boost` multiplies rows after the limit, so a run that only the boost takes past it stops. `--fi-draw uniform` is refused with draw weights: it pairs rows across episodes and would undo them (`snap`, the default, stays inside the episode).

*On Modal* set them in `LOADER` of `stages/02-base-vla/modal/v2_gates.py`, then make the mix cache again, and deploy again what is deployed. A job never sees the shell's variables, so a command whose job reads the loader's options (the launch, the mix cache, FAST, ...) stops when any `OPI_V2_` loader option is set in the shell and `LOADER` does not say the same (all but `OPI_V2_MIX_CACHE`, which each job sets itself). `halt` and `status` of `v2_train.py` never stop for it; `status` prints a warning.

*FAST needs no refit.* The refit fits on 200,000 chunks a robot, every row alike, and the weights change only how often the same chunks are drawn, not the action scales or which rows there are; every number a chunk can hold has a code. The code lengths may differ a little from the refit's report. (`OPI_V2_UNLABELLED=0` does ask for one: it takes rows out.)

In a run with video, train.py's `--video-all 1` (on under `--recipe v2`) makes every source here carry its video targets as frames (`video_frames`: the current frame and the targets, with the crop and jitter of the model's picture), which the model side encodes with the frozen Wan VAE on each GPU in the step (stages/02-base-vla/V2.md, section 5c); Bridge comes as frames too, and with `--video-augment 0` (before 25 December) the frames are the stored ones and Bridge keeps its latent cache. `--video-all 0` gives the earlier zeros with `has_video` False.

**The launch sets four of these**: `OPI_V2_TAGS=split` and `OPI_V2_FAST_STEPS=valid` (25 December), so that Fractal's FAST codes stop at its 5 real steps, and `OPI_V2_ACTION_SCALE=symmetric` with `OPI_V2_SO100_RELATIVE=1` (26 December; the defaults, written out). `OPI_V2_SO100_SCALE` stays unset: its default is the launch's. They are the same in the refit, the run and `modal/v2_gates.py`.

The order on the box: the quality lists (above), `smoke_fixes.py`, `fast_refit.py` once with the same variables as the run, then train with `--fast-dir`.

### Launch checklist (on the training machine)

Steps 2 to 5 were done on 24 December on the full stores, and their files can be copied from the Modal volume ([modal/V2_GATES.md](../02-base-vla/modal/V2_GATES.md): results, hours and paths). Do them again only if a store or a loader option changes.

1. Copy the packed stores to `$OPI_DATA/datasets/v2`, the two-arm ones with `wrist_left/`, `wrist_right/` and `meta/wrist_pair.json` ("Two wrist cameras" below; the old `wrist/` of these stores is not needed then). `robocolosseum_yam` needs `yam_molmoact` beside it, whose statistics it borrows. The tracked-hands stores (`human1m_real`, `human1m_studio`, `egodex` with its `pose/` folder) and the two below are on the Modal volume only, since they are not public and the private Hugging Face space is near its cap: pull `human1m_real` and `human1m_studio` (260 GB) from `open-pi-data/v2-gates/datasets/v2`, `egodex` (34 GB) from `open-pi-data/datasets/v2/egodex`, `agibot` (about 275 GB) from `open-pi-data/derived/bimanual/agibot/stage` and `epic_kitchens` (25 GB) from `open-pi-data/datasets/v2/epic_kitchens`. Also copy `derived/grounding` (RefSpatial's 2D part, 12.9 GB, for the image-text mix) from the Modal volume to the same path under `$OPI_DATA`, and the ViT head's instruction embeddings: `meta/text_siglip2_base.npy` and `.parquet` of Bridge and of every store, the tracked hands included (`text_embed.py` makes them; [modal/v2_text_embed.py](../02-base-vla/modal/v2_text_embed.py) did on the full stores). `train.py` stops without them. Run `text_embed.py` again when an instruction or a paraphrase changes.
2. Make the calibration file with `so100_calib.py` (the command above) once all three SO-100 stores are there, then run `filter_v2.py --sources so100_v1,so100_v2,so100_v3`. The `so100_calib.json` and `filter/so100_v3.csv` in the public `open-pi-v2-so100-v3` repository are from before 26 Dec and are refused. ArmnetBench needs no file.
3. Run `filter_v2.py` again with this code for every other source, then `smoke_fixes.py`. Lists made before the two-arm spike rule ("Two arms" above) are out of date for the two-arm sources: they throw out good fast motions.
4. Refit FAST (`fast_refit.py`) with every source of the final mix there, `yam_abc`, `yam_molmoact`, `fineart`, `agibot` and the tracked hands included. The exact command is in [V2.md](../02-base-vla/V2.md), section 2. `train.py` refuses the earlier fits: `v2-scale10-v1024-hands` and `v2-scale10-v1024` do not say what they were fitted on, and `v2-scale10-v1024-split-clip2` was fitted under the `range` action scale and absolute SO-100 targets. Chunks of more than 48 codes are left out of the FAST loss, so check that their share stays small for every robot. A tokenizer fitted before a source joined, or before ArmnetBench's shoulder_lift was turned over, is out of date.
5. Make every source's latent statistics (`source_latent_stats.py`): `train.py` stops when a store's `meta/latent_stats.json` is missing, and most stores on the Hub do not have it.
6. Decide on `yam_abc`'s unlabelled episodes: 369 of its 899 hours have no mistake labels, so their mistakes are trained on. They are used by default; `OPI_V2_UNLABELLED=0` drops them.
7. Start `train.py` with `--v2-data v2_frames:source`, `--fast-dir`, `--reasoning-parquet` and `--wrist 1`. [V2.md](../02-base-vla/V2.md), section 6b, has the whole command. The launch guard prints each source's real share and stops if a source or its reasoning labels are missing, or if a source or group is too far up. Also pass `--eval-ema-device model` (the evaluation EMA on the GPUs: 0.02 s an update instead of 32 s, about 30% more steps), set `OPI_V2_MIX_CACHE=<folder>` so the mix is built once and loaded in seconds by every process (`mix_cache.py`), and keep the stores on a local disk: from a network volume the loader gives a third of what 8 GPUs need ([modal/V2_PREFLIGHT.md](../02-base-vla/modal/V2_PREFLIGHT.md)).

After training: turn AgiBot predictions back into poses with `convert.absolute_target`, never by adding angles.

## Tier-1 sets

Added on 23 December (`tier1.py`, `roboarena.py`; licences in `sources.py`, read that day, all allowing training and redistribution with credit, so `hf_backup.py` backs the stores up in public repositories `open-pi-v2-<name>`). Each packs with `fetch_v2.sh --pack <name>` like the others, then `stats_v2.py` and `filter_v2.py --sources <name>`.

- **MolmoAct** (`molmoact_household` 15 Hz, `molmoact_tabletop` 20 Hz): a single Franka. Its `action.del_ee_action` is exactly the next state minus this one and `abs_ee_action` equals the state, so the action is the measured pose's change over the model step (as DROID's), angles wrapped into (−π, π] (M1). The gripper (0 = open) is turned over. Instructions: the operator's task merged by `tier1.SAME_TASK` and `SAME_VERB` (M2), and Ai2's per-episode annotation as a second phrasing when it is a usable sentence of at most 30 words.
- **FMB** (`fmb`, 10 Hz): only the clips labelled "Pick up the X object." are packed: they run grasp, regrasp and insert to the end (checked by eye on four of them); the clips labelled "Insert the X object." start with the object in the gripper and are left out (F1; their length, median 4 s, only confirms it, and the plan's report counts the clips whose length argues against their label). Each becomes "pick up the X object and insert it into the board" (F2). IPEC's state slots named roll, pitch, yaw, pad hold the TCP quaternion; the stored action is a clipped teleoperation velocity, so the action is again the measured pose's change.
- **Stanford Hydra** (`hydra`, 10 Hz): every episode; the commanded deltas run 2 to 3 times the reached ones, so the measured pose's change; the gripper state is the jaw width (0.08 m open). The typo "palce" is fixed (`tier1.TYPOS`).
- **ArmnetBench** (SO-101, 20 Hz, the newer calibration, which counts from the middle of each joint's range): `armnetbench` holds the episodes human evaluators judged `successful` (teleoperation and policy successes), `armnetbench_fail` the `failure` ones, value only, scaled with `armnetbench`'s statistics and ranked with it. The 52 `suboptimal` episodes are in neither. Both carry `policy_type` and `success_class` in the episode table. Successes were end-trimmed by the source at the moment of success, failures run to the time limit; the idle trims of `filter_v2.py` treat both alike. **Its shoulder_lift counts the other way, and the loader turns it over** (`Source.turn`, always on; `so100_calib.py`'s file covers the community sets only). The same check on every packed row: the lift and elbow correlation is −0.91 over the 62,909 rows of the wins and −0.89 over the 214,074 of the failures, no episode of the 2,447 is above +0.5, and the community sets' reference sign is +. The turn comes after scaling, which gives exactly the numbers of statistics computed after the turn, so the stores and `stats.json` stay as packed (`test_armnet_turn`). Its reasoning texts name the raw direction ("shoulder lift plus"), so `ReasonView` turns those words over too; 111 mentions of a bare "shoulder plus" or "minus" do not say which joint they mean and stay.
- **RoboArena** (`roboarena_fail`, DROID's platform at 15 Hz): rollouts the evaluator scored `binary_success` 0, value only, with droid's statistics and ranked with droid, like `droid_fail`. The left exterior camera, else the right (per episode in the table). The episode table keeps the policy name, partial success, preference and duration. Its instructions are typed by the evaluator, unlike DROID's crowdsourced ones (the D2 concern), and every one is a policy rollout while every DROID success is teleoperated: check `auroc` with and without it before it trains V for real.
- **SO-100/101 relabels** (`relabel_so100.py`): Ai2's per-episode instructions replace the community sets' own wherever a set's annotation lists exactly its episodes and the relabel is usable; the original stays as a second phrasing when it is usable too, and in `instruction_orig`. Run `filter_v2.py` on `so100_v1` and `so100_v2` again afterwards: the `label_*` drops shrink.

New sources get no draws until the mix names them (`OPI_V2_MIX`, or `MIX_GROUPS` in `v2_frames.py`).

## Human video

Human video is 15% of the mix. 12 points come with tracked hands (`human1m_real` 6.5, `human1m_studio` 3.5, `egodex` 2): see "Tracked human hands" below. The other 3 are video alone, role `video_only` (`human_video.py`, `human_segments.py`): `epic_kitchens` (EPIC-KITCHENS-100, only about 62 h) 2 and `holoassist` 1. These two train the video loss, with the instruction as text context, and nothing else. A sample has zero state and actions, every mask of them False, no FAST codes, no value entry and no TD partner. No filter list, idle rule, normalisation, FAST refit or FrameSkip reads them. Their video targets are 0.6 and 1.2 s ahead (`sources.HUMAN_SECONDS`; the robots keep `OPI_V2_VIDEO_SECONDS`), since hands move faster than robots, and only rows whose targets lie inside the clip are drawn. They need `--video-all 1` and `--pad-mask 1` (both on under `--recipe v2`): without the second the video tokens would read the empty action chunk, so `build_mix` leaves them out and says so. Clips are packed like every store: 5 Hz, 256 x 256, JPEG quality 90. They have latent statistics of their own like every other source (`source_latent_stats.py`).

**`egodex` and `epic_kitchens` are never uploaded or passed on**, packed or raw (`redistribute=False`; `hf_backup.py` leaves them out). `holoassist` is public.

- **`egodex`** (EgoDex, Apple, CC BY-NC-ND 4.0; packed 24 December). Head-worn camera, tabletop tasks in one kind of booth. The archives hold about 836 hours in 118 task folders. We took every folder, clips of 2 to 60 s, at most 1.27 h per folder and 8 h of `basic_pick_place`, the one with the most objects. The files are read out of Apple's archives by ranged requests, so nothing is stored in between. `test.zip` is not in it.
  - *The store*: 63,653 clips, 149.3 h, 2,686,803 frames, 33.9 GB, 118 tasks. 1,030 picked clips were shorter than 2 s once decoded, and 8 failed to download.
  - *Known wrong text*: 793 clips (1.8 h) are left out at load time (`sources.HUMAN_BAD_TEXT`). 487 say "description unavailable". In the other 306 the source's text names another task than the video shows (toy tools filed under `dry_hands` and `insert_remove_airpods`): 40 of 40 looked at were wrong, and 16 of 16 with the folders' other wordings were right. What the loader serves: 147.5 h (144.5 train, 2.9 val), 2,788 train instructions.
  - *Label noise left*: on a sheet of 40 random samples 3 texts were plainly wrong, 2 of them of the kind now left out. Expect a few per cent.
- **`epic_kitchens`** (EPIC-KITCHENS-100, CC BY-NC 4.0; packed 24 December). People cooking and cleaning in their own kitchens, head-worn camera, nothing staged. A clip is one labelled action from its start to its end, at least 2 s long (`human_segments.py`). We take every action of 1.2 to 60 s in the train and validation splits, except the verb classes with nothing to see in the hands (look, wait, walk, hold, eat and so on). The instruction is the annotators' narration ("put down plate").
  - *The store*: 48,997 clips, 62.6 h (61.3 train, 1.3 val), 1,126,650 frames, 25.1 GB, 34 people, 633 recordings, about 14,000 instructions. Actions overlap: the clips cover about 56 h of recording. 100 h, the figure usually given for the dataset, is the length of its raw videos.
  - *Checks*: every video matched its published MD5. 11 clips sit on damaged stretches of three shards' videos and are left out. On a sheet of 40 random samples the texts fit; a few pictures are blurred by a turning head or dark. 18 frames are blank (pixel spread under 2).
- **`holoassist`** (HoloAssist, Microsoft and ETH Zurich, CDLA-Permissive-2.0; packed 24 December). People assembling furniture and setting up printers, cameras, coffee machines and computers, filmed from a mixed-reality headset. A clip is one fine-grained action, cut the same way; the actions inspect, stand, point, validate, hold, approach and touch, and those marked "hand not visible", are left out. Each pair of verb and noun gives at most 1.33 h, which trims the endless screwing. The instruction is put together from the labels: "insert the third hex socket screw with the right hand".
  - *The store*: 69,971 clips, 68.0 h (66.7 train, 1.3 val), 1,223,765 frames, 24.0 GB, 20 tasks, 1,673 recordings, 4,819 instructions; about 63 h of recording. 85 labelled recordings are not in the project's video archive.
  - *Checks*: no clip failed, no frame is blank. On two sheets of 40 random samples the hands or the object were in view in nearly every one, and the texts fit.
  - In both sources all clips of a recording go to one split. An action under 2 s is stretched to 2 s, so its last moments can show the start of the next action.
- **`ssv2`** (Something-Something v2, Qualcomm). **Not used, never packed** (decided 24 December): its licence (28 July 2022) allows internal non-profit research only, forbids public weights and combining the data with other data. `sources.py` marks it `disabled`, so `build_mix` never loads it. The packer and its test on made-up clips stay for the record. Its command was:

  ```
  uv run stages/06-v2-data/human_video.py ssv2 --videos <folder of webm> --labels <train.json> --out $OPI_DATA/datasets/v2 --workers 8
  ```

  39 of the 174 templates are left out: pretending, failing or trying, showing something to the camera, and camera motion.

`human_modal.py` holds the commands that made the three stores (plan, shards, finish, latents) and uploads `holoassist`.

## Faults of single episodes

On 26 December every episode of the two-arm sets and of the YAM value pairs was checked against its own numbers, and the ones that stood out were looked at. `episode_fixes.py` puts the faults right as the loader reads a store; the stores do not change. `episode_fixes.csv` names the episodes by their number in the source dataset and by their instruction, so it holds after a new packing.

| Source | Fault | Episodes | What the loader does |
|---|---|---|---|
| `fineart` | the main video slides away from the arm, 0.6 to 3 s by the end | 52 (5.1 h) | leaves them out |
| `fineart` | the same recording twice; three times one copy was in training and one in validation | 70 (2.8 h) | leaves them out and keeps one copy; none where the copies name different tasks |
| `fineart` | left and right wrist camera swapped | 36 (1.6 h) | swaps the two views back |
| `fineart`, `yam_abc`, `yam_molmoact` | the task names another job | 1, 1, 12 | leaves them out |
| `yam_abc` | the arm does not follow its commands: more than 45 degrees off for 1.6 s or longer | 198 (0.4 h of rows) | does not draw those rows |
| `yam_abc` | segments labelled "trim" (people reach in) | 29 | does not draw those rows |
| `agibot` | "left arm" in task 508, where the right arm does the work | 477 | "left arm" becomes "right arm" |
| `agibot` | another wrong arm | 30 | leaves them out |
| `agibot` | "grasp the left arm with the red bag" | 540 | "grasp the red bag with the left arm" |
| `agibot` | no object in the text: "grasp the left arm with the left hand", "pick up a var:g1qv..." | 249 | leaves them out |
| `robocolosseum_yam` | a success in which nothing happens | 2 | leaves them out, each with its partner |
| `human1m_real`, `human1m_studio` | no step text shares a word with the task | 310, 776 | serves the task without the steps |

The packers keep the swapped cameras as the source has them, because a new wrist packing is held against the old pictures. Only the loader swaps them.

The new AgiBot texts need their embeddings: run `text_embed.py` on `agibot` again, or `train.py` stops.

## Tracked human hands

Role `human_pose`: `human1m_real`, `human1m_studio` and `egodex`. They give 21 keypoints per hand and the head camera's pose, so they train the action losses (flow, FAST, ViT head) as well as the video loss. No value entry, no TD pair, no FrameSkip. What the model sees is in [V2.md](../02-base-vla/V2.md), section 5c; the geometry is in `hand_pose.py`.

**The slice** of NVIDIA's Human-1M open release (CC BY 4.0). An episode gives one window of 60 to 90 s, the part where the hands are seen most, so the hours come from many people and places.

| Store | What it is | Hours | Windows | People | Scenes | Windows with real step texts | Left / right / both hands tracked |
|---|---|---|---|---|---|---|---|
| `human1m_real` | real workplaces and homes, one head camera | 350.0 | 19,809 | 2,087 | 611 | 39.5% | 93.8 / 94.4 / 89.7% |
| `human1m_studio` | a studio, stereo head camera (left eye used) and two wrist cameras | 200.0 | 12,211 | 892 | 8,332 scene ids, one studio | 100% | 99.5 / 99.5 / 99.5% |

Caps: 2 h a person, 2 h a scene and half an hour a task text for the real part; 3 h a person and half an hour a task text for the studio. The two other vendors and the studio's one-eyed episodes are not used: one vendor's tracks jitter by 10 to 15 mm.

**What the converter guards against** (`human1m.py`, `hand_pose.py`):

1. Pictures are found by `frame_index / 30`. The studio's `timestamp` column drifts from the video.
2. A hand of all zeros is out even where the mask says it is there, and so is one of the wrong size, behind the camera or out of reach. The source's confidence is not read.
3. The palm's frame is built from keypoints 0, 5, 9 and 17. The sources' wrist rotations have different axes.
4. Gaps of up to 0.2 s are filled if the wrist crossed them slower than 2 m/s, poses are smoothed over about 0.05 s, and stretches under 0.4 s are dropped. Rows are 5 Hz, in a world with z up, with the head's pose.
5. The real part's pictures are resized from 1280 to 960 wide first: they are 4:3 pictures stored as 16:9.
6. Step texts count only when an episode has at least two that differ from its task text. The release's own flag for them is not reliable.
7. EgoDex goes through the same steps, from the `transforms` in its annotation files.

Task texts are rewritten as orders ("The worker picks up a cup" to "pick up a cup"). Windows whose text cannot be rewritten are left out.

**Checks (24 December).** All 247 shards packed with no failed window. The training targets drawn back onto the pictures sit on the wrists in all three sources; EgoDex's own tracking is a few centimetres off in some clips. FAST passes on every hand tag (worst error 0.112, limit 0.15). `train.py --smoke` with the launch recipe and every store runs through with its guards on. Known text noise: the second verb of a list sometimes keeps its s ("pick up the pieces and fits them"). About 5.5% of the hand poses have a pitch over 75°, where roll and yaw of the *state* are ill-defined; the relative targets are not affected.

**Files.** `pose/shard-XXXX.parquet` beside `data/` has a row per row of `data/`: both wrists and the head in the world, and whether each hand is there. `data/` holds zeros. EgoDex was packed before its poses, so its `pose/` folder also holds the `info.json` and `stats.json` that go with them. The three sources share one set of statistics (`stats_v2.human_pose_stats`): change one and it must be made again.

**Copies.** The release's bucket still changes. The windows we use are kept as cut (not re-encoded) in `raw/v2/human1m/copies` on the packing volume, each with its file's path, size and hash in the bucket and its own SHA-256.

```
modal run --detach stages/06-v2-data/human1m_modal.py::index                          # read every episode's poses and texts, pick windows
modal run --detach stages/06-v2-data/human1m_modal.py::plan --source human1m_real --hours 350 --collector-cap 2 --scene-cap 2 --task-cap 0.5 --steps-share 0.5
modal run --detach stages/06-v2-data/human1m_modal.py::plan --source human1m_studio --hours 200 --collector-cap 3 --scene-cap 1000 --task-cap 0.5 --steps-share 1
modal run --detach stages/06-v2-data/human1m_modal.py::shards --source <store>        # copy, decode, pack
modal run --detach stages/06-v2-data/human1m_modal.py::egodex_poses                   # EgoDex's pose/ folder
modal run stages/06-v2-data/human1m_modal.py::finish --source <store or egodex>
modal run stages/06-v2-data/human1m_modal.py::stats                                   # the shared statistics, last
modal run stages/06-v2-data/human1m_modal.py::overlays --source <store> --out <png>   # the training targets drawn on the pictures
```

## Paired rollouts

`robocolosseum_franka`, `robocolosseum_yam` and `roboarena_paired` hold one win and one failure of the same scene, for the value expert only ([the note](../../docs/pilots/2026-12-24-paired-rollouts.md): numbers, pairing, shortcuts, checks). Each is a balance domain of its own at 50/50. `paired_modal.py` packs them on CPU containers; `fetch_v2.sh` and `pack_v2.py` do not. Copy the finished stores from `open-pi-v2-robocolosseum` and `open-pi-v2-roboarena-paired`, then run `filter_v2.py --sources robocolosseum_franka,robocolosseum_yam,roboarena_paired` like for every store. The YAM store has 14 slots ("Two arms" above) and borrows `yam_molmoact`'s statistics, so copy that store first.

## More SO-100/101 owners

`so100_v4` holds SO-100 and SO-101 sets of owners that none of `so100_v1` to `_v3` has, each straight from its own repository at a fixed revision, at most 40 episodes of each. `so101_sim` holds our own simulated demonstrations. **Neither joins a run by being there:** name it in `OPI_V2_SOURCES`, or give it a share in `OPI_V2_MIX`. A run that names neither keeps its mix; its mix cache may be rebuilt once, since folders no longer count in the cache's name. The mix check at the start holds a run with `so100_v4` against `v2_frames.MIX_WITH_V4` (`so100_v2` 1.09%, `so100_v3` 2.95%, `so100_v4` 4.40%, the rest as in `DEFAULT_MIX`) and refuses a share more than 1.5 times too high or too low, and a missing store. `so101_sim` has no approved share and needs `--allow-mix-drift`. Six sets of `so100_v4` are left out by hand, two of them because their gripper counts the other way (`so100_ivy_sets.csv`, `OPI_V2_SO100_SETS=ivy`).

The candidate file has one row per set (`set`, `revision`, `robot`, `codebase`, `fps`, `episodes`, `cameras`, `licence`, `role`). Only the role `train` is packed; `holdout` (or `heldout_test`) marks owners kept for the test. Those owners and the 30 of the unseen-arm test (`sources.UNSEEN_OWNERS`) are left out whatever the file says. `build_manifest.py --candidates <csv>` prints what the file holds. LeRobot v2.0, v2.1 and v3.0 are read, and the robot type `so_follower`, whose tag is `so101` if the set's name says so and `so100` if not.

```
P="uv run stages/06-v2-data/so100_v4_pack.py --candidates so100_v4_candidates.csv --out-root <work folder>"
$P --fingerprints --stores <datasets/v2>       # once, first: the test owners' recordings, and those of the SO-100 stores already packed
$P --pilot 20 --delete-raw                     # 20 sets of 20 owners
$P --sheet 60                                  # contact_sheet.jpg and the lists; look at the sheet before going on
$P --shard-idx <i> --num-shards <N> --delete-raw
$P --merge --store <datasets/v2>/so100_v4
```

A set is left out at the first check it fails, and `status/<number>.json` says why:

- **Text.** Every episode has its own instruction. In a v3.0 set many episodes share one file, so the first row of a file does not speak for the others.
- **Units.** A set in degrees that never goes past 100 looks like one in percent, and would be scaled up to 1.8 times wrong (the wrist roll). The servo tells them apart: it moves in steps of 360 / 4096 or 360 / 4095 degrees on every joint, and in percent every joint has a step of its own. Rounded, filtered or simulated states have no such steps; those sets are `unsure` and left out. The verdicts on `so100_v1` to `_v3` stay as they were.
- **Copies.** An episode that shares half or more of its rounded states with a recording of a test owner takes its whole set out; one that we have already goes alone. The same recording in other units, or smoothed, is not found. `filter_v2.py` looks again, with the index that the merge puts in `meta/test_fingerprints.npz`, and stops without it.
- **Cameras.** While the arm moves, the picture of a camera in the room stands still (about 0.8 of it) and that of one on the gripper does not (about 0.3). A set whose cameras are swapped, alike, or both in the room is left out.

After the merge: `export OPI_SO100_V4_DIR=<work folder>/lists`, then `text_embed.py --sources so100_v4`, `so100_calib.py` and `filter_v2.py` over all SO-100 stores. An old FAST tokenizer that was fitted with an SO-100 store under the same scale serves both new sources without a refit. `--so100-owner-power` counts the owners of `so100_v4` too.

`so101_sim` is packed from a LeRobot v2.1 folder at 5 fps (`<raw>/so101_sim`, cameras `observation.images.front` and `.wrist`; `tools/so100_eval/sim_gen.py` writes it) with `pack_v2.py`, `stats_v2.py` and `pack_wrist.py`, each with `--source so101_sim`. Its joints are always read as degrees, although they stay under 100 (`sources.SO100_IN_DEGREES`), and its shoulder_lift is turned over as on real arms of the newer calibration (`Source.turn`), so the calibration file needs no entry for it. Its samples train the actions and give no future pictures. A run that reads it is marked `sim_data`, with the source in `sim_sources`, is never published, and passes both on to runs that start from its weights.

## Wrist sidecars

`pack_wrist.py --source <name>` adds `wrist/shard-XXXX.tar` and `wrist/shard-XXXX.parquet` next to a store, one pair per data shard with the same number. The parquet has one row per row of `data/shard-XXXX.parquet`, in its order, keyed by its own `episode` and `row`: `wrist_offset` (int64, a byte offset into the tar), `wrist_size` (int32) and `wrist_std` (float32, the pixel spread of the 256 × 256 frame before JPEG, as `pixel_std`; under 5 counts as blank). A row without a wrist frame has offset −1, size 0 and std 0; no row is ever left out. The JPEGs are made exactly as the main frames (`pack_v2.encode_frames`: 256 × 256, quality 90, 4:4:4), and the loader joins them with `v2_frames.join_wrist` (branch v2-wrist). Cameras: MolmoAct `wrist`, FMB `image_wrist_1`, Hydra `wrist_image`, ArmnetBench `wrist`, RoboArena the wrist video, Taco Play `rgb_gripper` (84 × 84, so soft at 256), and the community sets only where `so100_wrist.csv` says `wrist`. DROID's sidecar is built elsewhere. Build reports go to `reports/wrist-shard-XXXX.json`, the coverage to `meta/wrist.json`, so `wrist/` holds only the tar and parquet files. `hf_backup.py` uploads a store's sidecar with the store, and Taco Play's and the community sets' alone (`v2-<name>-wrist`).

## Two wrist cameras

The two-arm stores (`sources.TWO_WRISTS`: `yam_abc`, `yam_molmoact`, `fineart`, `agibot`, `galaxea`, `habit`, `robocolosseum_yam`, `raiden_teleop`, `raiden_paired`, and the Human-1M studio) have one sidecar per camera, in the format of the section above (`wrist_pair.py`):

```
wrist_left/shard-XXXX.{parquet,tar}     the left arm's camera, 256 x 256, quality 90, 4:4:4
wrist_right/shard-XXXX.{parquet,tar}    the right arm's camera, the same
reports/wrist-pair-shard-XXXX.json      written last, after the pictures were confirmed: the shard is done
meta/wrist_pair.json                    written by the finish step, after every shard was checked
```

Each view is resized to 256 × 256 as the main frames are. Each camera has its own `wrist_std` and its own gaps: a dead or broken camera costs its own view, never the other arm's.

**The old stitched pictures.** Until 26 December `wrist/` held both views of these stores in one 256 × 256 picture, 128 columns each. The loader still reads it for a shard that has no pair: cut in two, each half stretched back to 256 × 256, and `train.py` refuses to start on it, with the stores and their share of all draws, unless `--allow-stitched-wrists` is given. `--hide-stitched-wrists` (or `OPI_V2_HIDE_STITCHED_WRISTS=1`; off by default) gives such a row no wrist view instead, and rows with a pair keep theirs. On real frames such a half keeps half of the horizontal gradient (50 to 58%), and a true 256 × 256 view all of it.

**Packing the pairs of a store that has the old pictures.** The data shards and main frames stay as they are; only the wrist videos are read again, with the plan the store was packed from, so rows and episodes match. A done shard is skipped. A shard is written under names ending in `.part` and gets its real names, and its mark, only after `wrist_pair.confirm` has passed, so a job killed at any point packs that shard again. `confirm` checks the shard against `data/` and holds six rows of **every episode, each side by itself**, against the stitched pictures. It stops the job when a side matches under 30 dB or matches the other side better, when the row before or after matches better (a shift in time), when a side lost views the old picture has, when more than 2% of a side's rows do not match, or when a camera shows nothing in the whole shard. On 24 real episodes of three stores all 288 views matched at 36.5 dB or better, the other side at 8 to 16. The numbers are in the job's log and the shard's report (`against_stitched`). Run each from the repo root with nohup and a log, never inside a timeout, and start with one shard:

```bash
modal run stages/06-v2-data/yam_modal.py::wrists --source yam_molmoact --last 0          # a trial: shard 0
modal run --detach stages/06-v2-data/yam_modal.py::wrists --source yam_molmoact          # then the rest, and meta/wrist_pair.json
modal run --detach stages/06-v2-data/yam_modal.py::wrists --source yam_abc
modal run --detach stages/06-v2-data/bimanual_modal.py::wrists --source fineart          # --only 0 for one shard
modal run --detach stages/06-v2-data/bimanual_modal.py::wrists --source agibot           # --only <task id> for one task
modal run --detach stages/06-v2-data/paired_modal.py::wrists --source robocolosseum_yam
modal run --detach stages/06-v2-data/human1m_modal.py::wrists --source human1m_studio    # from the clips on the volume
```

From the moment `meta/wrist_pair.json` is there, the loader takes a shard with a missing file as an error. Delete a store's `wrist/` only once it is there, after a look at the lowest match of any episode in it (`against_stitched`), and no run or cached mix still reads the old pictures. The pairs take about 1.7 times the space of the stitched pictures.

## Rules for the sets above

These rules were written before the converters; each is now in `tier1.py` or `roboarena.py`, with a test in `test_tier1.py` (D1 and D2 concern DROID's failures):

- **F1, FMB: insert-only clips.** Drop the 4 s clips that only insert. Decide which clips those are from the clip's own primitive or stage label, and use the length only to confirm it: a short pick is not an insert.
- **F2, FMB: multi-stage labels.** Rewrite a multi-stage label to "pick up X and insert it into the board", with X the object named in the episode's metadata. If there is no object name, leave the episode out instead of writing "the object".
- **M1, MolmoAct: roll wrap.** `action.del_ee_action` jumps by about 2π when roll crosses ±π. Wrap every angle delta into (−π, π]: `d = np.pi - (np.pi - d) % (2 * np.pi)`. `convert.wrap` gives [−π, π), which differs only at π itself. Test it with a roll that goes 3.1 → −3.1, which must give a delta of about +0.08, not −6.2.
- **M2, MolmoAct: duplicate instructions.** Merge strings that name the same task ("close the door" and "shut the door") with a small synonym map, applied after `common.normalise_instruction`. Map whole strings or verbs only ("shut" → "close"), never objects, and print every merge the map makes so it can be read once.
- **R1, RoboArena: personal data.** `evaluator_name` is an email address, and free-text feedback may hold names (docs/data.md, section 9.2). On arrival, keep only the instruction, binary and partial success, preference, duration and policy name. Strip every other metadata field, and test that no `@` survives in the packed metadata.
- **R2, RoboArena: pickles.** Never call plain `pickle.load` on a downloaded file. Use a `pickle.Unpickler` subclass whose `find_class` allows only builtin containers and scalars plus what numpy needs to rebuild arrays (`numpy.ndarray`, `numpy.dtype`, `numpy._core.multiarray._reconstruct` and `scalar`, and the `numpy.core` names on older pickles), and raises `pickle.UnpicklingError` for anything else. Test it with a pickle that names `os.system`.
- **D1, DROID failures with relabelled text.** If a relabeller (a VLM, say) ever names DROID's unlabelled failures, rewrite their matched DROID successes with the same relabeller, so V cannot tell them apart by wording. "Matched" means the same lab and scene, or the nearest by the GUI category and length. `pack_v2.load_task_map` enforces the first half today: it refuses any `droid_task_map` row whose kind is not one of `free`, `category`, `unusable` or `none`. A relabeller must therefore write its own kind (for example `vlm`), not `free`, and it needs a path that rewrites the successes before that refusal is lifted. A JSON task map has no kind and is read as the operator's own text, so do not use JSON for relabelled tasks.
- **D2, DROID's failures can be told from their text alone (measured 25 December).** The free-text failures that `droid_task_map.py` keeps are the operator's typed `current_task` ("pen in cup"). DROID's successes carry crowdsourced sentences instead. `droid_text_check.py` fits a classifier that sees only the text (TF-IDF, logistic regression; 73,081 wins and 3,074 failures after the filter):

  | Held out | AUROC |
  |---|---|
  | episodes, 5 folds | **0.994** |
  | texts never seen in the fit, 5 folds | 0.969 |
  | the stores' own validation episodes | 0.995 |
  | no classifier, the shorter text is the failure | 0.678 |

  Only 3% of the failures have a text that also occurs on a win, and one text ("do anything you like that takes multiple steps to complete") is 11% of them. V reads the instruction, so on DROID it can score near 1 without looking at the picture. `auroc_franka_droid` says nothing about V until this is fixed.

  **We tried the operator's own text on the successes too (25 December), and it is not enough.** We matched DROID's 59,740 public success records to the packed successes the way the failures were matched, and kept free text by the same rule (`droid_task_map.py ... --outcome success`, then `droid_text_check.py --win-tasks`). The bar was an AUROC of 0.65 on held-out episodes.

  | Packed successes after the filter | 73,081 |
  |---|---|
  | operator's free text | 6,131 (8.4%), two thirds of them from one lab |
  | only a menu category, such as "Move object into or out of container (ex: ...)" | 46,103 (63.1%) |
  | no public record that matches | 19,189 (26.3%) |
  | text that breaks the instruction rules | 1,658 (2.3%) |

  With the operator's text on both sides the AUROC falls from 0.994 to **0.755** on held-out episodes and to 0.598 on unseen texts. So the style is mostly gone, and what is left is the task: some tasks failed far more often than others.

  **Decision: `droid_fail` is at 0 in the mix.** Its 1.85% went to `soar`, `roboarena_paired` and `robocolosseum_franka` in proportion (stage 2's V2.md, section 5f). DROID's successes stay in the value loss with their crowdsourced text.

  *To use it later*: draw as many successes as failures of each text. 2,183 failures have a success with the same text to go with them. The text then says nothing about the outcome, by construction. It needs a second text column for V, its own rows in the instruction embeddings and negatives from the same texts. It also changes the mix, so a resume needs `--allow-resume-changes`.

  *Not recommended*: one relabeller for both (D1). It sees the clip, so it can describe the failure, and the check would have to be passed all the same.

**BC-Z** (corrected 25 December; it was thought to need nothing, since its deltas follow the state change). Two things were wrong. The slots named roll, pitch, yaw hold an axis-angle vector. And the stored deltas aim about a second ahead of the arm: two of them summed are 5.3 times as large as the arm's real step (rms, 120,107 rows). So the state's rotation is now turned into roll, pitch, yaw, and the action is the measured pose's change, as Hydra's (`convert.bc_z`). A store packed before needs `fix_bcz.py` once: it rewrites the numbers from the store's own poses, not the pictures, and makes `stats.json` again. Until then the loader refuses the store. Run `filter_v2.py --sources bc_z` after it.

## Tests

```
uv run stages/06-v2-data/sample_fetch.py --out <folder>                       # about 0.8 GB
OPI_V2_SAMPLE=<folder> uv run stages/06-v2-data/test_v2_data.py
uv run stages/06-v2-data/test_v2_fixes.py                                     # synthetic stores only
uv run stages/06-v2-data/test_human_video.py                                  # synthetic clips only
uv run stages/06-v2-data/test_human1m.py                                      # made-up hands and clips only
uv run stages/06-v2-data/test_bimanual.py                                     # FineART and AgiBot, made-up data
uv run stages/06-v2-data/test_step_texts.py                                   # steps that people wrote, made-up stores
uv run stages/06-v2-data/test_galaxea.py                                      # Galaxea and the R1 Lite, made-up data
uv run stages/06-v2-data/test_habit.py                                        # HABIT and the two FR3 arms, made-up data
uv run stages/06-v2-data/test_raiden.py                                       # TRI Raiden and store_manifest.py, made-up data
uv run stages/06-v2-data/test_episode_fixes.py                                # episode_fixes.py, made-up stores
uv run tests/test_so100_v4_data.py                                            # so100_v4 and so101_sim, from download to training, made-up sets
OPI_V2_SAMPLE=<folder> uv run stages/06-v2-data/bench_decode.py
OPI_V2_STORE=<packed store> uv run stages/06-v2-data/check_contract.py       # model code from branch v2 (OPI_V2_REF); needs torch and the cached tokenizer
```
