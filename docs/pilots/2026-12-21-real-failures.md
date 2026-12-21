# Pilot, 21 December 2026: real failures for the value expert (stage 5)

Our value expert learns how likely an episode is to succeed. Up to now, nearly all of its real-robot data were successes: Bridge's and the other v2 sources' demonstrations. Its failures came from the simulator's 10 practice tasks. That leaves an easy shortcut: "real camera means success, simulator means failure". V can learn it without ever looking at what the robot does. This pilot adds real failures from two robots, SOAR on the WidowX and DROID on the Franka. It also adds four guards to the model side so the shortcut stops paying, and checks the whole path on a handful of episodes. The code is in [stages/06-v2-data/](../../stages/06-v2-data/README.md) (data) and [stages/02-base-vla/v2.py](../../stages/02-base-vla/v2.py) (model side, [V2.md](../../stages/02-base-vla/V2.md), section 5b). Nothing here was downloaded in bulk: the numbers come from 2 SOAR shards, the first DROID data file of the laptop sample, and the HTTP sizes of the full releases. Estimates are marked [est].

## 1. Headline

- **SOAR:** we use the failure split of the RLDS release (99.0 GB, 1,024 shards, 20,562 episodes), not the NumPy zip. It packs to about 43 GB [est] and keeps about 54 GB of raw data on disk while packing. Every failure becomes value-only data.
- **DROID:** 16,794 of DROID's 95,658 episodes failed. Almost none of them carries an instruction: about 55 do. We recover the task the operator typed from DROID's raw metadata, which gives a usable free-text instruction for about 1 failure in 6. A vision-language model can label the rest later.
- **The rule:** failures train V, Q and low-quality policy steps only (a quality token q drawn in (0, 0.2]). They are never positive demonstrations at q = 1, and never shape the FAST tokenizer.
- **The guards:** balanced outcomes within each domain, wrong-instruction negatives, returns and advantages ranked per (source, task), and three anti-cheat checks at validation. All of them sit behind flags, and the old behaviour comes back bit for bit with `STAGE5_OLD`.
- **Pilot:** 9 DROID failures and 39 SOAR failures packed and passed the loader-to-model contract check. Both test suites pass, and so does the smoke run.

## 2. SOAR

SOAR (Zhou, Atreya, Lee, Walke, Mees and Levine, *Autonomous Improvement of Instruction Following Skills via Foundation Models*, CoRL 2024, arXiv 2407.20635) ran a WidowX 250 in Bridge-like scenes without resets. A VLM proposed tasks, a policy tried them, and a VLM judged success. The robot, the 5 Hz rate, the 256 × 256 camera `image_0` and the 7-number action match v1's Bridge.

**What we checked against the paper and the release:**

| Claim | What we found |
|---|---|
| WidowX, 5 Hz, 7-number action, 256 × 256 `image_0`, reset-free | correct |
| The VLM judge has precision 0.63 and recall 1.0 on success | correct (appendix D: 78.87% accuracy on 546 hand-checked episodes, precision 0.63, recall 1.0). So about a third of the "successes" are failures, while every failure the judge flags is a real one. |
| Filter the failures on `has_language == True` | the filter does nothing: the release's converter asserts an instruction on every episode, and all 40 pilot episodes have one |
| The RLDS failure split is about 99 GB | 99.02 GB in 1,024 shards of 84 to 118 MB, about 20 episodes each; 20,562 episodes (the paper says 20,564). The success split is 45.8 GB, 512 shards, 10,018 episodes. |
| The NumPy zip is about 25 GB | 27.2 GB (27,181,294,108 bytes). It holds MP4 videos (`trajectory.mp4`, `goals.mp4`, `combined.mp4`) and float64 arrays, with successes and failures mixed in one archive. |
| Episodes are 100 steps | no: 60 to 210 steps in the pilot, 102 on average |
| Licence | the code is MIT; the data has no stated licence, and there is no Hub card |
| The actions are Bridge's | not quite. SOAR stores the commanded end-effector deltas. v1's Bridge (Octo's `relabel_bridge_actions`) uses the reached change, the next state minus this one. On the pilot the two agree with a correlation of only 0.65 to 0.93 per slot, so we relabel SOAR the same way (`convert.bridge_relabel`). |

**RLDS or the zip.** In pixels the two are the same: the RLDS JPEGs are the MP4 frames saved again. The zip is smaller, and its failure folders alone come to about 7 GB. To reach them, though, we would need ranged reads of about 20,000 folders inside one archive, on a server that rate-limits bursts (we hit HTTP 429 on a few quick requests). The RLDS split gives the outcome by file name, 1,024 downloads that resume cleanly, and JPEGs ready to use. We picked RLDS. Every step also carries a 256 × 256 goal image we never read, so `soar.py fetch` compacts each shard as it lands. Compaction drops the goal images and unused fields and keeps 54% of the bytes (0.536 and 0.541 on the two pilot shards). The compacted shards pack to byte-identical stores.

**What we keep.** We keep every failure with an instruction. A failure whose state gripper is in other units is left out: one pilot episode reads 1 to 136 where the rest read 0 to 1. We drop the success split for now. `soar.SUCCESS_HOOK` is where a later re-judge of it plugs in, with a better judge sorting real successes into demonstrations and the rest into failures.

**Licence.** With no stated data licence, we record the attribution (`sources.SOAR_ATTRIBUTION`, also written into the store's `info.json`), mark the source `redistribute=False`, and keep it out of the HF backup, raw or packed. The earlier v2-data pilot left SOAR out for this reason. Using it to train weights we publish is a judgement call, and we flag it in section 7.

## 3. DROID's failures

DROID (`lerobot/droid_1.0.1`) marks each episode with `is_episode_successful`. Of 95,658 episodes, 78,864 succeeded and 16,794 failed. Its crowdsourced language covers the successes: in the sample's first data file, 172 of 173 failures have no instruction, and across the release only about 55 do. A value example with no instruction would teach V that "empty text = failure", so we need the task.

**Where the task is.** DROID's raw release keeps a `metadata_*.json` per episode with `current_task`, the task the operator typed or picked in the collection GUI. There are 15,156 such files for failures, 27 MB in all, read through the public GCS listing. The LeRobot copy has no file path. Its first-frame columns still match the raw metadata, though: the collector id equals the raw user id, the three camera extrinsics agree to 1e-5, and the raw `trajectory_length` is the LeRobot length plus one. `droid_task_map.py` matches on all three and keeps a match only when it is unique.

**What the tasks look like.** About 77% are GUI categories, such as "Move object into or out of container (ex: drawer, …)", and the rest are free text, such as "put pen in cup". A category is not an instruction. If categories reached the model only on failures, V would learn "category text = failure". So only free text that passes `sources.label_problem` becomes an instruction. The CSV marks the rest `category` or `unusable` for a VLM labeller, with the category as a hint. The CSV holds the episode index, the task and its kind, and no collector or lab ids.

| On the sample's first DROID data file (173 failures) | Episodes |
|---|---|
| matched to raw metadata | 154 (89%) |
| free text, kept | 30 (19% of matched) |
| GUI category, held for labelling | 114 (74%) |
| text that breaks the instruction rules | 10 (6%) |
| no raw metadata found | 19 (11%) |

Of the sample's 49 failures with video, 9 have a kept free-text task, and they packed.

## 4. The model side: four guards against shortcuts

These sit in `stages/02-base-vla/v2.py`. `train.py --stage 2b --recipe v2` turns them on by default (`STAGE5_V2`); `STAGE5_OLD` gives back v2's earlier behaviour, and a test checks it bit for bit against `origin/v2`.

1. **Outcomes balanced within each domain.** We track a running failure share per domain (real, sim) and weight each value example so that real value batches carry about 40% failures (`--value-fail-share`, 30 to 50%) and sim batches about 50% (`--value-sim-fail-share`). Weights average 1 per micro-batch. In the test, the real share came out at 0.383 and the sim share at 0.483.
2. **Wrong-instruction negatives.** On 15% of value examples (`--wrong-instruction`, at the same rate for real and sim), the instruction is swapped for another task's from the same source. The return target is the failure return. These examples carry no policy targets and push nothing into the advantage buffer.
3. **Returns and advantages per (source, task).** A return is −α · (time to go) / t_ref, minus a failure penalty at a failed end, where t_ref is the median success length of that task in that source (with 5 or more successes; otherwise the source's median). DROID's failures use DROID's successes. SOAR's store holds no successes, so its t_ref is the median length of its own episodes. The advantage buffer keeps one ranking per (source, task), so a hard task's episodes are compared with each other, not with an easy task's.
4. **Anti-cheat checks at validation:** AUROC of V for success against failure within the real domain and within sim (target above 0.8); the gap in V at t = 0 between real and sim (it should stay near 0: at the first frame nothing has happened yet); and the Spearman correlation of V with time on successes (V should rise). On the test's toy V, a V that cheats on the domain scores real AUROC 0.49 and a t = 0 gap of 0.60. An honest one scores 1.0 and −0.001.

On the data side, both failure sources borrow their sibling's statistics (`droid_fail` from `droid`, `soar_fail` from v1's Bridge), so V cannot tell failures by how their numbers are scaled. The loader warns if a failure store has its own statistics.

## 5. Pilot numbers

| | DROID failures | SOAR failures |
|---|---|---|
| Episodes packed | 9 (of the sample's 49 failures with video, those with a free-text task) | 39 (of 40 in 2 shards; 1 with an odd gripper left out) |
| Grid rows (frames) | 727 | 3,970 |
| Steps per episode | 81 on average | 60 to 210, 102 on average |
| JPEG bytes per frame | 21.1 KB | 21.0 KB |
| Packing time, 3 processes, laptop | 1.6 s | 1.7 s |
| Statistics | borrowed from `droid` | own on the laptop (no real Bridge statistics here); the borrowed path was tested on the smoke data |
| Contract check | key `franka/droid`, return −0.989, t_ref 16.7 s | key `widowx/soar`, return −0.800, t_ref 19.8 s |

The contract check (`check_contract.py` with the working tree's model code) collated 64 samples from Bridge, DROID and both failure stores. It found 29 of 32 pairs as TD partners and 10 wrong-instruction negatives out of 64 draws (setting 0.15). Every failure sample had value data, no FAST codes, no reasoning, and a low-q policy target. After the relabel, SOAR's own action range (1st to 99th percentile: about ±0.016 to ±0.05 for x, y, z, roll, pitch and ±0.1 for yaw) sits close to Bridge's.

## 6. Disk and time for the full pack (a later data job on the box)

| | SOAR failures | DROID failures, free text | DROID failures, all (after VLM labelling) |
|---|---|---|---|
| Download | 99.0 GB, 1,024 files | 27 MB of metadata, 15,156 files (DROID's videos are already there) | same |
| Raw on disk while packing | about 54 GB (compacted) | none of its own | none of its own |
| Episodes [est] | about 20,050 (97.5% kept) | about 2,850 (16,794 × 0.89 × 0.19) | about 15,000 to 16,800 |
| Grid rows [est] | about 2.0 M (102 per episode) | about 0.27 M (96 per episode, DROID's mean) | about 1.4 to 1.6 M |
| Packed [est] | about 43 GB | about 6 GB | about 31 to 35 GB |
| Peak extra disk [est] | about 100 GB (raw and packed together), 43 GB after `--delete-videos` | about 6 GB | about 35 GB |
| Time [est] | download 1 to 3 hours at 10 to 30 MB/s, plus waits on rate limits; packing about 15 to 30 minutes with 3 processes | metadata fetch about 30 minutes; packing about 10 minutes, from droid's videos | packing about 1 hour |

Both fit well within the 400 GB reserve. One thing matters for order: `droid_fail` packs from droid's raw videos, so it has to run before `--delete-videos` removes them. `fetch_v2.sh droid droid_fail --pack` does this, and `DROID_TASK_MAP` passes the CSV. The packing times come from the laptop's speed; DROID's long shared video files may decode more slowly on the box.

## 7. Open questions

- **SOAR has only one outcome.** With its success split dropped, every SOAR frame is a failure, so V could learn "SOAR's lab = failure" instead of watching the robot. The pooled real AUROC (`value_real_auroc`) rewards that shortcut, because it compares SOAR's failures with other datasets' successes. So we judge the value expert on `value_auroc_franka_droid`, where successes and failures come from the same robots and rooms (target above 0.8), and read the pooled number only next to it. The real fix is a re-judged set of SOAR successes; until then, a high pooled score on its own proves nothing.
- **SOAR's licence.** The data states none. We attribute it and never redistribute it, but the weights we publish would be trained on it. Should we ask the authors first, or keep SOAR behind `OPI_V2_FAILURES=off` until they answer?
- **DROID's category tasks.** 74% of matched failures carry only a GUI category. A VLM pass over their first and last frames, with the category as a hint, could name the real task. That would take DROID's failures from about 2,850 to about 15,000. Until then, the free-text 19% may be a biased slice.
- **Reasoning labels.** Failures carry no reasoning text. If only successes ever do, the presence of reasoning tokens could itself hint at success. The model side does give failure samples no reasoning, but so do many successes outside Bridge. It's worth an AUROC check split by "has reasoning".
- **SOAR's successes.** With precision 0.63, about 3,700 of the 10,018 "successes" are failures. A better judge (`SUCCESS_HOOK`) would add about 6,300 real WidowX successes and 3,700 more failures.
- **Real Bridge statistics.** The laptop has only smoke statistics, so `soar_fail`'s borrowed scaling was checked for the path, not the numbers. On the box, `stats_v2.py --source soar_fail` reports the share of SOAR's values inside −1 … 1 under Bridge's scaling. It should stay above 90%.
- **Streaming instead of a download.** We could read SOAR's shards straight from the server and never store them. That saves 54 GB, but it ties packing to a rate-limited server. We kept the download.
