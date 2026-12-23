# v2 stage-2a grounding pool

The grounding and spatial image-text pool for run v2's stage 2a: six sets turned into one record format, packed on Modal (CPU only) and pushed to Hugging Face, so the training box downloads ready shards. The code is `grounding.py` (format, converters, shard writer, loader), `modal_grounding.py` (the Modal app) and `test_grounding.py`.

## 1. Licences

Checked on 23 December 2026, from each dataset card and the terms of the source images.

| Set | Annotations | Images | Training | Redistribution of the packed form | Where it goes |
|---|---|---|---|---|---|
| RoboPoint, `object_ref` and `region_ref`, parts 01 and 02 | Apache-2.0 (card) | synthetic renders of procedural indoor scenes, part of the release (Apache-2.0) | yes | yes | public repo |
| MolmoAct, the `auxiliary_trace` part of the pretraining mixture | CC BY 4.0 (card; Ai2's responsible-use guidelines ask for research and educational use, which is ours) | Open X-Embodiment frames (RT-1, Bridge, BC-Z), CC BY 4.0 | yes | yes, with attribution | public repo |
| Robo2VLM-1 | Apache-2.0 (card) | Open X-Embodiment frames (CC BY 4.0 umbrella), released inside the set | yes | yes, with attribution | public repo |
| GQA (balanced questions, scene graphs) | CC BY 4.0 (GQA download page) | Visual Genome photos from Flickr (CC BY 4.0 per Visual Genome) | yes | yes, with attribution; kept private as v1 keeps web photos (`imagetext-web`) | private repo |
| RefSpatial, the 2D part | Apache-2.0 (card) | Open Images photos from Flickr, CC BY 2.0 per image "as listed" by Open Images | yes | yes, with per-image attribution; private, as above | private repo |
| Localized Narratives on Open Images | CC BY 4.0 (project page) | Open Images photos, as above | yes | yes, with per-image attribution; private, as above | private repo |

Every set allows training and redistribution, so all six are packed with their images; none had to be cut to references only. The three robot and simulated-scene sets go to the public repository `open-pi-grounding`. The three photo sets go to the private repository `open-pi-grounding-web`, following the v1 rule for web photos (docs/pilots/2026-12-21-hf-backup.md). For each Open Images photo (RefSpatial 2D and LN-OI), `attribution/<shard>.parquet` keeps the licence URL, the Flickr page and the author, from Open Images' own table. Both repositories sit under the project's Hugging Face account (the one in hf_backup.py).

## 2. The record format

The record format is v1's image-text record (`stages/00-set-the-table/data/imagetext.py`), with one column added. A record is one image with up to 6 question-answer turns. The columns are `id, source, group, task, split, licence, turns [{q, a}], image_tar, image_offset, image_size, width, height, image_key, dhash` and `image_sha1`. The last is the first 63 bits of the stored JPEG's SHA-1, kept as an integer, not hex text: about 3 in 100,000 hex digests match one of the private leak patterns by chance.

- **Images:** 256 x 256 JPEG, quality 90, full colour resolution, with a plain resize as in v1. 256 x 256 is the SigLIP 2 input of `vla.py` (google/siglip2-large-patch16-256): 256 patches per frame. Open Images photos are first turned upright by the `Rotation` column of their metadata. We checked by eye that the narrative traces fit the turned image, not the stored one.
- **Coordinates:** integers on a 0-1000 grid, (0, 0) top-left: a point `(x, y)`, a box `[x1, y1, x2, y2]`, a trace `(x, y), (x, y), ...`, as in v1. MolmoAct writes its traces on a 0-256 grid of the resized frame. We checked this by eye on 8 frames, where the first point sits on the gripper.
- **Groups (v1's meaning):** F (RoboPoint, MolmoAct, Robo2VLM), C (RefSpatial 2D), D (GQA), E (LN-OI). So `imagetext_loader.BUCKETS` can pick them out.
- **Splits:** 0.5% of images are `heldout`, by a hash of the image key. GQA's balanced validation questions and Robo2VLM's test split are `heldout` as a whole.

| Set | What a record asks |
|---|---|
| RoboPoint | its pointing questions, with the format sentence replaced by "Answer with points." (v1's rule, at most 8 points) |
| MolmoAct | "The task is X. Where should the end effector go? Answer with 5 points in order." with the trace. Rows with an empty task are dropped |
| Robo2VLM | its multiple-choice question with lettered options, answered "(C) No" |
| GQA | 4 balanced questions with short answers, plus up to 2 box questions per record ("Where is the car? Answer with a box."). Boxes come from the scene graph, for the objects the questions name, only if that name is unique in the graph and the box covers 0.25% to 80% of the image |
| RefSpatial 2D | 2 turns per image: one point question, then a relation or choice question, with coordinates on our grid. Questions about metric distance or depth are dropped (estimated by a monocular model) |
| LN-OI | the narrative as a caption ("Describe the image in detail."), and up to 3 points ("Point to the dog."). A point is the median of the mouse trace while the word was spoken, kept only when the trace stays within a small area then (spread under 8% of the image). Stop words, verbs and repeated words are skipped |

**Cleaning:** broken images, images under 32 pixels on a side, and blank images are dropped. Identical JPEGs within a shard are stored once. Any record whose text, key or attribution matches a leak pattern is dropped before writing. A final pass (`finalize`) works across shards, per set. For the robot and simulated sets (RoboPoint, MolmoAct, Robo2VLM) only byte-identical JPEGs count as copies: their records are pointed at the first copy. Near-identical frames there are different scenes, episodes or drawn marks, so they are kept. For the photo sets (GQA, RefSpatial 2D, LN-OI) a different image within 2 bits of dhash of an earlier one has its records dropped. Then a question repeated on the same image is dropped.

## 3. Layout and use

Each repository holds `derived/grounding/{images,records,reports,attribution}/<shard>.*` and `manifest.json`. The manifest gives counts per set, the licences and the suggested sampling shares for the whole pool. Download both repositories into the data root, then:

```
from grounding import GroundingRecords
recs = GroundingRecords(data_root, split="train")          # image uint8 [256, 256, 3], turns, source, task
w = recs.weights(manifest["suggested_weights"])            # one sampling weight per record
```

**Suggested shares:** turns^0.43 per set (π0's rule, as the robot mix uses), times a factor: 1.5 for RoboPoint and MolmoAct, 1.2 for Robo2VLM, 1.0 for RefSpatial 2D and LN-OI, 0.7 for GQA (one-word answers carry little gradient, as the 2a mix found for VQA). The resulting numbers are in section 4.

## 4. The run

Run on 23 December 2026, Modal environment `tarun`, CPU only.

**Pilot.** One MolmoAct unit (`molmoact-u000`): 26,660 images in 59 s on 4 cores, pushed. The loader read 1,000 random records with 0 coordinates off the grid. A sheet of 10 samples showed traces starting at the gripper and following the task.

**The pool.** 70 units, 0 failures, 1,682 s of wall time. Counts after `finalize`:

| Set | Repo | Records | Turns | Unique images | Shards | Size | Suggested share |
|---|---|---|---|---|---|---|---|
| MolmoAct | public | 1,315,118 | 1,315,118 | 1,314,896 | 28 | 27.0 GB | 0.2575 |
| Robo2VLM | public | 678,082 | 678,082 | 442,022 | 18 | 10.9 GB | 0.1549 |
| RoboPoint | public | 370,029 | 443,151 | 342,195 | 8 | 8.6 GB | 0.1613 |
| GQA | private | 300,886 | 1,313,915 | 81,882 | 2 | 2.5 GB | 0.1201 |
| RefSpatial 2D | private | 457,694 | 915,386 | 457,694 | 10 | 12.8 GB | 0.1469 |
| LN-OI | private | 805,065 | 1,105,677 | 500,768 | 26 | 13.9 GB | 0.1593 |
| **All** | | **3,926,874** | **5,771,329** | **3,139,457** | 92 | 75.7 GB | 1.0 |

The plan said 5 to 6M samples. We have 5.8M turns on 3.9M records: one record carries one image and up to 6 turns. Shares are per set, and `GroundingRecords.weights` spreads each share over that set's records.

**What was dropped, and why.**
- MolmoAct: 180,213 questions with an empty task, 4,669 repeated questions. 4,381 records point at an identical frame elsewhere.
- Robo2VLM: 6,628 repeated questions. 18,606 records point at an identical image elsewhere.
- RoboPoint: 1,101 repeated questions; 21,898 records point at an identical image elsewhere. Part 00 of each archive is not in the plan (parts 01 and 02 are). Members of part 00 that run over into the part 01 file are skipped: 90,138 from `region_ref`, 95,868 from `object_ref`.
- Near-duplicate photos: GQA 1,902, RefSpatial 2D 2,434, LN-OI 4,446.
- Leak patterns, almost all chance matches in Flickr author names or narrative words: GQA 5, RefSpatial 2D 529, LN-OI 650.
- LN-OI: 500,762 captions and about 605,000 points. Words whose trace wandered, stop words and verbs give no point.

**Known limits.** A GQA box question is asked only when its object name is unique in the scene graph. That does not prove there is only one such object in the photo, as the graph misses some objects. RefSpatial 2D's choice questions name points, not objects, so they test depth order from the photo alone.

**Fixes made during the run.** The first full run stopped at the leak scan because a SHA-1 hex column matched a private pattern by chance. The column is now an integer, and `finalize` converted the 16 shards already pushed. The first `finalize` also merged MolmoAct frames by dhash. That pointed 543,000 records at frames from other episodes, which have the wrong task. It was redone from each shard's original records, read from the commit that pushed it, using exact bytes only. The numbers above are from the corrected pass.

**Loader test on the final repos.** All 109 + 77 files were downloaded. Every records file has the schema, the turn counts match the manifest, and 0 answers are off the grid. The smallest shard of each set went into a fresh root: `GroundingRecords` loaded 175,518 train and 21,384 heldout records. 2,000 weighted draws took 1.3 s, all images uint8 [256, 256, 3]. A sheet of 2 samples per set showed points, traces and boxes in the right places.

**Compute and cost.** At list prices ($0.0473 per core-hour, $0.008 per GiB-hour, 3x for non-preemptible), the full run took about 19.7 core-hours and $3.0. Units cost $0.58, streams $2.27, the orchestrator $0.11 and `finalize` $0.06. The whole job, with dev runs, the pilot, the stopped run and the three `finalize` passes, came to about 35 core-hours and about $5. These are estimates from container times. Our token cannot read Modal's billing report.

## 5. Commands

```
MODAL_ENVIRONMENT=tarun modal run stages/06-v2-data/modal_grounding.py --sources gqa --dev 24 --out <folder>   # no push; images and records for a look
MODAL_ENVIRONMENT=tarun modal run stages/06-v2-data/modal_grounding.py --sources molmoact --pilot           # the first unit, pushed
MODAL_ENVIRONMENT=tarun modal run --detach stages/06-v2-data/modal_grounding.py --sources all                # everything not yet on the Hub
MODAL_ENVIRONMENT=tarun modal run stages/06-v2-data/modal_grounding.py --finalize-only                       # dedup, manifest, cards
uv run stages/06-v2-data/test_grounding.py
OPI_GROUNDING_ROOT=<folder> uv run stages/06-v2-data/test_grounding.py --fetch molmoact --sheet <png>       # loader test on real shards
```

The repositories sit under `$OPI_HF_USER`, or else under the account of the Hugging Face token (`$HF_TOKEN`, or the token file hf_backup.py reads). On Modal the token comes from the `opi-hf` secret.

Modal rules kept: CPU only (no GPU anywhere), a hard timeout on every function, containers exit when their input is done, at most 32 at once (unit 24, stream 4, orchestrator 1, finalize 1). Each shard is pushed as soon as it is written, after a leak scan of every string it holds. A rerun skips shards already on the Hub. The orchestrator and the stream units run non-preemptible, because a preempted stream restarts from its first unfinished shard.
