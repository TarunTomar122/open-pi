# Data

> **Changed again on 21 December 2026: v1 and v2.** v1 keeps Bridge as its only robot data. v2 adds broad robot data (section 12, rows R31 to R43; since 24 December the final sources and the licence rule are at the end of section 12a), long chains built from Bridge's recording sessions (section 13) and simulator long demos (section 14) ([decisions.md](decisions.md), sections 10 and 13 to 15). The stage-4 `Subtask:` field and the stage-5 version-1 value labels of section 5 are replaced by our own reasoning dataset (step P13) and a value expert trained with the policy (architecture.md, section 9). DROID's licence is CC BY 4.0, not Apache-2.0 (section 9.1).

> **Changed on 21 December 2026.** A new group F adds grounding on varied robot and simulated scenes, so that almost all robot-scene grounding no longer comes from Bridge's roughly 24 rooms: R18 (RoboPoint's synthetic indoor scenes), R19 (RefSpatial's simulated tabletops) and R20 (LIBERO-90 with its segmentation masks), which `p12_robot_download.py` and `p12_robot_build.py` turn into D9 (step P12, "Varied robot scenes"). We checked ShareRobot and left it out, because neither its card nor its repository states a licence. The downloads add about 100 GB at the peak, which we delete after the build; the built images add about 5 GB.

> **Changed on 21 December 2026 (Bridge grounding).** D7 grows from 250,000 to about 2.3 million questions before the box check, about 2 million after it, because ST4VLA saw robot-scene grounding help only at that size. Five new kinds join boxes, gripper points, traces and object lists: the gripper in 1 second, the gripper's path through the present, left or right of, closer to the gripper, and the next move. We use every second frame of the `train` episodes. Step P12 gains `p12_bridge_big.py`, and `p12_verify.py` checks the new boxes on 11 GB cards (P12, "Bridge grounding, large"). Disk grows by under 0.5 GB.

> **Changed again on 20 December 2026.** The stage-2 image-text data grows from about 100,000 to about 0.9 million examples, and stage 2 now starts with a short image-text-only part, stage 2a ([decisions.md](decisions.md), section 4). R13 and R14 now take the whole VQAv2 and Localized Narratives sets, R15 to R17 are new (Visual Genome, SAT and four smaller Cauldron sets), D7 becomes a 250,000-example Bridge grounding set with boxes, gripper points and gripper traces, D8 is the new image-text store, and step P12 is rewritten. Disk totals grew by about 70 GB at the peak (section 1e).

> **Changed on 20 December 2026.** The model is now a text-only language model (`Qwen/Qwen3-1.7B-Base`) with a SigLIP 2 vision encoder ([decisions.md](decisions.md), section 3), so the weights to download changed. Stage 2 adds an image-text mix (R13 onward and the built files D7 and D8, step P12). The old stage-6 items (probe encoders, probe sets, the feature cache and the stretch data) are removed, because that stage is merged into stage 2. Later stages train one model each, with no control runs, and the stage numbers follow the new list. The Bridge data, the labels and the splits did not change.

This document is the data plan for the project. It lists every dataset and file the project uses, the order in which they are processed, how the reasoning labels are attached to the robot episodes, the exact text formats the model trains on, how many episodes each stage uses, how the simulator data is collected, and what may and may not appear in this public repository.

**Status (19 December 2026).** Nothing has been downloaded or processed for the project yet. The only exception is a test of the label join (section 4) on a random 4% of the robot episodes, run during the research phase. Every time, size and rate below is either measured from the real files during that research or marked as an estimate.

[decisions.md](decisions.md) overrides this document. If the two disagree, decisions.md is right and this file should be fixed.

## How numbers are marked

- **[measured]**: computed from the real files during research: the full label files, the dataset metadata, and the 4% sample of robot episodes.
- **[card]**: read from a dataset or model card, or from the Hugging Face file listing.
- **[est]**: an estimate. The working is shown where it is short.
- **[unchecked]**: recalled, not verified. Check it before relying on it.
- Numbers with no mark come from decisions.md.

## Words used in this document

- **Episode**: one recorded attempt at a task, from start to end. **Frame**: one time step of an episode: a camera image, the robot's state and the action taken.
- **BridgeData V2 ("Bridge")**: a public dataset of about 60,000 episodes of a small WidowX robot arm doing kitchen-style tasks, recorded at 5 frames per second.
- **IPEC copy**: the copy of Bridge on Hugging Face (a public site that hosts datasets and model weights) named `IPEC-COMMUNITY/bridge_orig_lerobot`. It is stored in the LeRobot format.
- **LeRobot**: Hugging Face's open-source robot learning library. Its dataset format stores numbers in Parquet files (a compressed table format) and camera streams as video files.
- **Teleoperated ("teleop") episode**: a person drove the robot. **Scripted episode**: a simple program drove the robot. In Bridge, scripted episodes have no written instruction.
- **Instruction**: the short task sentence attached to an episode, such as "put small spoon from basket to tray".
- **State**: 8 numbers in the IPEC copy: gripper position (x, y, z), orientation (roll, pitch, yaw), one unused padding number, and gripper opening. The model uses 7 of them (the padding is dropped).
- **Action**: 7 numbers: the change in position, the change in orientation, and a gripper command (1 = open, 0 = closed).
- **ECoT**: Embodied Chain-of-Thought, a research project that released machine-written reasoning labels for Bridge.
- **Steering labels**: a second, newer set of Bridge labels from the same group: one short subtask per step, and a paragraph explaining each subtask.
- **Move primitive**: a short word label such as "move down" or "close gripper", computed from how the robot's state changes over a few steps.
- **Raw step**: an index into the original Bridge episode. The IPEC copy dropped the first and last raw step of every episode, so its frames are numbered differently (section 4.6).
- **Join**: matching each IPEC episode to its entry in the label files.
- **JPEG**: a lossy image format. **AV1**: the video format the IPEC copy uses.
- **VAE (variational autoencoder)**: a network that compresses an image into a small grid of numbers (a "latent") and can decode it back. Stage 3 uses the frozen Wan 2.1 video VAE to turn future frames into prediction targets.
- **Simulator**: SimplerEnv and its ManiSkill 3 copy, physics simulators with a simulated copy of the Bridge robot and table (see decisions.md section 5). **Rollout**: one episode run by a policy in the simulator.
- **Value model**: the part of stage 5 that predicts how soon an episode will succeed from a given frame. **Advantage**: how much better an action turned out than the value model expected.
- **FAST tokens**: coarse action tokens: a robot action chunk written as a short sequence of discrete codes, so a language model can predict it like text.
- **11 GB card, 48 GB card**: the two kinds of graphics card (GPU) the plan uses. **Login machine**: the shared entry machine of the compute cluster, used for downloads only. **Job**: a program run on a cluster machine through the scheduler (Slurm).
- **Image-text mix**: about 0.9 million image-and-text examples that teach the language model to read images: alone in stage 2a, then mixed into robot training in stage 2b (decisions.md sections 2 and 4).
- **Grounding**: questions whose answer is a place in the image: a box around an object, a point on it, or a path of points.
- **The plan**: the current build phase in decisions.md section 1, in which each stage trains one model.

---

## 1. Manifest

"First stage" is the earliest stage that needs the item; stage 0 is setup. "Track" says whether the plan needs the item (**needed**) or not (**optional**, with the condition that would make it needed). Sizes are as downloaded, in decimal gigabytes (GB).

### 1a. Downloads the plan needs

| # | Item | Exact repository name | Licence | Size | What it is for | First stage | Track |
|---|---|---|---|---|---|---|---|
| R1 | BridgeData V2, IPEC copy: the `image_0` camera only, plus the `data/` and `meta/` folders | Hugging Face dataset `IPEC-COMMUNITY/bridge_orig_lerobot` (include `meta/*`, `data/*`, `videos/*/observation.images.image_0/*`) | Card says Apache-2.0; the underlying Bridge data is CC BY 4.0 [card] | 11.69 GB (videos 11.34, data 0.35, meta 0.006) [card] | All robot training: 53,192 episodes, 1,893,026 frames, 5 frames per second | 0 | needed |
| R2 | ECoT reasoning features | Hugging Face dataset `Embodied-CoT/embodied_features_bridge`, file `embodied_features_bridge.json` | MIT [card] | 1.40 GB [card] | The join fingerprint (move primitives); the fallback subtask for 172 episodes; the object boxes and gripper positions for the stage-2 grounding questions (D7) | 0 | needed |
| R3 | Steering labels | Hugging Face dataset `Embodied-CoT/steering_features_bridge`, all 4 JSON files | **None stated** [card] | 0.23 GB [card] | The stage-4 subtask label (main source); the map from label index to original episode used by the join | 0 | needed |
| R4 | Wan 2.1 VAE weights | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, subfolder `vae/` (or file `Wan2.1_VAE.pth` in `Wan-AI/Wan2.1-T2V-1.3B`) | Apache-2.0 [card] | 0.51 GB [card] | Encoding future frames into stage-3 targets | 0 (cache), 3 (use) | needed |
| R5 | Model weights and tokenizers | `Qwen/Qwen3-1.7B-Base`; `google/siglip2-large-patch16-256`; `physical-intelligence/fast` | Apache-2.0 for all three [card] | about 3.4 GB for the language model [est: 1.72B parameters at 2 bytes each]; the SigLIP 2 file also holds a text tower and is not measured; FAST is small (not measured) | The stage-2 model; token counts; FAST tokens | 2 (token check in 0) | needed |
| R6 | Stage-1 encoders | `google/siglip2-base-patch16-256` (text embeddings for stage 1); ResNet-18 ImageNet weights from torchvision | SigLIP2: Apache-2.0 [card]. ResNet-18 weights: licence not checked [unchecked] | SigLIP2 about 1 GB [est]; ResNet-18 small (not measured) | Stage-1 tiny policy | 1 | needed |
| R7 | Simulator assets for the Bridge scenes (ManiSkill 3) | ManiSkill asset id `bridge_v2_real2sim` (Hugging Face `haosulab/ManiSkill_bridge_v2_real2sim`) plus the `widowx250s` robot asset | **Sources disagree** (section 9.3): ManiSkill README says CC BY-NC 4.0; the asset repository's card says MIT. Treated as CC BY-NC 4.0 | 0.08 GB, plus a small robot asset | All simulator testing; stage-5 rollouts | 0 | needed |
| R8 | Original SimplerEnv and its assets | SimplerEnv (code MIT) with the ManiSkill2 real-to-sim assets (Apache-2.0) [card]. Which copy is used for the published-score comparison is set in decisions.md section 5 | as stated | not measured | The four standard tasks, comparable with published tables | 0 | needed |
| R9 | LADDER code and assets | GitHub `insait-institute/ladder` at commit `eeddf1b` | MIT; its assets keep their own licences [card] | about 0.16 GB | The 14 chained test tasks from SimplerEnv-Long | 0 | needed |
| R10 | open-pi-zero Bridge checkpoint | Hugging Face `allenzren/open-pi-zero`, file `bridge_beta_step19296_2024-12-26_22-30_42.pt` | MIT [card] | 11.77 GB [card] | The pipeline check: reproduce its 68.4% average before testing our own model | 0 | needed; can be deleted after the check |
| R13 | VQAv2 question-answer pairs, all 22 shards | Hugging Face dataset `HuggingFaceM4/the_cauldron`, config `vqav2`, commit `847a98a` | Annotations CC BY 4.0 (visualqa.org terms); Cauldron prompts CC BY 4.0; COCO images follow Flickr's terms | 13.48 GB: 82,772 images, 443,757 question-answer pairs [card] | Stage-2 image-text mix, group D; the held-out VQAv2 check of the stage-2a gate | 2 | needed |
| R14 | Localized Narratives captions, all 43 shards | `HuggingFaceM4/the_cauldron`, config `localized_narratives` | CC BY 4.0 (google.github.io/localized-narratives); the images keep their own terms (COCO, Flickr30k, ADE20K, Open Images) | 22.16 GB: 199,998 images [card] | Stage-2 image-text mix, group E | 2 | needed |
| R15 | Visual Genome 1.2: images, region descriptions, objects | `images.zip` (9.73 GB) and `images2.zip` (5.47 GB) from `cs.stanford.edu/people/rak248/VG_100K_2/`; `image_data.json.zip`, `region_descriptions.json.zip` (0.13 GB) and `objects.json.zip` (0.06 GB) from `homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/`. No version pin exists, so P12 records each file's size, date and SHA-256 | CC BY 4.0, annotations and images (the Visual Genome site) | 15.4 GB: 108,077 images [measured: file sizes from the servers, image count from `image_data.json`] | Stage-2 image-text mix, group B: boxes and points on photos | 2 | needed |
| R16 | SAT, the single-image ("static") split | Hugging Face dataset `array/SAT`, file `SAT_static.parquet`, commit `bda5dde` | MIT [card]; the images are synthetic (ProcTHOR) | 2.63 GB: 127,405 questions [card] | Stage-2 image-text mix, group C: spatial relations | 2 | needed |
| R17 | Four smaller Cauldron sets | `HuggingFaceM4/the_cauldron`, configs `aokvqa` (16,539 rows), `visual7w` (14,366), `vsr` (2,157) and `clevr` (shards 0–8 of 24, about 26,000 of 70,000 rows) | A-OKVQA Apache-2.0; Visual7W MIT (the repository's licence; its data page states none); VSR Apache-2.0; CLEVR CC BY 4.0. Images: COCO and Visual Genome photos; CLEVR is synthetic | 0.89 + 4.44 + 0.11 + 4.97 = 10.41 GB [card] | Stage-2 image-text mix: A-OKVQA and Visual7W in group D, VSR and CLEVR in group C | 2 | needed |
| R18 | RoboPoint: the question file and part 00 of the `object_ref` and `region_ref` image archives | Hugging Face dataset `wentao-yuan/robopoint-data`, files `robopoint_1432k.json`, `images/object_ref.tar.gz.part_00`, `images/region_ref.tar.gz.part_00`, commit `7b06a48` | Apache-2.0 [card]; the images are synthetic renders | 1.72 + 37.39 + 37.39 = 76.49 GB [card]. Part 00 holds about a third of each archive: about 96,000 of 287,956 `object_ref` images and 89,000 of 268,174 `region_ref` images [est from the image counts in the question file] | Stage-2 image-text mix, group F: points on objects and in free space, in relation to a marked object, in procedurally built kitchens seen from many cameras | 2 | needed |
| R19 | RefSpatial, the simulator part | Hugging Face dataset `JingkunAn/RefSpatial`, files `Simulator/metadata.json` and `Simulator/image/image.tar.gz`, commit `519a6fd` | Apache-2.0 [card]; the images are synthetic Blender renders | 2.29 + 3.94 = 6.23 GB [card]: 53,174 images with 2.1 million point questions [measured] | Stage-2 image-text mix, group F: points on objects named by order, size or position, and in free space, on cluttered tabletops | 2 | needed |
| R20 | LIBERO-90 demonstrations with segmentation masks (ECoT-Lite release) | Hugging Face dataset `Embodied-CoT/embodied_features_and_demos_libero`, folder `libero_lm_90/1.0.0` (256 TFRecord files), commit `52e8a9c` | MIT [card]; LIBERO's code is MIT (its repository) | 17.73 GB [card]: 3,917 episodes, 224 × 224 camera frames [card] | Stage-2 image-text mix, group F: exact object boxes, gripper points and traces of a simulated Franka arm in about 20 kitchen, living-room and study scenes | 2 | needed |
| R21 | Qwen 3.5 397B, the reasoning labeller (not downloaded: we call it through an OpenAI-compatible endpoint) | Hugging Face model `Qwen/Qwen3.5-397B-A17B`, served as `Qwen/Qwen3.5-397B-A17B-FP8` | Apache-2.0 [card, checked 21 December 2026] | none on our disk | Writes the stage-4 reasoning text (step P13, D10) | 4 | needed |

### 1b. Files the project builds

| # | Item | Built by | Licence it inherits | Size | What it is for | First stage | Track |
|---|---|---|---|---|---|---|---|
| D1 | JPEG frame store: every `image_0` frame decoded once and stored as JPEG at quality 90, 256 × 256 pixels | step P4 | CC BY 4.0 (Bridge) | 30–38 GB [est: 16–20 KB per frame × 1.89M frames; measured on chunk 0 before the full run] | The training loader for all stages | 0 | needed |
| D2 | Join, split, statistics and label tables | steps P3, P5–P7 | mixed (section 9.2) | under 2 GB [est] | Labels, splits, normalisation | 0 | needed |
| D3 | Cached text embeddings for stage 1 | step P7 | ours | under 0.1 GB [est: 19,974 instructions × 768 numbers × 4 bytes ≈ 61 MB] | Stage-1 text conditioning | 1 | needed |
| D4 | Wan 2.1 latent cache, about 300,000 frames, 16 × 32 × 32 in 16-bit floats | step P8 | derived from Bridge | about 10 GB (300,000 × 32,768 bytes ≈ 9.8 GB) | Stage-3 targets | 3 | needed |
| D5 | Simulator rollouts, about 2,400 episodes | section 7 | renders of the R7 assets (treated as non-commercial) | about 2.6 GB [est, section 7.6] | Stage-5 value model and advantage fine-tune | 5 | needed |
| D6 | Value and advantage tables | stage 5 | ours | under 0.5 GB [est] | Stage-5 policy fine-tune | 5 | needed |
| D7 | Bridge grounding: questions on our own `train` frames, answered from the ECoT labels. First set: 250,000 (50,000 object lists, 100,000 object boxes, 50,000 gripper points, 50,000 five-point gripper traces) plus 2,500 held-out questions from `val` frames for the stage-2a gate. Large set (21 December): about 2.3 million in nine kinds before the box check, about 2 million after it, plus 6,000 held-out (P12, "Bridge grounding, large") | step P12 | MIT (labels) and CC BY 4.0 (Bridge frames, read from D1) | under 0.5 GB [est: text only; the records point into D1; 33 bytes per record on the test slice] | Stage-2 image-text mix, group A | 2 | needed |
| D8 | Image-text store: every R13–R17 image resized to 256 × 256 and stored as JPEG in tar files, one Parquet table of records per build task, and one joined index | step P12 | inherits each source's licence | about 12 GB [est: 26–28 KB per photo, 8–16 KB per synthetic image, measured on samples, × about 470,000 images] | Stage-2 image-text mix | 2 | needed |
| D9 | Varied robot-scene grounding, group F: R18–R20 resized to 256 × 256 in the same tar-plus-Parquet layout as D8, under `derived/imagetext/` | step P12 (`p12_robot_build.py`) | Apache-2.0 (R18, R19), MIT (R20) | about 5.3 GB [est: 23 KB per RoboPoint image, 22 KB RefSpatial, 15 KB LIBERO, measured on samples, × about 240,000 images] | Stage-2 image-text mix, group F | 2 | needed |
| D10 | Reasoning dataset: one row per keyframe of every chain (memory in, effort, think, subtask, memory out, motion, filled points), plus the detector points and the labeller's raw replies | step P13 | ours (Apache-2.0); built from Bridge frames (CC BY 4.0), ECoT labels (MIT) and text written by R21 (Apache-2.0) | under 1 GB [est: about 2 KB per keyframe × about 0.5 million keyframes] | Stage-4 reasoning in the joint run; planned for release on Hugging Face | 4 | needed |

One cache is sized in the model document, not here (old plan; the value expert of 21 December needs no cache): the **version-1 value-head features** for stage 5, pooled to 18 vectors of width 2,048 per frame, about 21 to 33 GB depending on how many frames are kept, deleted after labelling ([architecture.md](architecture.md), section 9.2).

### 1c. Optional downloads and builds

| # | Item | Exact repository name | Licence | Size | When it becomes needed |
|---|---|---|---|---|---|
| O1 | RoboArena real policy rollouts | Hugging Face `RoboArena/DataDump_07-17-2026` (10,783 episodes) | MIT [card]; **contains evaluator email addresses** | 21.67 GB [card] | Only if the stage-5 value model fails its real-versus-simulator check, or its success-versus-failure score on real data is too low. Personal-data rules in section 9.2 apply. |
| O2 | Bridge validation split (original TensorFlow Datasets release, validation shards only) | the BridgeData release site, `bridge_dataset/1.0.0/` | CC BY 4.0 | 15.4 GB [measured] | An extra real test set of 6,872 episodes. Not planned. |
| O3 | The rest of the Wan latent cache | built like D4 | derived | about 52 GB more (62.0 GB for all 1,893,026 frames) | If stage 3 is extended to all frames. About 46 GB would cover all instruction-labelled training and validation frames [est]. |
| O4 | Scripted-episode success labels | step P11 | ours | under 0.1 GB [est] | Only if the stage-5 value model needs more variety (decisions.md section 2) |
| O5 | LADDER container image | LeRobot EnvHub `INSAIT-Institute/LADDER-SimplerEnv-Long` | MIT | about 11 GB | Only if the native LADDER install fails |
| O6 | YCB object assets | ManiSkill `mani_skill2_ycb.zip` | YCB originals CC BY 4.0 [unchecked]; ManiSkill's packaging treated as non-commercial | 0.03 GB | Only if the banana test task is built |

### 1d. Not used

- **The Google Robot (Fractal / RT-1) dataset, in v1**, so that robot stays never-trained-on for the stage-6 curiosity test. v2 adds it (R32, section 12).
- **Other image-text sets considered for the stage-2 mix:** `liuhaotian/LLaVA-Pretrain` (short, noisy web captions; Localized Narratives is better, ShareGPT4V Table 5), the LLaVA instruction sets (text written by GPT, under OpenAI's terms), the PixMo sets including PixMo-Points (images are URLs, and the only copy of the images is a third-party mirror of mixed licence), RefCOCO (the annotation licence is not stated; Visual Genome covers the same skill), the rest of RoboPoint (its other two archive parts per kind, 150 GB more, and its LVIS and VQA parts, which are web photos; R18 takes part 00), `Lin-Chen/ShareGPT4V` (CC BY-NC), Objects365 (academic use only) and RoboVQA (about 87 GB of video from other robots; v2 adds it, R40). PixMo-Points is the first to add if the Bridge and Visual Genome points look weak.
- **Robot-scene sets checked for group F and left out:** `BAAI/ShareRobot` (about 1 million planning questions plus 6,522 affordance and 6,870 trajectory images from 23 Open X-Embodiment sets; neither its card nor its GitHub repository states a licence, so it may not be used; 351 GB, mostly multi-frame planning); `allenai/MolmoAct-Pretraining-Mixture` (CC BY 4.0, but its trace and depth questions sit on Bridge, RT-1 and BC-Z frames, and the Google robot must stay out); `allenai/MolmoAct-Dataset` and the `allenai/MolmoAct2-*` sets (open licences, but robot episodes with instructions only, no boxes or points); the rest of RefSpatial (2D web photos and 3D indoor scans, not robot scenes, 340 GB).
- **DROID, in v1,** and **human video**. v2 adds DROID (R33, section 12); its `collector_id` and `building` fields are personal or location data and are dropped on arrival. Human video stays out.
- **`matCercola18/lerobotv2_bridge_ecot`**. Despite its name, its text columns are not ECoT text; they are wrong, and it covers only 9,996 episodes [measured].
- **The full 132 GB TensorFlow Datasets copy of Bridge.** The join makes it unnecessary. It stays as the fallback if the join fails (section 4.7).
- **A large language model to rewrite the steering paragraphs** and an **open vision-language model as a success judge**. Both belonged to the version-2 text field and the scripted-success classifier, which are dropped.

### 1e. Totals

| Group | Items | Disk |
|---|---|---|
| Downloads | R1–R10, R13–R20 | about 192 GB plus a few unmeasured items, such as the SigLIP 2 file [est]: about 28 GB for R1–R10, 64.1 GB for the image-text sets R13–R17 and 100.5 GB for the group-F sets R18–R20. Without the open-pi-zero checkpoint, about 180 GB. |
| Built files | D1–D9 | about 62–70 GB [est], of which about 12 GB is the image-text store D8 and about 5 GB the group-F store D9; the large Bridge grounding set adds under 0.5 GB |
| **Peak** | everything above | **about 255–265 GB** [est] if everything is on disk at once; about 160 GB if the group-F download runs only after the R13–R17 downloads are deleted |
| After clean-up | delete the AV1 videos once the JPEG store passes its checks (−11.34 GB), the open-pi-zero checkpoint after the pipeline check (−11.77 GB), and the image-text downloads R13–R20 once P12's checks pass (−164.6 GB; D8 and D9 hold everything training needs) | about 65–75 GB [est] |
| Optional | O1–O6 | about 100 GB if all were taken [est]; realistically none |
| v2, planned | R31–R43, D20–D22 (section 12) | not counted above; DROID alone is about 1.7 TB, so v2 needs far more storage or a DROID subset |

Not counted above: Python environments, about 15–25 GB [est], and model checkpoints. A stage-2 checkpoint that can resume training holds the weights and the optimiser state, about 36 to 40 GB [est: about 2.5B parameters at about 16 bytes, less for the frozen word table]. A weights-only copy in 16-bit is about 5 GB [est]. Keep the last two resumable checkpoints and weights-only copies of the checkpoints that are tested, which adds roughly 100 GB or more [est].

---

## 2. Folder layout

Everything lives under one root folder on the cluster's shared filesystem, written here as `$DATA_ROOT`. Configuration files refer to `$DATA_ROOT`, never to a full path.

```
$DATA_ROOT/raw/ipec/                      R1 as downloaded (videos deleted after P4 passes)
$DATA_ROOT/raw/labels/                    R2, R3
$DATA_ROOT/raw/image_text/                R13–R17 and manifest.json (sources, commits, sizes, checksums, licences)
$DATA_ROOT/raw/weights/                   R4, R5, R6, R10
$DATA_ROOT/raw/sim_assets/                R7, R8, R9
$DATA_ROOT/datasets/bridge_jpeg/          D1 and the label columns of D2
  meta/episode_table.parquet  splits.json  env_map.csv  stats.json
  data/chunk-XXX/episode_XXXXXX.parquet
$DATA_ROOT/datasets/bridge_latents/       D4 plus its index
$DATA_ROOT/derived/imagetext/             D7 and D8: images/ (tar files), records/ (one table per build task),
                                          index.parquet (all records), manifest.json
$DATA_ROOT/datasets/sim_rollouts/         D5 (practice tasks only)
$DATA_ROOT/datasets/sim_value_holdout/    evaluation-only rollouts (section 7.2), never read by a training loader
$DATA_ROOT/derived/join/                  the join table and its log
$DATA_ROOT/logs/                          never committed
```

The training loader is our own code. It reads the Parquet files and JPEG bytes directly (section 3, step P2).

---

## 3. Processing steps, in order

"Where" is one of: the **laptop** (anything that needs no cluster data and fits in about 16 GB of memory), the **login machine** (downloads only; no heavy computing there), or an **11 GB-card job** (a scheduled job on a machine with an 11 GB card; CPU-heavy steps use that job's CPU cores). All times are estimates unless marked otherwise.

### P0. Pin versions and create folders

- **Where:** login machine. **Time:** about 1 hour [est]. **Disk:** 15–25 GB for the environments [est].
- **Do:** create the folders in section 2. Create one Python environment with `mani_skill==3.0.1`, `sapien==3.0.3` (the versions LADDER pins), PyTorch, pyarrow, pandas, orjson, a JPEG library, an AV1-capable video decoder (PyAV with dav1d, or torchcodec), and `huggingface_hub`.
- **Check:** importing `mani_skill`, `sapien` and `av` works, and `mani_skill.__version__` prints `3.0.1`.

### P1. Download

- **Where:** login machine, or a job if compute machines can reach the internet (section 10, Q2). **Time:** under 1 hour at 10 MB/s or more [est]. **Disk:** about 28 GB.
- **Input:** R1–R10. The image-text sets R13–R17 are downloaded by step P12. For R1:
  ```
  huggingface-cli download IPEC-COMMUNITY/bridge_orig_lerobot --repo-type dataset \
    --include "meta/*" "data/*" "videos/*/observation.images.image_0/*" \
    --local-dir $DATA_ROOT/raw/ipec
  ```
- **Checks:**
  1. 53,192 files under `data/` and 53,192 under `videos/*/observation.images.image_0/`.
  2. `meta/info.json` says 1,893,026 frames and `codebase_version: v2.0`.
  3. The checksum (SHA-256) of every label file is recorded. The ECoT JSON's size matches what the Hugging Face listing reports at download time. (The research download measured 1,402,179,594 bytes, while the listing on the same day reported 1,402,181,991. Record which one arrives.)

### P2. Day-1 format checks

These are small checks that would quietly break everything later if they were wrong.

- **Where:** an 11 GB-card job for the decoder test; laptop for the rest. **Time:** under 1 hour. **Disk:** none.
- **Do and check:**
  1. **The LeRobot version.** The IPEC copy is LeRobot format v2.0. Current LeRobot releases (0.4 and later) read only format v3.0, and the 0.3 releases read v2.1, so no current LeRobot release can load this copy directly [card]. We therefore use our own loader and do not try to make the JPEG store LeRobot-compatible. If LeRobot's tools are ever wanted, the store would have to be converted to v3.0; this is not planned.
  2. **The decoder.** Decoding episode 0's `image_0` video gives exactly 26 frames, equal to the length of its Parquet file.
  3. **The aspect ratio.** Bridge was recorded at 640 × 480 and stored at 256 × 256. Simulator frames are also rendered at 640 × 480 and resized to 256 × 256 for the model. That is only correct if Bridge squashed the frame rather than cropping its centre. Compare a Bridge frame of a known scene with a simulator frame of its simulated copy, both at 256 × 256, and decide. A wrong guess distorts every test image.

### P3. Label join

Section 4 explains the join in full. This is the processing step.

- **Where:** laptop (reading the ECoT JSON peaks at about 7 GB of memory and takes about 14 seconds [measured]), or a CPU job. **Time:** minutes for the sample rerun; under 30 minutes for the full join [est]. **Disk:** under 0.1 GB.
- **Input:** the IPEC `data/*.parquet` files (states, lengths), `meta/episodes.jsonl` (instructions), the ECoT JSON flattened to one row per episode, and the steering file `traj_idx_key_map.json`.
- **Order:**
  1. Rerun the 2,153-episode research sample with the strict rules and **all scores saved**. It must reproduce 2,153 of 2,153 matches. The research run did not save its scores (section 4.5), so this is the first real proof of the strict rule.
  2. Run the full join on all 53,192 episodes.
- **Output:** `derived/join/ipec_to_ecot.parquet`, one row per IPEC episode (columns in section 4.4), and `derived/join/unmatched.csv`.
- **Checks:** listed in section 4.8.

### P4. Decode the camera and build the JPEG frame store

- **Where:** 11 GB-card jobs, using CPU cores (8–16 per job), one job per data chunk (54 chunks). **Time:** 2–4 CPU-hours in total, about 15–30 minutes of wall-clock time across the jobs [est]. **Disk:** 30–38 GB [est].
- **Input:** the IPEC `image_0` videos and the per-episode Parquet files.
- **Output:** `datasets/bridge_jpeg/data/chunk-XXX/episode_XXXXXX.parquet`, with the IPEC columns (`observation.state` 8 numbers, `action` 7 numbers, `timestamp`, `frame_index`, `episode_index`, `index`, `task_index`) plus `observation.images.image_0` as JPEG bytes at quality 90 and 256 × 256 pixels.
- **Rules:** do not resize here; frames stay at 256 pixels, which is the size the model uses (decisions.md section 3). Never decode the other three cameras. Run chunk 0 first and measure its size before running the rest.
- **Checks:**
  1. The decoded frame count equals the Parquet length for all 53,192 episodes.
  2. Blank-view test: fewer than 0.1% of frames have a pixel standard deviation below 2.
  3. On 200 random frames, the JPEG differs from the decoded video frame by a peak signal-to-noise ratio (PSNR, a standard measure of image difference) of at least 38 dB [est threshold]. Raise the quality to 95 only if this fails.
  4. The measured size of chunk 0, multiplied by 54, fits the disk.
  5. Look at 20 random first frames.
- After all checks pass, delete the raw AV1 videos.

### P5. Environment names and the splits

- **Where:** laptop. **Time:** 1–2 hours, mostly the visual check [est]. **Disk:** negligible.
- **Environment key.** The ECoT path of each matched episode names the scene: `bridge_data_v2/<env>/...` gives `v2/<env>`, `bridge_data_v1/berkeley/<env>/...` gives `v1/<env>`, and the `rss/`, `icra/` and `flap/` folders work the same way. Scripted folders give `scripted`. There are 46 teleoperated environment keys [measured].
- **Scene groups.** Group environment keys into physical scenes by stripping collection prefixes (`datacol1_`, `datacol2_`, `deepthought_`, `minsky_`) and room suffixes. Commit the mapping as `env_map.csv`; it holds only folder names.
- **Splits:**

| Split | Rule | Size |
|---|---|---|
| `test_env` | Three whole scenes that no stage ever trains on. Proposed: `robot_desk` (`v2/datacol2_robot_desk` 1,152 + `v2/deepthought_robot_desk` 879 episodes), `tool_chest` (`v1/tool_chest` 300) and `realkitchen1` (`v1/realkitchen1_dishwasher` 135 + `v1/realkitchen1_counter` 57), pending a visual check | 2,523 episodes, 79,675 frames, about 2,513 with an instruction [measured] |
| `val` | 4% of the remaining episodes, random, stratified by source (teleoperated or scripted) and by whether there is an instruction | about 2,027 episodes, about 1,446 with an instruction [est] |
| `train` | everything else | about 48,640 episodes, about 34,700 with an instruction [est] |
| `fold` | `hash(ECoT key) mod 2` on training episodes, for the stage-5 cross-fitting | |

- **Rules for `test_env`:** never hold out a `toysink` scene, or any scene that looks like the photographs the simulator uses as backgrounds; the policy needs those scenes in training. The 18 scripted folders carry no scene name: view one first frame per folder, and if one shows a held-out scene, move its episodes to `test_env` too.
- **Uses:** `val` gives every stage's validation loss and the stage-4 text accuracy. `test_env` gives an out-of-distribution action error. Policy success is tested only in the simulator.
- **Checks:** no scene group appears in both `test_env` and `train` or `val`; the split table has one row for every episode left after the join.

### P6. Normalisation statistics

- **Where:** laptop or a CPU job. **Time:** minutes. **Disk:** negligible.
- **Input:** the training split of the stage 1–4 episode set (teleoperated, with an instruction, matched).
- **Output:** `meta/stats.json` with the mean, standard deviation, 1st and 99th percentiles, minimum and maximum of each action and state number.
- **Rules:**
  - The first 6 action numbers and the 6 motion numbers of the state are mapped from their 1st–99th percentile range to −1 … 1 and clipped.
  - The gripper action is not normalised. It is already 1 = open, 0 = closed.
  - The state's padding number is always 0 and is dropped, giving the 7-number state of decisions.md.
  - Simulator data reuses these statistics. There are never separate simulator statistics.
  - The standard deviation is stored because the stage-5 rollout noise is set relative to it.
  - **The standard Bridge fixes are already applied in the IPEC copy and must not be applied again.** In particular each action already equals the next state minus the current one.
- **Checks:**
  1. On 100 episodes, `action[:, :6]` equals `diff(state[:, :6])` to within 1e-5. This shows the fix is present exactly once.
  2. Percentiles recomputed on a separate random 10% of the training set agree within 3% [est threshold].
  3. Over 95% of normalised training values fall in −1 … 1.

### P7. Label columns and text embeddings

- **Where:** a CPU job, one task per chunk; the text-embedding cache on an 11 GB-card job. **Time:** under 1 hour [est]. **Disk:** under 2 GB.
- **Output:** these columns are added to each episode file (section 5 gives the formats):

| Column | Content |
|---|---|
| `raw_step` | `frame_index + 1` (section 4.6) |
| `subtask` | The cleaned steering subtask at raw step `frame_index + 1`, or the ECoT fallback, or empty |
| `subtask_src` | `steer`, `ecot` or `none` |

  The episode table (`meta/episode_table.parquet`) gets: episode index, `src` (`bridge_teleop` or `bridge_scripted`), normalised instruction, whether there is an instruction, length `L`, environment key, scene group, split, fold, `traj_idx`, and `success` (1 for teleoperated episodes; unknown for scripted ones).

  The ECoT object boxes and gripper pixel positions are used only for the stage-2 grounding questions (step P12, D7). The motion text of section 5.4 is not built.
- **Text embeddings for stage 1:** one SigLIP2 text embedding per distinct instruction, cached (D3).
- **Checks:**
  1. The episode-0 unit test of section 4.6 passes.
  2. 1,298,818 frames carry a steering subtask before splits [measured].
  3. The subtask field averages about 9 tokens, with the 95th percentile at about 14 [measured with the SmolLM2 tokenizer, for the first design. The language model now uses the Qwen3 tokenizer, so these counts must be measured again in stage 0].

### P8. Wan 2.1 latent cache, about 300,000 frames

- **Where:** 11 GB-card jobs, an array of 8 tasks with at most 4 at once. **Time:** about 35 minutes to 1.5 GPU-hours for the whole subset, so 10 to 25 minutes of wall time on 4 cards [est, from a laptop run and a count of the work per frame; the `--bench` job measures it]. **Disk:** about 10.4 GB [est].
- **Which frames:** about 9,000 training episodes from the stage-2 training set and 300 validation episodes, each taken whole. Within each split we sort the episodes by scene group, then instruction, then a fixed hash, and take every (N / n)-th one from a fixed random start, so each task and scene gets its share even when an instruction has only a few episodes. Whole episodes cover every frame a sample can ask for (j + 5 and j + 10, clamped to the last frame) and the current frame j that check 6 of stage 3 needs. Stage 3 (the 2b run with `--video`) draws robot samples from every training episode, as plain 2b does, and puts the video loss on those whose episode is in the cache; its video checks use `loader.BridgeFrames(..., latents=True)`, which limits itself to the cached episodes. Encoding all stage-2 frames would put video on every sample (architecture.md, section 7.2).
- **What other choices would cost** (full 16 × 32 × 32 latents; a 2× pooled 16 × 16 × 16 version costs a quarter) [est]:

  | Frames | Count | Disk |
  |---|---|---|
  | The subset, whole episodes (chosen) | about 316,000 | about 10.4 GB |
  | The subset, only frames that are some sample's t+5 or t+10 (frames 0–4 dropped) | about 270,000 | about 8.8 GB |
  | All stage-2 train and val frames | about 1.23M | about 40 GB |
  | All Bridge frames | 1,893,026 | 62.0 GB |

  Dropping frames 0–4 saves only 15% and loses the current-frame baseline for early frames, so we keep whole episodes.
- **Extended to every training episode (21 December 2026):** so that stage 3 puts the video loss on every robot sample instead of padding most of them with zeros, `--all-train` keeps the subset as shards 0–72 and adds the other 25,699 training episodes as shards 73–273: 34,999 episodes, 1,187,185 frames, about 38.9 GB in all. The subset's plan stays in `plan-subset.parquet`.
- **Input:** the JPEG store, so the policy and the video targets see the same pixels.
- **Encode:** each frame as its own one-frame clip; pixels mapped from 0 … 255 to −1 … 1; take the mean of the latent distribution; normalise each of the 16 channels with the VAE's `latents_mean` and `latents_std`, as (z − mean) / std. A causal 3D convolution pads a one-frame clip with zero frames, so on one frame it equals a 2D convolution with the last time slice of its kernel. We run it that way: the same result (largest difference 5 × 10⁻⁶ against the stock code in 32-bit) at a third of the work, 153 instead of 436 GFLOP per frame.
- **Precision:** float16, because the 11 GB cards have no bfloat16. On 256 laptop frames float16 gave no infinite or missing number and cost 0.001 dB of decode PSNR next to float32 [measured]. Any batch that does go non-finite is encoded again in float32 and counted in the report.
- **Output:** in `datasets/bridge_latents/`: `shards/shard-XXX.npy` ([frames, 16, 32, 32] float16, memory-mappable; 128 episodes per shard) with a Parquet table and a JSON report each, `index.parquet` (episode, frame, split, shard, row), `plan.parquet`, `plan.json` and `report.json`. A shard counts as done once its JSON report exists, so a rerun skips it. `latents.LatentCache` reads the cache.
- **Checks:**
  1. `--bench 1000` first: frames per second, peak memory, and the float16 against float32 decode PSNR, which must differ by under 0.1 dB with no infinite or missing values [est threshold].
  2. Decode 200 random cached latents back to images, report PSNR, and save four sheets with each original next to its decode (`derived/checks/p8_decode_sheet_N.png`) to look at the gripper, spoon and carrot.
  3. The row count matches the plan, and no row is all zeros or non-finite.
  4. Each channel's mean is near 0. The standard deviation goes into the report for a person to judge: on our laptop slice it came out at 0.3 to 0.5, not 1, because Wan's constants come from its own video latents [measured on 26 episodes]. If the full cache agrees, stage 3 can rescale with the measured numbers in `report.json`.

### P9. Loader smoke test

- **Where:** an 11 GB-card job. **Time:** about 15 minutes. **Disk:** none.
- **Do:** iterate 10,000 random samples from each of `train`, `val` and `test_env` with 8 loader workers. The loader reads `action[j : j+8]` for the 8-action chunk, pads past the episode end by repeating the last action with a mask, and for stage 3 reads the latent rows of frames `j+5` and `j+10`, clamped to the last frame.
- **Check:** zero failures; report samples per second.

### P10. Simulator rollouts (stage 5)

Section 7. **Where:** 11 GB-card jobs. **Time:** 1–3 GPU-hours [est]. **Disk:** about 2.6 GB [est].

### P11. Scripted-episode success labels (only if needed)

Scripted episodes are not used before stage 5, and in stage 5 only if the value model needs more variety (decisions.md section 2). Their success is unknown: the Bridge authors say only that the script "fails frequently". If they are needed:

1. **Rule features** (CPU, minutes), from states and actions: the gripper command is closed for at least 2 steps in a row; after closing, the gripper opening stays above its empty-closed level while the gripper rises at least 3 cm (this suggests an object is held); the gripper moves at least 5 cm sideways between closing and reopening; the gripper reopens before the end. All four together give a candidate success. No sign of holding gives a confident failure.
2. **400 hand labels** on the laptop, stratified by the rule's output, each shown as the last frame plus a 6-frame strip (about 2 hours of work [est]).
3. Report the rule's precision and recall against the hand labels. Episodes in the rule's uncertain region get `success = unknown`, which means they give no value-training signal and get advantage rank 0.
4. **A learned classifier is added only if more than 30% of scripted episodes end up `unknown`.**

- **Where:** CPU job and laptop. **Disk:** negligible.
- **Output:** `scripted_success.parquet` with episode index, rule features, hand label, `success ∈ {1, 0, unknown}` and the label's source.

### P12. The image-text mix (stage 2)

Any time before stage 2. Only the Bridge part (D7) needs the Bridge pipeline: it waits for P3 and P5. The code is in `stages/00-set-the-table/data/` (`p12_download.py`, `p12_build.py`, `p12_bridge.py`, `p12_verify.py`, `p12_check.py`, the shared `imagetext.py` and the loader `imagetext_loader.py`).

- **Where:** CPU jobs only. **Time:** the download is 64.1 GB, about 1–2 hours [est: the Visual Genome image server gave about 3 MB/s per connection in a test, so its zips are fetched over 8 connections]; the build is 98 tasks of 8 cores, under 1 hour of wall-clock time [est: 3.3–4.4 ms per image per core, measured, × about 470,000 images is under 1 CPU-hour, so reading the downloads from the shared filesystem dominates]; the Bridge part takes under 30 minutes and about 8 GB of memory, mostly to read the ECoT file [est]. The large Bridge set takes about 15–25 minutes in one CPU job [est: 10 s for 14,274 frames on a laptop, measured], and its box check takes about 17–33 GPU-hours on 11 GB cards, 4–8 hours of wall-clock time with 4 cards at once [est, see below]. **Disk:** about 76 GB at the peak, about 12 GB after the downloads are deleted [est].

**The mix, by group.** The groups are the units of the stage-2b sampling weights (decisions.md section 4).

| Group | Source | Records | Questions (turns) | What it teaches |
|---|---|---|---|---|
| A | D7, Bridge grounding, `train` frames only | about 2 million after the box check (the large set; the first 250,000 stay in the index) | the same | In-domain objects, boxes, relations, gripper points, gripper paths and next moves |
| B | R15, Visual Genome: region description → box; unique object name → point (the box centre) | about 150,000 box and 50,000 point records | about 600,000, up to 3 per record [est from the sample] | Boxes and points on real photos |
| C | R16 SAT (about 100,000 of 127,405 questions); R17 VSR (2,157 images) and CLEVR (about 26,000 images) | about 51,000 | about 100,000 + 4,700 + 260,000 [est from the samples] | Spatial relations, counting |
| D | R13 VQAv2 (all), R17 A-OKVQA and Visual7W | 113,677 | about 520,000 | General looking, short answers |
| E | R14 Localized Narratives (all) | 199,998 | 199,998 | Dense captions, fluent text |
| F | D9: R18 RoboPoint, R19 RefSpatial simulator, R20 LIBERO-90 | about 315,000: 168,000 + 100,000 + 45,000 [est] | about 780,000: 200,000 + 500,000 + 80,000 [est] | Grounding on robot and simulated scenes that are not Bridge: other robots, cameras, rooms and objects |
| | **Total** | **about 2.9 million records on about 710,000 web and simulated images plus about 0.8 million Bridge frames** | **about 4.5 million** | |

The round figure of about 0.9 million examples used elsewhere counts SAT by questions (100,000). P12 stores consecutive SAT questions about the same image as one record, so its record count is lower.

**The record format.** Every source becomes the same table, one row per record: `id`, `source`, `group`, `task` (`objects`, `box`, `point`, `trace`, `vqa`, `spatial` or `caption`), `split` (`train`, `heldout` or `excluded`), `licence`, `turns` (a list of question-answer pairs about the same image), `image_tar`, `image_offset` and `image_size` (where the JPEG bytes sit; for Bridge this points into the D1 frame store, so no frame is copied), the original `width` and `height`, the source's own `image_key`, and a 64-bit image hash `dhash`. The text loss falls on the answers only.

**The image transform.** Every web image is resized to 256 × 256 pixels with a plain resize: no crop and no padding, bicubic with antialiasing, then stored as JPEG at quality 90 with full colour resolution, the frame store's settings. We chose a plain resize over the two other options: padding to a square would add bars that robot frames never have, and a centre crop would cut objects, and so boxes, off the edge. A plain resize changes the aspect ratio of most photos (4:3 becomes 1:1), which is also what happens to the simulator's 640 × 480 renders if P2 finds that Bridge frames were squashed rather than cropped. Because coordinates are written as fractions of the image's width and height (below), the resize leaves every box and point correct with no conversion. Bridge frames are already 256 × 256 and are used as they are.

**The text format of boxes and points.** Coordinates are integers on a 0–1000 grid over the image: `x = round(1000 · px / width)`, `y = round(1000 · py / height)`, clipped to 0 … 1000, with (0, 0) at the top-left corner, x to the right and y down. No new tokens are needed, so the word table stays frozen.

| Kind | Question (fixed template) | Answer |
|---|---|---|
| Box | `Where is the <name>? Answer with a box.` | `[x1, y1, x2, y2]`, the top-left and bottom-right corners |
| Point | `Point to the <name>.` or `Where is the gripper? Answer with a point.` | `(x, y)` |
| Trace | `Where will the gripper go next? Answer with five points.` | `(x, y), (x, y), (x, y), (x, y), (x, y)`, in time order |
| Object list | `What objects are in the scene?` | names separated by `, `, left to right |

Example from the test run (episode 0, frame 0): `Where is the green sponge? Answer with a box.` → `[371, 609, 465, 762]`.

**Bridge grounding (D7).**
- **Frames:** only `train` episodes, all of them (teleoperated and scripted, with or without an instruction, because only the image is used), drawn at random with a fixed seed, with no frame used twice for the same kind of question. `test_env` is never read.
- **Labels:** read at raw step `j + 1` for frame `j` (section 4.6). ECoT made its labels on the 256 × 256 `numpy_256` release of Bridge, which holds the same frames as the IPEC copy, so its pixel coordinates are already in our frames' pixels. The test run confirmed this three ways: 96.95% of ECoT boxes lie inside the 256 × 256 frame (the rest overshoot the edge by a few pixels and are clipped); the gripper's pixel x correlates with the robot's sideways position at r = −0.76; and the boxes and gripper points drawn on 24 frames sit on the named objects and the gripper [measured, on 96 episodes]. P12 redraws that sheet on the full set for a person to check.
- **Object names:** the ECoT box labels come from an automatic detector and are noisy. A label is cleaned (lower case, leading articles dropped, a repeated phrase written once) and dropped if it names the scene, the robot, a wall, a table or a counter; is vague ("various …", "green object"); is a piece of a sentence ("microwave and", "there are also red green"); has an article inside (two labels run together, as in "stove the plate"); has more than 3 words or a word twice; or contains a word seen fewer than 100 times in the whole file (a broken token, as in "ula cloth"). This drops about 59% of all ECoT boxes [measured]. A box question also needs a name that appears once in the frame and a box under half the frame.
- **Second detector:** the name rules cannot see a box that sits on the wrong object, so `p12_verify.py` asks OWLv2 (`google/owlv2-base-patch16-ensemble`, Apache-2.0, pinned commit) for "a photo of a <name>" on every box question's frame, in both splits. A box stays only if OWLv2 returns some box with score at least 0.1 that overlaps it by IoU 0.5 or more; a box record that fails is dropped, and object lists, gripper points and traces stay as they are. ECoT made its boxes with Grounding DINO, so a second detector family gives an independent opinion. On 400 box questions from 189 episodes, 81% passed [measured]. The dropped boxes were mostly real mistakes: the robot arm called "black figure", a drawer front called "white microwave" or "metal box", an empty corner called "black stove". The overlaps split cleanly: 62 of 400 had none at all and most of the rest overlapped by 0.75 or more, so the score cut matters far more than the overlap cut. Lowering the score cut to 0.05 adds back as many wrong boxes as right ones, and raising it to 0.15 drops mostly right ones. Some wrong boxes still pass, most often a name placed on the gripper. The loader reads `records/bridge_verified.parquet` in place of the index's Bridge rows when that file exists. The step runs on one 71 GB GPU slice in bfloat16 and takes about 15–25 minutes for the roughly 101,000 box questions [est: a laptop GPU managed 2 frames a second in 32-bit, which matches about 1.1 trillion operations per frame at 960 × 960; a 71 GB slice at a third of its bfloat16 peak gives about 100–150 frames a second].
- **Gripper:** points outside the frame and the "not found" value (−1, −1) are dropped. A trace is the gripper at frames `j + 2`, `j + 4`, `j + 6`, `j + 8` and `j + 10` (0.4 seconds apart; our choice), needs all five points, and must move at least 5 pixels.
- **What changed from the earlier plan, and why it is safe.** The earlier plan allowed object lists only, with no boxes and no gripper positions, to keep the stage-4 comparison clean. That rule is dropped: grounding on robot images is the best-supported kind of image-text data for manipulation (ST4VLA, Table 6: WidowX 54.9 → 73.1 with robot-scene points, boxes and traces; InternVLA-M1, Table 3; ECoT, Table 1). It is safe for the current stage 4, which trains and tests only `Subtask:` text: no box, point or trace is ever written into the robot prompt, and no subtask text appears in D7. It would confound a later stage that adds boxes or gripper positions as thinking text; in that case the trace questions (50,000) are held back first.

**Bridge grounding, large (D7, 21 December 2026).** ST4VLA (arXiv 2602.10109) found that robot-scene grounding lifted SimplerEnv WidowX from 54.9 to 73.1, but only at scale: 0.5 million questions gave 55.6, 1 million 55.8, 2 million 67.3 and 3 million 73.2. So we grow D7 to about 2 million, with `p12_bridge_big.py`. The labels, the name rules and the record format are those above.

*What the ECoT labels support.* We counted every (frame, question) pair we can honestly make, over the 50,669 matched episodes outside `test_env` (1,813,351 frames; `train` is about 96% of them) [measured]. ECoT stores one box list, one gripper point and one move primitive per raw step: the boxes are a new detection on every frame, not one per episode. Only 4,465 of 1.80 million frames repeat the previous frame's box list exactly, and the box of one object overlaps its box on the next frame by a median IoU of 0.96. Objects do move: in 42% of (episode, object) pairs the box stays within IoU 0.7 of its first box all through the episode.

| Kind | Label | Frames (or pairs) that support it |
|---|---|---|
| Gripper point now | gripper at frame `j` | 1,803,846 |
| Gripper in 1 second | gripper at `j + 5` (5 frames a second) | 1,552,437 |
| Future trace | gripper at `j + 2` … `j + 10`, moving at least 5 pixels | 1,267,410 |
| Trace through the present | gripper at `j − 4` … `j + 4` | 1,364,812 |
| Object list | at least one clean name | 1,501,043 |
| Box | a clean name once in the frame, box under half the frame | 1,389,213 frames, 2,549,758 (frame, object) pairs |
| Left or right | two such boxes with an 8-pixel gap | 465,397 |
| Closer to the gripper | the gripper and two such boxes, one clearly nearer | 409,397 (by box centre; the build's rule is stricter) |
| Next move | ECoT primitive, states at `j` and `j + 3` | 1,661,359 (21% of them "stop") |

*The design.* Bridge runs at 5 frames a second, so neighbouring frames are near copies. Every kind uses one fixed grid: every second frame of an episode, from a fixed random start (about 870,000 `train` frames). Each kind takes a fixed share of its candidates on the grid, set by a first counting pass, and a frame gives at most 2 box questions and 1 question of every other kind. On the test slice the training records used 6,543 distinct frames of its 7,142 grid frames, 2.8 records per frame [measured], which suggests about 800,000 distinct frames in the full set [est].

| Kind | Question | Answer | Before the box check | After it [est from the test slice] |
|---|---|---|---|---|
| `box` | `Where is the <name>? Answer with a box.` | `[x1, y1, x2, y2]` | 750,000 | about 590,000 (78.5% pass) |
| `point` | `Where is the gripper? Answer with a point.` | `(x, y)` | 200,000 | 200,000 |
| `point_1s` | `Where will the gripper be in 1 second? Answer with a point.` | `(x, y)` | 250,000 | 250,000 |
| `trace` | `Where will the gripper go next? Answer with five points.` | 5 points, `j + 2` … `j + 10` | 250,000 | 250,000 |
| `trace_path` | `Where was the gripper 0.8 seconds ago, and where will it be 0.8 seconds from now? Answer with five points, 0.4 seconds apart.` | 5 points, `j − 4` … `j + 4` | 150,000 | 150,000 |
| `objects` | `What objects are in the scene?` | names, left to right | 100,000 | 100,000 |
| `left_right` | `In the image, is the <a> to the left or to the right of the <b>? Answer with left or right.` | `left` or `right`, half each | 180,000 | about 105,000 (58.1% pass: both boxes must) |
| `closer` | `In the image, which is closer to the gripper, the <a> or the <b>? Answer with its name.` | the nearer name; it is at most half as far from the gripper point as the other box, and at least 25 pixels nearer | 180,000 | about 120,000 (66.7% pass) |
| `move` | `How will the robot move in the next 0.6 seconds? Answer with a move.` | an ECoT primitive, as in `move down, close gripper` | 200,000 | 200,000 |
| | | | **2.26 million** | **about 1.96 million** |

Box questions get the largest share because boxes teach the vision encoder where things are, and they lose the most to the check. The gripper kinds teach where the arm is and how it moves. Object lists get the smallest share: ECoT's lists are often short or partial (one name for a busy table), and we do not check them. The move primitive comes from a fixed rule on the robot states (P3 checks it against our own states), so it is a label of what the robot did, written in the robot's own directions (forward, left, up). We take "stop" at half the rate of the other moves.

*Three more rules, from looking at the first contact sheet.* We drop a name made only of colours ("yellow") or holding a counting word ("several towels", "including blue"). We also drop a box over 10% of the frame that holds the current gripper point and reaches the top edge of the frame: such a box is most often the robot arm, which enters from the top, under an object's name ("device", "black device", "toys", "black camera"), which would make "closer to the gripper" wrong. OWLv2 does not catch all of these: it passed "black camera" on the arm. We first dropped every large box that holds the gripper point, but OWLv2 passed 89% of those, and most were real things under the gripper ("stove", "white tray", cloths, sinks) [measured, 285 boxes]. Requiring the top edge keeps those and removed 3.4% of the candidate boxes on the test slice [measured]. Last, we skip any gripper window with a jump over 50 pixels in one raw step (0.2 s; 0.4% of steps [measured]), since such jumps are mostly tracking glitches; this removed about 2% of the gripper windows.

*The box check.* Box questions and the two relation kinds rely on boxes, and every box goes through OWLv2 with the same rule as above (score at least 0.1, IoU at least 0.5); we drop a record if any of its boxes fails. A check is one (frame, name) pair, and all names of a frame go through the detector in one pass of the image encoder, which costs nearly all the time. On a laptop GPU this ran at 1.91 frames a second with 1.74 names per frame, the same speed as one name per frame [measured]. On 150 test episodes, 79.8% of the (frame, name) pairs passed, close to the 81% of the first set [measured]. The kept boxes sat on the named objects; the dropped ones were mostly real mistakes ("blue chair" on a wall, "wooden spoon" on an oven door, "white plate" on a banana, "wooden surface").

*Cost.* The full set needs about 600,000 frames checked [est: 4,909 frames for the 14,274 `train` frames of the test slice, × 122]. An 11 GB card runs OWLv2 in 16-bit at batch 2 (batch 16 ran out of memory); we expect 5–10 frames a second there [est: about 1.1 trillion operations per frame, and a third or less of the card's 16-bit peak at this small batch]. That gives about 17–33 GPU-hours, or 4–8 hours with 4 cards at once. The first part of 4,000 frames prints the real speed, so the estimate gets checked within minutes.

*A cheaper rule, measured.* "Track mode" checks each (episode, object) on 3 of its frames (first, middle, last); the object passes if most of them pass, and its other boxes keep that verdict only if they overlap (IoU 0.5) the box of the nearest checked frame that passed, so a box on an object that has moved, or one that jumped to another object, is dropped. On the same 150 episodes, track mode runs 42% of the frames (870 of 2,053). On the boxes it does not run, 95.7% of what it keeps every-frame checking also keeps, and it loses 15% of the boxes every-frame checking keeps [measured]. So it costs about 7–14 GPU-hours instead of 17–33, lets about 4% more wrong boxes through on the boxes it carries over, and keeps fewer good ones. We plan every-frame checking, and switch to track mode only if the measured speed is under about 4 frames a second.

*How it runs.* One CPU job builds one shard per frame-store chunk and a held-out shard; a rerun skips finished shards. A GPU array (24 tasks, 4 at a time) runs the detector in parts of 4,000 frames and writes each part when it finishes, so a task that hits its time limit can be resubmitted. A last CPU job applies the thresholds and writes the checked training shards to `derived/imagetext/records/d7/`, which the image-text loader reads as extra D7 shards (group A, ids `bridge-big-train/<kind>/…`, so they never clash with the first 250,000). `records/bridge_big/index.json` lists the shards and their counts. The held-out shard goes to `records/d7_heldout/`, out of the loader's glob, because the stage-2a gate scores only the index's held-out rows; a later gate can read it on purpose.

**Web sources.**
- **Cauldron sets (R13, R14, R17):** their question-answer turns are kept unchanged, with The Cauldron's prompt wording. Rows with more than one image are skipped.
- **SAT (R16):** `<question>\nOptions: <a>, <b>.\nAnswer with one of the options.`, with the options in a fixed random order (the card asks for this). About 100,000 of the 127,405 questions are kept, picked by a fixed hash of the row number. Consecutive questions about the same image (up to 8) share one record.
- **Visual Genome (R15):** box records hold up to 3 region descriptions each, picked at random with overlap (IoU) below 0.5, from regions that cover 0.5% to 80% of the image, are at least 8 pixels wide and high, and are a name rather than a sentence (1 to 12 words, no "is", "are" and similar). Every image gives one box record and a fixed 39% a second one. Point records, for a fixed 52% of images, hold up to 3 objects whose name is unique in the image and that cover 0.25% to 80% of it. An image whose real aspect ratio differs by more than 2% from the size `image_data.json` lists gets no records, because the coordinates refer to that size.

**Varied robot scenes (group F, D9).** Almost all of our robot-scene grounding comes from Bridge, so the vision encoder sees roughly 24 rooms, one robot and one camera height. Group F adds scenes that are not Bridge. The code is `p12_robot_download.py` (download only, so it can run on a machine with internet and no spare CPUs) and `p12_robot_build.py`.
- **RoboPoint (R18).** Synthetic kitchens with cabinets, drawers, shelves and appliances, rendered from many camera angles, with one object or area marked by a red rectangle. `object_ref` asks for points on an object in some relation to the marked one ("to the left of", "beside"); `region_ref` asks for points in free space ("on", "to the right of"). We take only part 00 of each archive: the parts are pieces of one gzip stream, so part 00 is a fixed, evenly mixed third, which the build reads as a stream and never unpacks to disk. The questions about one image share a record. RoboPoint's LVIS, LLaVA and VQA parts hold web photos, so we skip them.
- **RefSpatial simulator (R19).** Cluttered tabletops rendered in Blender from about 3,000 object models. Points on objects named by order, size or position ("the third shortest object"), and points in free space between or around objects. Each image has about 40 questions, many of them the same question in other words, so we keep a fixed random 10, 5 per record.
- **LIBERO-90 (R20).** A simulated Franka arm in about 20 kitchen, living-room and study scenes. The release stores the simulator's segmentation mask for every frame, so the boxes come straight from the masks, exact and with no detector: object boxes (up to 3 per record, names unique in the frame, box under half the frame, at least 40 visible pixels), the gripper as a point (the centre of its mask), five-point gripper traces (+0.4 to +2.0 s, moving at least 5 pixels) and object lists, with the same question templates as D7. We use one frame per second of each episode, from a fixed random start, and rewrite asset names that read badly ("akita black bowl" → "black bowl", "chefmate 8 frypan" → "frying pan").
- **Text.** Points are written on the 0–1000 grid like every other source; RoboPoint and RefSpatial give fractions of the image, so `x = round(1000 · fx)`. We replace their format sentence ("Your answer should be formatted as a list of tuples …") with `Answer with a point.` or `Answer with points.`, and keep at most 8 points per answer, without duplicates.
- **Near-duplicates.** Within each source, the build drops an image whose hash lies within 2 bits of one it already kept. RoboPoint renders one scene and camera several times with a different object marked, and those differ only in the thin red box, so up to 4 images may share a hash there; at that cap about 90% of the part-00 images stay [est from the scene and camera names in the question file]. In the laptop test the rule dropped 6% of RefSpatial images and 29% of LIBERO frames (LIBERO's demonstrations of one task start from nearly the same scene).
- **The share of group F (our proposal).** Robot-scene grounding is to be about 55–60% of the image-text draws, split about 2/3 Bridge and 1/3 group F. Bridge stays the larger part because the test scenes are Bridge-like; a third is enough to show the vision encoder other robots, cameras and rooms without pulling it away from them. Stage 2a and 2b together draw about 4.4 million image-text examples, so a 19% share for group F is about 0.84 million draws, about 2.7 passes over its 315,000 records: enough to learn from each scene, not so many that it memorises them. The sampler draws records evenly within a group, which gives RoboPoint about 53%, RefSpatial about 32% and LIBERO about 14% of the group: most weight on the most varied scenes, least on LIBERO's 20 scenes.
- **Splits.** Every group-F record is `train`; the stage-2a gate uses none of them.

**Held-out sets for the stage-2a gate** (evaluation.md, stage 2).
- **VQAv2:** The Cauldron holds only the VQAv2 training split, so the held-out set is a fixed 1-in-83 hash slice of its images: about 1,000 images and 5,300 questions, never trained on. Scores on it are not comparable with published VQAv2 numbers: each question has one answer here, not ten, and it is a slice of the training split.
- **The same photo in other sources.** COCO photos appear in VQAv2, A-OKVQA, Visual7W, VSR, Localized Narratives and Visual Genome, stored as different files. Any training record in those sources whose image hash is within 4 bits of a held-out VQAv2 image's is marked `excluded`.
- **Bridge:** 1,000 box questions and 500 each of object lists, gripper points and traces, built the same way from `val` episodes. The large set adds its own held-out shard from `val`: 2,000 box questions and 500 of each other kind (6,000 before the box check), in `records/d7_heldout/`.

- **Checks:**
  1. Every download has the size the Hub or the server lists. The licences, commits and checksums are in `manifest.json`.
  2. Every build task finished, record ids are unique, and the counts are within 10% of the table above.
  3. No D7 training record comes from a `val` or `test_env` episode, and no held-out record from a `train` one.
  4. Every coordinate in every answer is on the 0–1000 grid, with `x1 ≤ x2` and `y1 ≤ y2`.
  5. The loader reads 2,000 random records, each with a 256 × 256 image and a non-empty answer.
  6. Look at the Bridge sheet (24 records with their answers drawn on the frames) and one sheet of 20 records per group.
  7. Look at the second-detector sheet (48 kept and 48 dropped Bridge boxes): kept boxes should sit on the named object, dropped ones should be wrong or badly off. At least half of the training box questions must pass.
  8. Large Bridge set: training records only from `train` episodes and held-out ones only from `val`; unique ids; every coordinate on the grid with the right number of points; each kind within 5% of its target; enough candidates on the grid for every target; every (frame, name) pair checked. Look at its sheet (45 records with the answers drawn) and at the box-check sheet (48 kept, 48 dropped).

### P13. Reasoning dataset (stage 4)

The full spec is in [reasoning.md](reasoning.md); the pilot is in [pilots/2026-12-21-reasoning-pilot.md](pilots/2026-12-21-reasoning-pilot.md).

- **Input:** the frame store and episode table (D1, D2), the ECoT labels (R2), the steering labels (R3), the P14 sessions table (D20), OWLv2 (as in P12), and the labeller R21.
- **Chains:** `p13_chains.py` joins episodes that follow one another in a recording session with a "continuous" link (the arm did not move across the gap) and different instructions, at most 4 per chain. An image test catches a scene reset by hand. Every other episode is a chain of one. The first version joined consecutive ECoT episode ids instead; those are shuffled within each session, so we dropped that rule (reasoning.md, section 2).
- **Keyframes and hints:** `p13_keyframes.py` puts a task step every 8 frames (1.6 s) and a motion step every 4 (0.8 s). It collects ECoT's plan, subtask and move primitives, the steering subtask, and the gripper's point, state and future path. `p13_detect.py --pass hints` checks every ECoT box with OWLv2 and looks for names without a box.
- **Labelling:** `p13_label.py run` sends one request per chain to R21. A request holds the frames, the hints and a fixed prompt with π1's description of each field. The reply is JSON with no coordinates, which our code fills from the detector and the gripper track. The client runs at most 4 requests at once, backs off on errors, stops when failures pile up, and can resume. A reply that fails the format check goes back once with its problems. Two modes: thinking off, and thinking on with a 2,048-token budget.
- **Output:** `p13_check.py --run <mode>` writes `derived/reason/label-<mode>/reasoning.parquet` (D10), `quality.json` and two sheets of 10 keyframes with their text. `p13_compare.py` writes one page with both modes side by side.
- **Checks:**
  1. Every chain has a reply that passes `reason_format.validate`, or is counted as dropped; at least 90% must pass.
  2. Every point is on the 0–1000 grid, and we report the share of object mentions that got a point from the detector, from the gripper track, or none.
  3. No plan step disappears or reopens across a chain, including across episodes.
  4. The subtask's verb agrees with the steering and ECoT subtasks, and the motion text's directions with ECoT's move primitives (reported, not gated).
  5. Field lengths in words and in Qwen3 tokens stay inside the limits of reasoning.md, section 1.3.
  6. Tokens, request time and cost per episode come from the endpoint's usage fields and are projected to the full run.
  7. Look at the sheets and the side-by-side page, and read at least 20 keyframes before any full run.

### Summary

| Step | Where | Time [est] | New disk [est] |
|---|---|---|---|
| P0 setup | login machine | 1 h | 15–25 GB (environments) |
| P1 download | login machine | under 1 h | about 28 GB |
| P2 format checks | laptop, 11 GB-card job | under 1 h | none |
| P3 join | laptop | under 30 min | under 0.1 GB |
| P4 JPEG store | 11 GB-card jobs (CPU) | about 30 min wall | 30–38 GB (then −11.34 GB of videos) |
| P5 splits | laptop | 1–2 h | none |
| P6 statistics | laptop or CPU job | minutes | none |
| P7 labels and text embeddings | CPU job, 11 GB-card job | under 1 h | under 2 GB |
| P8 latent cache | 11 GB-card jobs | 0.6–1.5 GPU-h | about 10.4 GB |
| P9 loader test | 11 GB-card job | 15 min | none |
| P10 rollouts | 11 GB-card jobs | 1–3 GPU-h | about 2.6 GB |
| P11 scripted labels (if needed) | CPU job, laptop | minutes plus about 2 h of labelling | negligible |
| P12 image-text mix | CPU jobs; one 71 GB GPU-slice job for the second detector | download 1–2 h, build under 1 h, detector 15–25 min | about 76 GB at the peak, about 12 GB after clean-up |
| P12 Bridge grounding, large | one CPU job; a GPU array on 11 GB cards for the box check | build 15–25 min; check 17–33 GPU-h, 4–8 h wall on 4 cards | under 0.5 GB |
| P12 group F (varied robot scenes) | download on the login machine; one CPU job of 8 cores | download 1–3 h, build under 1 h | about 106 GB at the peak, about 5 GB after clean-up |
| P13 reasoning dataset | one 11 GB-card job for the detector; labelling as a CPU job or on the login machine (network-bound) | detector 1–2 h; labelling in the pilot report | under 1 GB |

---

## 4. The label join

### 4.1 Why it is needed

Three files describe the same Bridge episodes, and none of them shares an identifier with the others in a usable way:

- The **IPEC copy** (R1) has the images, states and actions, ordered by an `episode_index` from 0 to 53,191. It does not store the original file name or episode id [measured].
- The **ECoT labels** (R2) are keyed by the original file path and episode id, for example `bridge_data_v1/berkeley/toykitchen1/put_small_spoon_from_basket_to_tray/train/out.npy`, episode 1. They store no actions or states, only labels such as one move primitive per raw step.
- The **steering labels** (R3) are keyed by their own index, `traj_idx`, from 0 to 53,191, and come with a map from `traj_idx` to (file path, episode id).

So steering connects to ECoT directly through the map. The hard part is connecting IPEC to either of them. The obvious shortcut fails: IPEC's `episode_index` equals the steering `traj_idx` for only 3.2% of episodes [measured]. The two orders are almost the same (correlation 0.9998) but locally shuffled, by up to 720 positions in the research sample, probably by the way the original files were interleaved when the dataset was built [est].

The join also gives two things that have nothing to do with labels: the **scene name** (needed for the held-out scenes) and whether an episode is **scripted** (read from the path). That is why the join gates the splits, not only the stage-4 labels.

### 4.2 How it works

The join proceeds in steps, each narrowing the candidates.

**Step 1: candidates by instruction and length.** For each IPEC episode, the candidates are the ECoT training episodes with the same instruction and the same length. Lengths differ by two between the copies: IPEC length `L` equals ECoT `n_steps − 2`, because IPEC dropped the first and last raw step. The multiset of (instruction, length) pairs is identical on both sides [measured], which shows the two sets contain the same episodes. But this pair alone is unique for only 41.8% of episodes; ambiguous groups have a median of 135 candidates, and the empty-instruction group has 7,126 [measured].

**Step 2: a motion fingerprint.** ECoT computed its move primitives from the original states by a fixed rule. We apply the same rule to the IPEC states and compare:
- For each IPEC frame `j`, take the 7 state numbers (position, orientation and gripper opening; the padding number is skipped) at frames `j` and `j+3`, and compute the difference.
- If the position part of the difference has a summed absolute size over 0.09, scale it down to 0.09. Divide the rotation part by 10.
- Each number above +0.03 or below −0.03 names a direction ("forward", "left", "up", "tilt", "rotate clockwise", "close gripper", and so on), and the names are joined into a primitive such as "move forward left". If nothing passes, the primitive is "stop".
- This gives `L − 3` primitives for frames `j = 0 … L − 4`.

Because IPEC frame `j` is raw step `j + 1` (section 4.6), IPEC primitive `j` should equal ECoT primitive `j + 1`. For the true match the agreement is 100%. Shifting by one step either way drops it to about 59% [measured], which is both the fingerprint's strength and the proof of the offset.

**Step 3: tie-break by position.** If more than one candidate matches perfectly (0.7% of the sample), keep the candidate whose steering `traj_idx` lies near the IPEC `episode_index`. The window is centred on the local offset: the median of `traj_idx − episode_index` over uniquely matched episodes with nearby indices, plus or minus a margin (proposed: 300).

**Step 4: one label per episode.** Assign unique matches first. Remove the assigned ECoT keys from every other candidate list, then resolve the rest again. No ECoT key is ever given to two IPEC episodes.

### 4.3 The 4% test

On 2,153 random IPEC episodes, the research run found exactly one perfect fingerprint match for 99.3%. The 15 ties all had exactly one candidate inside a ±720 window, for 2,153 of 2,153 matched. By group: 99.5% unique among episodes with an instruction and 98.8% among those without [measured].

### 4.4 Output

`derived/join/ipec_to_ecot.parquet`, one row per IPEC episode:
- `ep` (IPEC episode index), `ecot_path` (stored relative to the dataset's own root folder, section 9.2), `ecot_episode_id`, `traj_idx`;
- `n_candidates`, `best_score`, `second_best_score`, `n_perfect`;
- `resolution`, one of `unique`, `window`, `assigned`, `unmatched`;
- `score_offset0`, `score_offset1`, `score_offset2` for the chosen candidate;
- `src` (`bridge_teleop` or `bridge_scripted`, from `scripted` in the path).

### 4.5 Known weak points of the research version, and the strict rules that fix them

The research scripts (`join4.py` and `ties.py`) proved that the idea works, but they are not safe to run as they are:

| Weak point in the research scripts | Why it matters | Strict rule |
|---|---|---|
| The best score was taken without requiring it to be perfect, and no score was saved. | The "100% match" result cannot be re-checked from the saved output. A true match could also score just below 1.0 if a number sits right on the 0.03 threshold and the two copies round it differently. | **Record the best and second-best score for every episode. Require a perfect fingerprint match (score 1.0).** Count the episodes whose best score is at least 0.95 but not 1.0, and report them, so any loss from rounding is visible. |
| An empty fingerprint (an episode shorter than 4 frames) scored 1.0 against every candidate. | It would "match" anything. | An episode with an empty fingerprint cannot be matched. The 27 such episodes (66 frames) [measured] are dropped. |
| Python's `zip` silently stops at the shorter list. | A truncated ECoT list could produce a false 1.0. | **Assert equal lengths:** the ECoT primitive list has exactly `L + 2` entries, and exactly `L − 3` are compared. |
| The tie-break window of ±720 equals the largest offset seen in the sample. | The full dataset will contain larger offsets. | A window around the local median offset (section 4.2, step 3). |
| Ties were only printed, not assigned; one ECoT key could be used twice. | Two IPEC episodes could receive the same labels. | **Each label is used once** (section 4.2, step 4). |
| Candidates were scored pair by pair. | Slow in the 7,126-member empty-instruction group. | Look up each IPEC fingerprint in a hash table keyed on (instruction, length, primitive list). |

### 4.6 The one-step offset between frames and labels

**The rule: IPEC frame `j` is raw step `j + 1`.** It follows from `L = n_steps − 2`: the IPEC copy dropped the first and last raw step of every episode, and the fingerprint test above confirms it on every matched episode. So for IPEC frame `j`, read:

| Label | Index to read |
|---|---|
| ECoT `move_primitive`, `reasoning`, `gripper_position`, `bboxes` | `j + 1` |
| Steering `step_to_subtask_dict[traj_idx]` | `str(j + 1)` |

The labels of raw step 0 and of the last raw step are never used.

ECoT's own training code paired its frames with labels one step too early. Copying that code would shift every label by one frame.

**Unit tests:**
- IPEC episode 0, frame 5, must give the steering subtask "Grasp the spoon in the basket" and the ECoT primitive "close gripper". Frame 0 must give "Reach for the spoon in the basket" [measured].
- The fingerprint proves that the **states** line up, not that the **images** do. On 20 episodes, find the frame where the gripper state closes and check in the image strip that the gripper closes on that frame.

### 4.7 Episodes that do not match

- An unmatched episode is **dropped from everything**, including stages 1–3, which need no labels. This keeps one episode table for the whole project.
- The list of unmatched episode indices is committed as `unmatched.csv`.
- If more than 0.5% of episodes (more than 266) are unmatched, stop and look before going further. The fallback is the 132 GB TensorFlow Datasets copy of Bridge, which keeps the original file names.

### 4.8 Checks after the full join

1. Every matched row has `score_offset1 == 1.0`, and the median of `score_offset0` and `score_offset2` is about 0.59. This is the offset proof, run on every episode.
2. No ECoT key is assigned twice.
3. 38,454 IPEC episodes map to a steering-labelled `traj_idx`, minus any dropped.
4. 8,674 rows have `src = bridge_scripted` [measured].
5. At least 99.5% of episodes match [est]; the near-miss count from section 4.5 is reported.

---

## 5. Text and label formats for stages 4 and 5

> **Replaced on 21 December 2026.** Stage 4 now uses π1's full reasoning fields from our own labelled dataset (step P13; [decisions.md](decisions.md), section 11), and stage 5 a value expert trained with the policy (architecture.md, section 9). Sections 5.3 to 5.5 describe the old plan. Their rules that still hold: offline action measures never use label text, and the value model never sees reasoning text or FAST tokens. The reward and the 201 bins of section 5.5 carry over to the value expert.

### 5.1 The example used throughout

- **IPEC episode 0**, instruction "put small spoon from basket to tray", `L = 26` frames (ECoT `n_steps = 28`), ECoT key `bridge_data_v1/berkeley/toykitchen1/put_small_spoon_from_basket_to_tray/train/out.npy` episode 1, steering `traj_idx` 0 [measured].
- **Frame 5** (raw step 6):
  - state = [0.3221, 0.1193, 0.0377, 0.3763, −0.2165, 0.4029, 0, 0.9914]
  - action = [−0.0012, 0.0005, −0.0145, 0.0031, 0.0097, 0.0058, 1]
  - steering subtask at raw step 6: "Grasp the spoon in the basket"

### 5.2 The base sequence (stage 2, for reference)

```
<64 image tokens> Task: put small spoon from basket to tray\n <state token>
```

The 64 image tokens come from the vision encoder's 256 patch tokens, merged 2 × 2 by the projector. The model then predicts the 8-action chunk `action[5 : 13]` in two ways: the action network predicts it by flow matching, and the language model predicts it as FAST tokens through its own small output head (decisions.md section 3). The FAST tokens are not written as text in the sequence and need no delimiter words.

### 5.3 Stage 4: one `Subtask:` field

```
<64 image tokens> Task: put small spoon from basket to tray\n <state token>
Subtask: grasp the spoon in the basket\n
<FAST tokens>
```

- **Label source.** The steering subtask at raw step `j + 1`. Cleaning: lowercase the whole string; remove a leading `Subtask:` or a leading number such as `1.`; strip the trailing period.
- **Fallback.** 206 instruction episodes have no steering label. For 172 of them, use the cleaned ECoT subtask at raw step `j + 1`, but only if it is not just a list of movement words ("move down", "close the gripper", and so on). The other 34 have no subtask; they train with the field absent [measured].
- **Loss.** The text loss falls only on the subtask tokens.
- **Dropout.** The field is removed with probability 0.5, so the model also works without it. With probability 0.2 it is replaced by the label from 4 frames earlier, so that slightly stale text at test time is normal.
- **Refresh at test time.** The model writes a new subtask every 4 steps, each time it plans a new action chunk.
- **What the text-quality gate uses.** The decoded subtask is compared with the label on `val` frames; an exact match on at least 60% of them is the pass bar.
- **Measuring actions.** Offline action errors in stage 4 are always computed with the model's own decoded text or with the text dropped, never with the label text.
- **Never seen by the value model** (section 5.5).
- **Worked example (frame 5).** Label `grasp the spoon in the basket`, source `steer`. Targets: the subtask tokens, the FAST tokens of `action[5 : 13]`, and the same chunk for the action network.

### 5.4 Later, if wanted: the motion text

The current plan does not use this field. Its rules are kept here so it can be added later without new research. It is computed by `motion.py` from the actions alone, so it covers every frame.

**Format, added after the subtask:**
```
Motion: <hand>; <motion phrase>\n
```

**Rules:**
- **Window.** The phrase describes frames `t … t+4`: the sum of up to 5 actions, which equals the distance actually moved. Angles are wrapped to −180° … 180°. Near the end of an episode the window is shorter and still describes the true remaining motion.
- **Directions.** +x is forward, +y is left, +z is up (metres). Positive roll is "tilt left", positive pitch is "tilt back", positive yaw is "counterclockwise" seen from above. The roll and pitch words come from a small-angle derivation and must be checked by eye on 20 windows before use.
- **Hand phrase.** `gripper open` if the previous frame's gripper action is above 0.5, otherwise `gripper closed` (frame 0 uses its own action).
- **Compact phrase (the one to use).** At most 2 movement terms of at least 1 cm, the largest ones, written in the order forward/back, up/down, left/right, as in `move down 10, left 1 cm`. At most 1 rotation term of at least 10°, the largest, rounded to 5°, as in `rotate ccw 20 deg` or `tilt right 15 deg`. A gripper phrase only if the gripper command changes between frame `t−1` and frame `t+4` (`close gripper` or `open gripper`). If nothing is left: `hold still` (about 3.3% of windows [measured]). About 12 tokens on average, 18 at the 95th percentile [measured].
- **Full phrase (training-only, if ever).** Every non-zero centimetre term; yaw shown from 5°; roll and pitch from 7.5°; `keep gripper open|closed` when the gripper does not change.
- **Dropout with both fields.** Draw k from {0, 1, 2} and drop the last k fields: one third full, one third subtask only, one third no text.
- **Rules that must hold if it is added.**
  - The motion text is a summary of the very actions the model is asked to predict. Offline action errors must therefore use decoded or dropped text, never the label text, or they measure copying.
  - The value model never sees it, because it would reveal the action.
- **Worked example (frame 5).** `Motion: gripper open; move down 3 cm, close gripper` [measured].

### 5.5 Stage 5

**No new prompt text.** The prompt is the same as in stage 4. Two extra inputs go only to the action network, as numbers added to its tokens, never as text: the advantage rank `q` and the source tag `src` ∈ {`bridge_teleop`, `bridge_scripted`, `sim_rollout`, `null`}. A tag written into the prompt would leak into everything the language model computes, including what the value model reads.

**What the value model sees:** image, task prompt, state and the source tag. It never sees the subtask text, the motion text or the FAST tokens, because each of them reveals the action.

**Value target (version 1, from whole-episode returns).**
- Reward is −1 per step, 0 at a successful end, and −60 at a failure. The return from frame `t` is the sum of rewards to the end.
- The return is divided by 120 and clipped to −1 … 0, giving `g`.
- The target is spread over 201 evenly spaced bins on −1 … 0 (spacing 0.005), putting weight on the two bins nearest `g`.

**Advantage and rank.**
- The advantage over 5 steps is the sum of the next 5 rewards divided by 120, plus the value 5 frames later, minus the value now.
- The rank `r` is the position of a frame's advantage among all frames of the same source (and, for simulator data, the same task), scaled to 0 … 1.
- Cross-fitting: two value models, each trained on one fold and used to label the other, so no frame is labelled by a model that trained on it.
- During training, `q` is drawn from the rank: with probability 0.25 it is 0; otherwise it is a random fraction of `r`.
- **A shuffled-rank control run,** an ablation for later, would get the same `q` values randomly permuted among frames of the same source, so it sees the same numbers with the link to action quality broken.

**Stored per frame after labelling:** `g`, advantage, rank `r`, fold. Teleoperated episodes without an instruction are not in stage 5.

**Worked example (frame 5 of episode 0).** It is a successful teleoperated episode with 26 frames. From frame 5 the return is −(26 − 1 − 5) = −20, so `g` = −20 / 120 = −0.1667. Its bin position is (−0.1667 + 1) / 0.005 = 166.67, so bin 166 gets weight 0.33 and bin 167 gets 0.67.

For contrast, a simulator episode that times out at 60 steps, seen from step 10: the return is −49 − 60 = −109, so `g` = −0.908.

---

## 6. Episode accounting

### 6.1 The whole dataset before splits [measured]

| Group | Episodes | Frames | Mean length |
|---|---|---|---|
| All IPEC episodes (all are from the original training split) | 53,192 | 1,893,026 | 35.6 |
| Teleoperated | 44,518 | 1,502,105 | 33.7 |
| …with an instruction | 38,660 | 1,305,714 | 33.8 |
| …with a steering subtask | 38,454 | 1,298,818 | 33.8 |
| …with any subtask (steering or ECoT fallback) | 38,626 | about 1.30M | |
| …with an instruction but no subtask label | 34 | 1,248 | 36.7 |
| Teleoperated without an instruction | 5,858 | 196,391 | 33.5 |
| Scripted (none has an instruction) | 8,674 | 390,921 | 45.1 |
| Too short to fingerprint (fewer than 4 frames) | 27 | 66 | 2.4 |

### 6.2 Who is left out, and why

- **Episodes without an instruction (14,532, 27%)** stay out of stages 1–4 (decisions.md section 2). The published Bridge results that set the stage-2 pass bar trained on instruction episodes, and an empty-prompt group would add a second, different kind of input for little gain. ECoT's machine-invented task text is never used as an instruction.
  - The **5,858 teleoperated** ones are not used for actions. Their frames do feed the image questions (section 7, which reads all train episodes). In stage 5 they have no task to compare speeds within.
  - The **8,674 scripted** ones feed the image questions too. For actions or the value model, they are used only if the stage-5 value model needs more variety, after step P11.
- **Unmatched episodes** are dropped from everything (section 4.7).
- **`test_env` (2,523 episodes, 79,675 frames)** never trains anything. It is used for the out-of-distribution action error.
- **`val` (about 2,027 episodes)** never trains anything.

### 6.3 What each stage uses [est after splits]

Training-split estimates: the 38,660 instruction episodes, minus about 2,513 in `test_env`, then minus 4% for `val`, give about 34,700 episodes and about 1.18M frames.

| Stage | What it trains on | Episodes | Frames | Samples seen (steps × batch) |
|---|---|---|---|---|
| 1 tiny policy | Instruction episodes, training split | about 34,700 | about 1.18M | 5,000 × 256 = 1.28M per run, about 1.1 passes |
| 2a image-text only | The image-text mix alone, no robot data | — | — | 2,000 × 256 = 512,000 image-text examples since 21 December (decisions.md, section 8); 7,000 × 256 before |
| 2b base model | The same set, plus the image-text mix (on every step since 21 December, decisions.md, section 8; the image-text figures in this row are the old every-other-step ones) | about 34,700 | about 1.18M | 1.28M for the first 5,000 steps; 5.12M to 12.8M if continued to 20,000 to 50,000 steps, about 4 to 11 passes [est]. Image-text: a batch of 256 on every other step, so 2.56M draws over 20,000 steps, about 3 passes over the mix [our arithmetic] |
| 3 the 2b run with video | The stage-2b set in the same order; the video loss on the latent subset, about 9,000 of the stage-2 episodes | about 34,700 (about 9,000 with video) | about 1.18M (about 300,000 with video, plus a validation slice) | as in 2b, step for step |
| 4 reasoning, in the joint run (old plan: a subtask fine-tune) | The stage-2 set; reasoning text on the labelled chains (step P13), dropped on about half the samples | about 34,700 in v1 | about 1.18M | as the joint run |
| 5 value expert, in the v2 joint run (old plan: a value head, then a policy fine-tune) | The v2 robot set (all successes) plus the practice runs; scripted episodes only if needed | v2's set + about 2,400 or more | as v2 + up to 144,000 | as the joint run |
| Validation (all stages) | `val` with an instruction | about 1,446 | about 49,000 | |

**A check on whether stage 5 has a signal.** The advantage idea needs episodes of the same task to vary in length. Over the 399 instructions with at least 5 episodes (17,547 episodes), the median spread of episode length (standard deviation divided by mean) is 0.131 [measured], just above the 0.1 level below which differences are mostly noise. It is rechecked on the frozen splits before any stage-5 compute is spent.

---

## 7. The simulator rollout dataset

### 7.1 Tasks

Rollouts are collected only on these **8 practice tasks**, all on the ManiSkill 3 copy:

| # | Instruction | Scene |
|---|---|---|
| 1 | put the carrot on the towel | flat table |
| 2 | put the spoon on the plate | flat table |
| 4 | put the eggplant on the towel | flat table |
| 5 | put the green block on the plate | flat table |
| 9 | put the sponge on the plate | flat table |
| 13 | put the spoon on the plate (carrot also present) | flat table |
| 20 | put the carrot into the yellow basket | sink |
| 25 | pick up the carrot | flat table |

Several tasks from earlier drafts are deliberately left out: those that are a standard test task with one extra object or a rotation (carrot on plate with a towel present; the standard block stack with rotated blocks; carrot near the plate), every LADDER chain, and our own chains that reuse a test pair.

### 7.2 Task classes and the one committed task list

One committed file, `task_registry.yaml`, lists every simulator task with its class. The rollout collector, the evaluation code and the training loader all read **this same file**.

| Class | Contents | Rollouts for training | Used for |
|---|---|---|---|
| `test` | The 4 standard tasks (in both simulators, at any layout); our test single-step tasks 3, 6, 7, 8, 10, 12, 14, 15, 17, 18, 19, 21, 23, 24 and 26; all 54 LADDER SimplerEnv-Long tasks; our chains C1, C2, C5, C6, C8 and C9; the instruction-check scenes (evaluation.md section 4.9) | never | testing only |
| `practice` | The 8 tasks in section 7.1 | yes, layouts 1100 and up only | rollouts; tuning on layouts 1000–1099 (the **dev split**) |
| `value_holdout` | "put the sponge on the towel" and "put the spoon into the yellow basket" | never | checking that the value model works on tasks it never saw. Neither collection nor any test suite may use them |

**Layout numbers.** Test tasks use layouts 0–999. Practice layouts 1000–1099 form the dev split, on which every tuning choice is made (for example which `q` to use at test time). Rollouts are collected **only from layouts numbered 1100 and up**, so tuning never happens on episodes the policy or the value model trained on.

**Allowed changes on practice tasks only:**
- lighting at ×0.75 or ×1.5;
- 1 or 2 extra objects drawn only from {sprite can, fanta can, redbull can, sponge};
- object start positions spread up to 7.5 cm either way, and rotation within ±30°.

**Never in practice:** camera changes, the background removed or swapped, reworded instructions, other target objects, larger pose ranges, and the **test objects** (apple, orange, coke can, pepsi can, 7up can, blue bottle, YCB banana), whether as the object to move or as a distractor. These are test conditions.

**How the rule is enforced:**
- The collector refuses to start unless the task's class is `practice`, the layout number is at least 1100, no object in the scene is on the test-object list, and every change is in the allowed set at an allowed level.
- A unit test asks the collector to collect a `test` task and a `value_holdout` task; both must fail.
- Every rollout episode stores the hash of `task_registry.yaml`. The training loader refuses any episode whose task is not `practice`, whose layout is below 1100, or whose hash does not match the current file.
- The value hold-out rollouts are written to a separate folder that no training loader reads.

### 7.3 Policies and noise (proposed)

The plan collects about 2,400 episodes, against about 8,300 in earlier drafts. The split below scales the earlier design down and is a proposal, not a decision:

- **Policies:** three v1 checkpoints (decisions.md, section 12): plain 2b, 2b plus video, and the reasoning run if it exists, otherwise an earlier 2b checkpoint.
- **Noise:** Gaussian noise of 0, 0.15 or 0.3 times the Bridge action standard deviation, added to each executed action.
- **Pilot:** 10 episodes per (checkpoint, noise level, task): 3 × 3 × 8 × 10 = **720 episodes**.
- **Main collection:** for each task, choose the cells with 20–70% success (mixed outcomes teach the value model most) and collect 210 more episodes per task: **1,680 episodes**. If no cell reaches that range, use the closest ones and record it. Pilot episodes are kept, marked `phase=pilot`.
- **Total: 2,400 episodes.**
- **Step limit:** 60 steps for every task, including the sink task, matching the value model's 60-step horizon. (Sink test tasks run 120 steps at test time, beyond the horizon the value labels saw. This is noted, not fixed.)
- **Value hold-out set (proposal):** 50 episodes on each of the 2 hold-out tasks from the final v1 policy, for checking only.

### 7.4 What is stored at each step

The same Parquet layout as the Bridge store, plus simulator columns:

| Column | Content |
|---|---|
| `observation.images.image_0` | JPEG at quality 90, 256 × 256, resized from the 640 × 480 render by the same function as the policy uses |
| `observation.state` | 8 numbers in the Bridge layout, through a converter (see below) |
| `action` | The **executed** 7-number action in the Bridge convention (gripper 1 = open, 0 = closed), after noise |
| `policy.action` | The action before noise |
| `policy.chunk` | The planned 8 × 7 chunk |
| `sim.ee_pose_base` | Gripper pose relative to the robot base (7 numbers) |
| `sim.qpos` | Joint positions |
| `sim.ctrl_target` | The controller's target pose |
| `sim.obj_pose`, `sim.obj_vel` | Each object's pose and velocity |
| `sim.is_grasped` | Whether each object is held |
| `sim.contact_src_tgt`, `sim.contact_src_table` | Contact flags |
| `sim.goal_flags` | One flag per goal condition |
| `success_step` | Whether the task counts as done at this step |

**About the state.** The Bridge state uses a specific orientation convention, measured relative to a top-down pose. The simulator reports poses differently, so a converter is needed. It is stored with `state_convention_verified = false` until a replay test passes.

**Per episode:** episode id, `src = sim_rollout`, task, layout number, random seed, checkpoint id, noise level, phase, registry hash, `success`, first success step, length, failure type (never grasped; dropped in transit; placed off target; wrong object moved; target knocked; object off the table; still holding at timeout; success undone), software versions, and the simulator's full starting state saved separately for exact replay.

### 7.5 Format

The same per-episode Parquet layout as `bridge_jpeg`, in `datasets/sim_rollouts/`, so one loader serves both. Statistics are never recomputed from simulator data (step P6).

### 7.6 Size, time and checks

- **Size:** 2,400 episodes × at most 60 frames × about 17 KB ≈ 2.4 GB of images, plus about 0.15 GB of states and saved starting states ≈ **about 2.6 GB** [est].
- **Time:** about 2,900 episodes per hour on one 11 GB card, so about 1 GPU-hour, or 3 if three times slower [est].
- **Checks:**
  1. At least 95% of executed action values fall inside the Bridge 1st–99th percentile range. This catches unit and sign errors.
  2. Success per selected cell lies in 20–70%.
  3. Replaying the saved starting state with the stored actions reproduces the outcome in at least 90% of 50 episodes. (Results on CPU and GPU can differ slightly.)
  4. The failure-type counts are reported.
  5. The registry unit test of section 7.2 passes.

---

## 8. What is committed to this repository

**May be committed:**
- code: the join, the label builders, `motion.py`, the loaders, the simulator tasks and the collector;
- configuration files and `task_registry.yaml`;
- `env_map.csv`;
- small tables that hold only identifiers or numbers we produced:
  - `ipec_to_ecot.parquet` (episode indices, relative paths, ids and scores; a few MB);
  - `unmatched.csv`, `splits.json`, `stats.json`;
  - `scripted_success.parquet`, if built (our own hand labels and rule outputs);
  - per-episode test results;
- documents, and figures made from Bridge or simulator frames.

**Never committed:**
- any dataset: images, videos, latents, frame Parquet files, rollouts;
- any label text from ECoT or the steering files, including the `subtask` column built from them. The steering labels have no licence;
- anything with personal data, including any RoboArena metadata;
- model checkpoints (published separately, with a licence note, if at all);
- logs, tokens, credentials and environment files;
- any file larger than 5 MB.

**Enforcement:**
- `.gitignore` covers `datasets/`, `raw/`, `derived/**/*.json`, `logs/`, `*.npy`, `*.mp4`, `*.jpg`, `*.ckpt`, `*.pt` and `.env`.
- A pre-commit hook rejects files over 5 MB and searches staged text for email addresses with a regular expression (`[\w.+-]+@[\w-]+\.[\w.]+`); any hit blocks the commit.

---

## 9. Hygiene for a public repository

### 9.1 Licences

| Item | Licence | What it means here |
|---|---|---|
| BridgeData V2 (R1, O2) | CC BY 4.0 for the data; the IPEC card says Apache-2.0 | Allowed with attribution; cite it. Our packed copy is public with that attribution (section 15). |
| ECoT labels (R2) | MIT | Usable. The text was generated by Google's Gemini; Gemini's terms may restrict using its output to train competing models [unchecked]. We do not redistribute the text. |
| Steering labels (R3) | **No licence stated** | Normal copyright applies by default, so research use only, cited, and never committed or uploaded in any form, including derived text. |
| ManiSkill Bridge assets (R7) | **Sources disagree** (section 9.3); treated as CC BY-NC 4.0 | **No commercial use.** Our rollouts are renders of these assets, so they are treated as non-commercial too. If model weights are ever released, say that they were trained partly on such renders. |
| SimplerEnv code; ManiSkill2 real-to-sim assets (R8) | MIT; Apache-2.0 | Free to use. |
| LADDER (R9) | MIT; its assets keep their own licences | Check each asset before redistributing anything made from it. |
| open-pi-zero checkpoint (R10) | MIT | Free to use. |
| Model weights R4, R5, SigLIP2 | Apache-2.0 | Free to use with notice. |
| RoboArena (O1) | MIT | Usable, but contains personal data (section 9.2). |
| VQAv2, Localized Narratives and CLEVR through The Cauldron (R13, R14, R17) | Annotations CC BY 4.0; Cauldron prompts CC BY 4.0; images keep their own terms (COCO: Flickr's terms; CLEVR is synthetic, CC BY 4.0) | Allowed with attribution. We never redistribute the data or the images. |
| A-OKVQA, Visual7W and VSR through The Cauldron (R17) | Apache-2.0, MIT (the repository's licence; the data page states none) and Apache-2.0; COCO and Visual Genome images | Allowed with notice. The Cauldron's card has no licence per subset, so each was read upstream. |
| Visual Genome 1.2 (R15) | CC BY 4.0, annotations and images | Allowed with attribution. |
| SAT (R16) | MIT; synthetic images | Free to use with notice. |
| RoboPoint (R18) | Apache-2.0 (card); synthetic images | Free to use with notice. We never redistribute the data or the images. |
| RefSpatial (R19) | Apache-2.0 (card); synthetic images | Free to use with notice. |
| LIBERO-90, ECoT-Lite release (R20) | MIT (card); LIBERO's code MIT | Free to use with notice; cite ECoT-Lite and LIBERO. |
| Qwen 3.5 397B, the reasoning labeller (R21) | Apache-2.0 (card) | Its outputs carry no extra terms, so we may train on them and publish them. We chose it over Claude because Anthropic's terms forbid training on its outputs without prior authorization (reasoning.md, section 3). |
| ShareRobot (not used) | **No licence stated** on the card or in its repository | Not used. |
| DROID (R33, in v2) | CC BY 4.0 (the DROID paper, arXiv 2403.12945, and its data card; an earlier version of this table said Apache-2.0) | Allowed with attribution, in v2. |
| v2 robot and image-text sets (R31–R43) | see section 12a; several still to check | Non-commercial sets are allowed since 24 December 2026, but we keep them private and never redistribute them. The end of section 12a lists every robot and human video source with its licence. |
| SOAR (R31, in v2) | No data licence stated (the code is MIT) | Used with approval. Private, raw and packed; never redistributed. |
| AgiBot World (in v2) | CC BY-NC-SA 4.0 | **No commercial use.** Private, raw and packed; never redistributed. |
| EgoDex (in v2, as video only) | CC BY-NC-ND 4.0 | **No commercial use.** Private, raw and packed; never redistributed. "ND" also forbids sharing derived works. |
| EPIC-KITCHENS-100 (in v2, as video only) | CC BY-NC 4.0 | **No commercial use.** Private, raw and packed; never redistributed. |
| HoloAssist (in v2, as video only) | CDLA-Permissive-2.0 | Free to use, change and share if the licence text goes with the data. Our packed copy is public. |
| Weights of run v2 | to be decided | The model is trained partly on non-commercial data (AgiBot World, EgoDex and EPIC-KITCHENS-100). |

The code in this repository is Apache-2.0 (decisions.md section 7). That licence covers our code only, not any data or weights it touches.

### 9.2 Personal data

| Source | Personal data | Treatment |
|---|---|---|
| RoboArena (O1, optional) | `evaluator_name` is an email address; free-text feedback may contain names | On arrival, keep only the instruction, binary success, partial success, preference, duration and policy name. Run the email expression over every kept string and require zero hits. Keep the raw download in a folder readable only by its owner, outside any repository. |
| RoboArena and DROID videos | Evaluators or operators may be visible | Never publish frames from them. Figures use Bridge or simulator frames only. |
| Bridge frames | People may be visible in a few frames (not audited) | Look at any frame before it goes into a figure. |
| ECoT file paths | The original paths begin with a folder on the dataset authors' storage that includes a personal account name | Store and commit paths relative to the dataset's own root (starting at `bridge_data_v1/`, `bridge_data_v2/` and so on). |
| Our own files | Cluster account names in home-folder paths and scheduler logs; access tokens; git author email | Use `$DATA_ROOT` and environment variables in configuration. Never commit logs, `.env` files or tokens. |

### 9.3 Where sources disagree about a licence

- **ManiSkill / SimplerEnv Bridge assets.** The ManiSkill README says "The assets are licensed under CC BY-NC 4.0". The Hugging Face card of the asset repository the code actually downloads (`haosulab/ManiSkill_bridge_v2_real2sim`) says MIT. We follow the stricter reading, non-commercial, until the maintainers clarify.
- **BridgeData V2 in the IPEC copy.** The card says Apache-2.0; the BridgeData site says all data is under CC BY 4.0. The original data's licence governs, so we follow CC BY 4.0 and its attribution requirement.
- **ECoT labels.** An earlier note said "no licence"; the repository's README header and tag both say MIT. MIT is correct for `embodied_features_bridge`. The separate `steering_features_bridge` really has no licence.
- **YCB objects (optional).** The original YCB set is CC BY 4.0 [unchecked], but the ManiSkill packaging falls under the asset statement above, so it is treated as non-commercial.

---

## 10. Questions only a test on the cluster can answer

Each is one command or one short job. The first three can block the plan (decisions.md section 6).

| # | Question | Short job that answers it |
|---|---|---|
| Q1 | What is the per-user storage quota on the shared filesystem? | The filesystem's quota command (for example `lfs quota -h -u $USER <home>` on a Lustre filesystem) and `df -h`. Ask the support team in any case, quoting about 160 GB of data at peak (about 64 GB of it image-text downloads that are deleted once built), plus 15–25 GB of software environments and roughly 100 GB or more for model checkpoints (about 36 to 40 GB for each resumable stage-2 checkpoint), and about 100 GB more if the optional items are ever needed (section 1e). |
| Q2 | Can compute machines reach the internet (Hugging Face, pip, GitHub)? | A 5-minute job: `curl -sI https://huggingface.co` and `curl -sI https://github.com`, printing the first line of each. |
| Q3 | Does headless Vulkan rendering (the graphics interface both simulators need) work on an 11 GB-card machine? | A 10-minute job: `nvidia-smi`; list the NVIDIA Vulkan and EGL libraries and the Vulkan driver description files; then a 25-line script that creates the `PutCarrotOnPlateInScene-v1` task with 4 copies and saves one frame. |
| Q4 | Is there node-local scratch disk, and how big is it? | A 2-minute job: `df -h` on the candidate scratch folder. |
| Q5 | Is an AV1 decoder available on compute machines? | A 2-minute job: decode episode 0's `image_0` video with PyAV; it must give 26 frames. |
| Q6 | How many CPU cores and how much memory does a job get, and is there a CPU-only queue? | `sinfo -o "%P %c %m %G %a"` |
| Q7 | How fast is the Wan VAE on an 11 GB card, and is 16-bit precision safe? | A 20-minute job: encode 1,000 frames in 32-bit and in 16-bit; print seconds per frame, peak memory and the PSNR between the two. |
| Q8 | Can the shared filesystem feed the training loader fast enough? | A 15-minute job running the P9 smoke test with 8 workers, printing samples per second. |
| Q9 | Simulator memory and speed with the policy loaded | A short job running 24 and 48 parallel environments, printing memory and seconds per step. |
| Q10 | How fast are downloads from the login machine? | Time the download of `data/chunk-000/*` from the IPEC copy. |
| Q11 | How long is the queue for a 48 GB card? | Submit a 1-minute probe job and record the wait. (This decides where stage 2 and the pipeline check run.) |

---

## 11. First-week checklist

1. **Day 1.** Ask the cluster support team about storage (Q1). Run Q1, Q6, Q10 and Q11. Run P0.
2. **Day 1.** Start P1 on the login machine: the IPEC `image_0`, `data/` and `meta/` folders; ECoT; steering; the Wan VAE; Qwen3-1.7B-Base, SigLIP 2 (large and base) and FAST; the image-text sets of step P12 (in their own CPU job); the simulator assets; LADDER; the open-pi-zero checkpoint.
3. **Day 1, laptop, in parallel.** Write `join.py` with the strict rules of section 4.5. Rerun the 2,153-episode sample with all scores saved; it must reproduce 2,153 of 2,153.
4. **Day 2.** Run Q2, Q3, Q4 and Q5. Record the answers in the stage-0 note.
5. **Day 2.** Run P2 (LeRobot version, decoder, aspect ratio).
6. **Day 2.** Run the full join (P3). Check the match rate, the near-miss count, one-to-one assignment, the offset scores and the 8,674 scripted episodes. Commit `ipec_to_ecot.parquet` and `unmatched.csv`.
7. **Day 3.** P5: build `env_map.csv`; view the 18 scripted first frames and the proposed held-out scenes next to the simulator's background photos; freeze and commit `splits.json`.
8. **Day 3.** P4 on chunk 0: measure size and time; run the blank-view and PSNR checks; then run all chunks. Delete the raw videos once every check passes.
9. **Day 4.** P6 and P7. Run the episode-0 unit test and the 20-episode image alignment check. Recheck the episode-length spread on the frozen splits.
10. **Day 4.** Q7, then decide between full and pooled latents, then run P8.
11. **Day 5.** P9 and Q8 over `train`, `val` and `test_env`.
12. **Day 5.** Write `task_registry.yaml` with the `test`, `practice` and `value_holdout` classes and the layout ranges. Write the collector's refusal checks and their unit test.

## 12. Broad robot data (v2)

v1 trains on Bridge alone. v2 trains on several robots and on human video. The first table is the plan of 21 December 2026 ([decisions.md](decisions.md), section 14), kept for the record; its sizes and tracks are from that day. The final sources and the licence rule that replaced "permissive licences only" are at the end of section 12a. The R numbers start at 31 to leave room for the rows other steps add.

### 12a. Downloads planned for v2

| # | Item | Robot | Licence | Size | What it is for | Track |
|---|---|---|---|---|---|---|
| R31 | SOAR (autonomous WidowX data in Bridge scenes), the NumPy release from the authors' server | WidowX | No public data licence (the code is MIT). **We have approval to use it** (23 December 2026); never redistributed, private copies only | 27.2 GB: 31,812 episode folders, 31,164 distinct episodes [measured]; 11,038 packed | **The value expert only, never the action loss:** checked successes and as many failures from the same robot and scene ([pilot](pilots/2026-12-24-soar.md)) | in, v2 |
| R32 | Fractal (RT-1), from Open X-Embodiment | Google robot | CC BY 4.0 | not read | Breadth; the Google-robot SimplerEnv tasks become a trained-robot benchmark | planned, v2 |
| R33 | DROID | Franka | CC BY 4.0 [paper, arXiv 2403.12945] | about 1.7 TB, about 76,000 episodes | Breadth; co-training gains in and out of distribution (decisions.md, section 14) | planned, v2; maybe a subset, if storage is short |
| R34 | LeRobot community datasets | SO-100 and SO-101 | per dataset; only those with a stated permissive licence | not read | Breadth; a low-cost arm others can reproduce | planned, v2 |
| R35 | BridgeData V2 raw release: the session index, and the TFDS validation shards (O2) | WidowX | CC BY 4.0 | the index is small (read by range requests from the archive's file list); O2 is 15.4 GB [measured] | Chaining consecutive trajectories into long sessions (section 13) | planned, v2 |
| R36 | Taco Play | Franka | CC BY 4.0 | not read | Optional breadth | optional, v2 |
| R37 | BC-Z | Google robot (an earlier arm) | CC BY 4.0 | not read | Optional breadth | optional, v2 |
| R38 | Language-Table | xArm, pushing | **check** | not read | Optional language-rich data | optional, v2 |
| R39 | Cosmos-Reason1, the Bridge part | (image-text) | CC BY 4.0 | not read | Image-text: reasoning questions on Bridge frames | planned, v2 |
| R40 | RoboVQA | (image-text, video) | Apache-2.0 | about 87 GB of video (section 1d) | Image-text: planning and success questions on robot video | planned, v2 |
| R41 | EgoPlan-IT | (image-text) | **check** | not read | Image-text: next-step planning from egocentric video | planned, v2 |
| R42 | RefSpatial, a further subset beyond R19 | (image-text) | Apache-2.0 [card] | not read | Image-text: spatial pointing | planned, v2 |
| R43 | RL4VLA's ManiSkill fork with its WidowX motion planner (arXiv 2505.19789) | WidowX, simulated | code licence **check** | small | The simulator long demos (section 14) | planned, v2 |

The stage-2b image-text mix (P12) stays in v2 unchanged; R39 to R42 add to it.

#### The final v2 sources (24 December 2026)

**The licence rule.** Until 24 December only permissive licences entered v2. Now non-commercial sets are allowed too, as long as we keep their data private, raw and packed, and never redistribute it. Four sets are private: EgoDex, EPIC-KITCHENS and AgiBot World allow non-commercial use only, and SOAR states no data licence, so we use it with approval. Licence of the trained weights: to be decided, because the model is trained partly on non-commercial data, listed per dataset below.

These are the sources the run trains on, the same list as on the [dataset page](https://taruntomar122.github.io/open-pi/dataset.html). Where the table of 21 December above differs, this one counts. Hours are before the filters. Bridge counts only the episodes with an instruction in the `train` and `val` splits.

| Source | Dataset | Group | Licence | Recordings | Hours | Share of training | Our packed copy |
|---|---|---|---|---|---|---|---|
| `droid` | DROID | Franka | CC BY 4.0 | 74,682 | 368.2 | 15.75% | public, `tarat122/open-pi-v2-droid` |
| `molmoact_household` | MolmoAct home | Franka | Apache-2.0 | 7,529 | 18.4 | 2.5% | public, `tarat122/open-pi-v2-molmoact-household` |
| `fmb` | FMB | Franka | CC BY 4.0 | 4,563 | 26.7 | 2% | public, `tarat122/open-pi-v2-fmb` |
| `molmoact_tabletop` | MolmoAct table | Franka | Apache-2.0 | 2,959 | 6.9 | 0.75% | public, `tarat122/open-pi-v2-molmoact-tabletop` |
| `hydra` | Stanford HYDRA | Franka | MIT | 570 | 10.0 | 0.5% | public, `tarat122/open-pi-v2-hydra` |
| `taco_play` | TACO Play | Franka | CC BY 4.0 | 3,242 | 4.0 | 0.5% | public, `tarat122/open-pi-v2-taco-play` |
| `fractal` | RT-1 | Google robot | CC BY 4.0 | 87,204 | 350.6 | 11.25% | public, `tarat122/open-pi-v2-fractal` |
| `bc_z` | BC-Z | Google robot | CC BY 4.0 | 39,350 | 152.7 | 2.75% | public, `tarat122/open-pi-v2-bc-z` |
| `bridge` | Bridge V2 | WidowX | CC BY 4.0 | 36,145 | 68.1 | 8.5% | public, `tarat122/open-pi-bridge-frames` |
| `bridge_ivy` | Bridge V2, new text | WidowX | CC BY 4.0 | 3,726 | 6.9 | 1.5% | public, `tarat122/open-pi-v2-bridge-ivy` |
| `so100_v1` | SO-100 community 1 | SO-100 and SO-101 | Apache-2.0 | 10,263 | 41.3 | 3% | public, `tarat122/open-pi-v2-so100-v1` |
| `so100_v2` | SO-100 community 2 | SO-100 and SO-101 | Apache-2.0 | 10,404 | 48.1 | 3% | public, `tarat122/open-pi-v2-so100-v2` |
| `so100_v3` | SO-100 community 3 | SO-100 and SO-101 | Apache-2.0 | 26,545 | 126.1 | 5.5% | public, `tarat122/open-pi-v2-so100-v3` |
| `armnetbench` | ArmNetBench, right | SO-100 and SO-101 | Apache-2.0 | 915 | 3.5 | 0.5% | public, `tarat122/open-pi-v2-armnetbench` |
| `yam_abc` | ABC-130k | Two arms | Apache-2.0 | 33,133 | 899.7 | 7.5% | public, `tarat122/open-pi-v2-yam-abc` |
| `fineart` | FineART | Two arms | CC BY 4.0 | 11,071 | 448.3 | 5.5% | public, `tarat122/open-pi-v2-fineart` |
| `agibot` | AgiBot World | Two arms | CC BY-NC-SA 4.0 | 140,485 | 349.6 | 5% | private, never redistributed |
| `yam_molmoact` | MolmoAct2 YAM | Two arms | Apache-2.0 | 2,418 | 52.4 | 2% | public, `tarat122/open-pi-v2-yam-molmoact` |
| `egodex` | EgoDex | Human video, no actions | CC BY-NC-ND 4.0 | 63,653 | 149.3 | 5% | private, never redistributed |
| `epic_kitchens` | EPIC-KITCHENS | Human video, no actions | CC BY-NC 4.0 | 48,997 | 62.6 | 3% | private, never redistributed |
| `holoassist` | HoloAssist | Human video, no actions | CDLA-Permissive-2.0 | 69,971 | 68.0 | 2% | public, `tarat122/open-pi-v2-holoassist` |
| `droid_fail` | DROID, wrong | Judge data, right and wrong attempts | CC BY 4.0 | 3,186 | 17.2 | 4% | public, `tarat122/open-pi-v2-droid-fail` |
| `soar` | SOAR | Judge data, right and wrong attempts | none stated | 11,038 | 62.7 | 3.5% | private, never redistributed |
| `roboarena_paired` | RoboArena pairs | Judge data, right and wrong attempts | MIT | 2,338 | 15.0 | 1.5% | public, `tarat122/open-pi-v2-roboarena-paired` |
| `robocolosseum_franka` | RoboColosseum, Franka | Judge data, right and wrong attempts | Apache-2.0 | 1,516 | 22.3 | 1% | public, `tarat122/open-pi-v2-robocolosseum` |
| `robocolosseum_yam` | RoboColosseum, YAM | Judge data, right and wrong attempts | Apache-2.0 | 1,036 | 7.6 | 1% | public, `tarat122/open-pi-v2-robocolosseum` |
| `armnetbench_fail` | ArmNetBench, wrong | Judge data, right and wrong attempts | Apache-2.0 | 1,532 | 11.9 | 1% | public, `tarat122/open-pi-v2-armnetbench-fail` |
| **Total** | 27 sources | | | 698,471 | 3,398.1 | 100% | |

**Still left out:** Something-Something v2 (its licence forbids public weights and combining it with other data), Galaxea and the non-commercial parts of RH20T (never added), and ShareRobot (no licence stated).

**Changed on 31 December 2026.** BC-Z leaves the mix at launch: in 41% of its episodes where the jaws move, the stored gripper command stays "open" while the jaws close or hold something. Its share goes to the other demonstration sets. SO-100 and SO-101 draws are spread more evenly over owners, half of them are mirrored, and a fifth of those with a wrist view lose the main picture. v2's future targets are V-JEPA 2.1 features, made during training, so it needs no Wan latents ([decisions.md](decisions.md), section 19). The current mix, with the four newest sets, is on the [dataset page](https://taruntomar122.github.io/open-pi/dataset.html).

### 12b. Files v2 builds

| # | Item | Built by | Licence it inherits | Size | What it is for | Track |
|---|---|---|---|---|---|---|
| D20 | Chain index: Bridge sessions, the order of their trajectories, each link's class and the training windows | section 13 | CC BY 4.0 (Bridge); the index itself is ours | small [est] | Visual memory and the reasoning labels across trajectories | planned, v2 |
| D21 | Per-dataset statistics and FAST tokenizers, one per embodiment | as step P6 | ours | small | Normalisation and FAST tokens for each robot | planned, v2 |
| D22 | Simulator long demos, about 20,000 to 50,000 episodes | section 14 | renders of simulator assets (licence open, decisions.md, section 14) | not estimated | v2 robot data | planned, v2 |

### 12c. The mix and the code it needs

- **Weights** (changed on 24 December 2026): the fixed shares in the last table of section 12a, with no main robot. In the last 12% of the steps the demonstrations rise from 78 to 93%, all by the same factor, while the judge data drops to 4% and human video to 3%. The plan before was n^0.43 per task-robot pair, with a guaranteed share for Bridge and a Bridge-heavy finish.
- **Code:** action vectors padded to one width, with a mask; an embodiment tag; fixed camera slots (how many is open: DROID has three cameras); quantile normalisation per dataset (q01 and q99, as P6); chunks that span the same time on every robot, whatever its rate; and a FAST tokenizer that can be swapped per embodiment.
- **Personal data:** DROID's `collector_id` and `building` fields are dropped on arrival (section 1d), and no frame from DROID or community datasets appears in a figure without a look first (section 9.2).

## 13. Bridge sessions and long chains (v2)

**What we found.** The Bridge team collected it as continuous play without resets (arXiv 2308.12952). The raw release keeps each recording session in its own folder:

```
raw/<source>/<env>/<task>/<NN>/<YYYY-MM-DD_HH-MM-SS>/raw/traj_group0/traj<i>/
```

The release holds 50,420 teleoperated trajectories in 2,379 sessions [measured from the file index]. These counts come from the raw release and differ from the IPEC copy's (section 6.1), which holds only the original training split and drops scripted and unlabelled episodes differently.

**Continuity.** For a sample of consecutive pairs (trajectory i and i + 1 of one session) we compared the last frame of the first with the first frame of the second: the time gap and the jump in the arm's position, rotation and gripper. The share of pairs that join up, by source folder [measured on a sample]:

| Source | Pairs that join up |
|---|---|
| bridge_data_v2 | 69% |
| rss | 88% |
| icra | 82% |
| bridge_data_v1 | 0% |

That gives about 37,000 chainable trajectories in about 1,564 sessions [est from the sample]. We measure the whole release before building the chains.

**How we build the chains** (decisions.md, section 13):

1. Merge the TFDS train and validation splits first, because the release splits sessions at random between the two (R35 brings the validation shards).
2. Order each session's trajectories by their folder index and time stamps.
3. Class each link: **continuous** (keep); **an arm jump within the same scene** (keep, with the action loss masked across the gap and a gap marker in the history); **a different scene** (cut).
4. Map each raw trajectory to its IPEC episode through the label join's fingerprint (section 4), so that frames, labels and splits stay one system [open: how many map one to one].
5. Split by whole session: a session goes entirely to `train`, `val` or `test_env`, so no chain crosses the split. This changes the episode-level split of step P5 for v2 [open: whether v1's splits are kept as a subset].
6. Cut training windows of 2 to 10 subtasks; 30 to 50% of samples stay single episodes [sweep].

**The control:** a run on chains made of random joins tests whether real continuity matters.

**What uses the chains:** the visual memory (5 past frames at 1 Hz may reach into the previous trajectory) and the reasoning labels, which are written once per chain, in order (step P13).

## 14. Simulator long demos (v2)

- **Where:** RL4VLA's ManiSkill fork (R43) with its WidowX motion planner, in the ManiSkill 3 port.
- **What:** chained skills into long tasks, and recovery demos in the style of FailSafe (arXiv 2510.01642): the planner makes a mistake on purpose, then fixes it. Labels (subtasks, plan steps, object states, success of each step) come from the simulator's state, so they need no labelling model.
- **How much:** about 20,000 to 50,000 episodes (D22). We sweep the simulator share of robot samples at 10%, 25% and 50%.
- **Strict separation from the test** (evaluation.md, rule R9): no test meshes, no test overlay photos, other layouts, and each scene's distance to the test grid logged. The practice and test rules of section 7.2 apply to every demo task. A 22M policy reached 94.8% with demos near the test grid (arXiv 2606.04233), so a jump on the standard tasks after these demos join training is a leak flag.
- **Format:** the per-episode Parquet layout of section 7.4, with `src = sim_demo`.
- **Licence:** open (decisions.md, section 14): the renders use the ManiSkill Bridge assets, which we treat as non-commercial (section 9.3).

## 15. Backup on Hugging Face

The prepared data used to live in one place, the data root on the cluster's shared disk. We now keep a copy on the Hugging Face Hub, one dataset repository per set. Paths inside a repository are the paths under `$DATA_ROOT` (one exception, the session index, noted below), so a restore is one download per repository into the data root. The code is `stages/00-set-the-table/data/hf_backup.py`; `cluster/opi-hf-sync.sbatch` runs it as a CPU job.

| Repository | Holds | Visibility | Why |
|---|---|---|---|
| `tarat122/open-pi-bridge-frames` | D1 and D2 without the subtask labels: `datasets/bridge_jpeg/` (frames, states and actions, meta, reports) | public | Bridge is CC BY 4.0 |
| `tarat122/open-pi-bridge-labels` | `datasets/bridge_jpeg/labels/` (the subtask column) | private | the steering labels state no licence |
| `tarat122/open-pi-bridge-latents` | D4: `datasets/bridge_latents/` | public | Bridge (CC BY 4.0) through the Wan 2.1 VAE (Apache-2.0) |
| `tarat122/open-pi-bridge-grounding` | D7: the Bridge records under `derived/imagetext/records/` | public | Bridge frames and ECoT boxes (MIT); the records hold text and pointers into D1, no images |
| `tarat122/open-pi-robot-scenes` | D9, group F: its tar files, records and question tables | public | the source cards say Apache-2.0 and MIT; the user chose to follow them (21 Dec) |
| `tarat122/open-pi-imagetext-web` | D8, groups B–E, plus `index.parquet`, `manifest.json` and the build reports | private | COCO, Flickr, Visual Genome and other web photos |
| `tarat122/open-pi-fast` | `derived/fast/` (the FAST fits) | public | a tokenizer fit on Bridge actions |
| `tarat122/open-pi-join` | `derived/join/` | public | ids, scores and relative paths only |
| `tarat122/open-pi-checks` | `derived/checks/`, `versions.json`, `logs/` | private | the sheets show web photos; logs are internal |
| `tarat122/open-pi-raw-bridge-data`, `tarat122/open-pi-raw-bridge-videos` | R1 as downloaded (`raw/ipec/`, split in two to stay under 100,000 files per repository) | public | CC BY 4.0 |
| `tarat122/open-pi-raw-labels` | R2 and R3 as downloaded | private | the steering labels state no licence |
| `tarat122/open-pi-bridge-sessions` | P14: the Bridge session index, at the repository root (restore into `derived/sessions/`) | public | Bridge, CC BY 4.0 |
| `tarat122/open-pi-v2-*` | the packed v2 stores listed as public at the end of section 12a | public | each store's own licence, named in its card |
| `tarat122/open-pi-reasoning`, `tarat122/open-pi-sim`, `tarat122/open-pi-bridge-objects` | P13, D5 and the object data, once they exist | private | steering-label input; non-commercial renders; not yet checked |

A private backup is storage for us, not redistribution, so it does not change the rules of section 9. The public sets carry Bridge's CC BY 4.0 attribution in their cards. Before a public upload the helper scans every text file and every string column of every Parquet file with `tools/leak_patterns.txt` and our private pattern file, and stops the set on any match. Step reports that name the hardware (P8's `device` fields) are uploaded with those values replaced by `removed`.

**Not backed up.** The model weights (R4–R6 and the OWLv2 detector) are on the Hub already, at the revisions pinned in `versions.json`. The group-F downloads (R18–R20, about 100 GB) are larger than the room left in the private quota, and their pinned commits stay on the Hub; their built form, D9, is backed up.

**Keeping it in sync.** Run `sbatch cluster/opi-hf-sync.sbatch` after any data job, or chain it with `--dependency=afterany:<job>`. A sync sends only files that are new, have changed size, or have a newer modification time than at their last upload; a file deleted locally stays on the Hub. A rerun resumes an interrupted upload. `hf_backup.py plan` shows what a sync would send, `verify` compares file counts and bytes with the Hub, `coverage` lists files under the data root that no set holds, and `quota` shows the private storage in use (a free account has 100 GB; the helper skips and reports a private set that would not fit, rather than stopping halfway).

**Restore.** With a token that can read the private repositories:

```bash
export OPI_DATA=/path/to/data/root
uv run stages/00-set-the-table/data/hf_backup.py restore          # every repository
uv run stages/00-set-the-table/data/hf_backup.py restore --sets bridge-frames,bridge-latents
# or one repository by hand:
hf download tarat122/open-pi-bridge-frames --repo-type dataset --local-dir "$OPI_DATA" --exclude README.md .gitattributes
```

The session index keeps its files at its repository's root, so by hand it goes into `"$OPI_DATA/derived/sessions"`; the helper does this itself.

Without the private repositories, the public ones restore the frame store (without its subtask column), the latents, the Bridge grounding records, the FAST fits, the join and the raw Bridge copy. The rest can be rebuilt from the pinned downloads with steps P1–P12.

---

## What this plan cannot settle yet

- Whether the strict join matches at least 99.5% of episodes. It has been tried only on the 4% sample, and the research run did not save its scores.
- The JPEG and latent sizes and speeds on the real hardware (P4 chunk 0, Q7, Q8).
- The storage quota, compute-machine internet access and Vulkan rendering (Q1–Q3).
- Whether Bridge frames were squashed or cropped to 256 × 256 (P2).
- The size of the version-1 value-head feature cache (section 1b), now only if the old design returns.
- The licences still marked **check** in section 12a, and whether DROID's 1.7 TB fits the storage we have.
- How many Bridge sessions chain once the whole release is measured, and how many raw trajectories map one to one onto IPEC episodes (section 13).
- Whether stage 2a is needed at all. Testing it takes one ablation: stage 2b from step 0 with the same data.
- How noisy the ECoT boxes are once the full Bridge grounding sheet has been checked by eye, and whether the Bridge and Visual Genome points are enough without PixMo-Points.
- The real failure rate of the scripted episodes, if they are ever needed.
- The licence of the steering labels, and the disagreement over the simulator assets.
- Whether the proposed held-out scenes look like the simulator backgrounds (a visual check).
- The converter from simulator poses to the Bridge state convention.
