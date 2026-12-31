# Decisions

This file records the choices made after research and review on 19 and 20 December 2026. Where another document in this repository disagrees with this file, this file is right and the other document should be fixed.

**Changed on 31 December 2026.** v2 predicts V-JEPA 2.1 features of the next frames instead of Wan video latents, and BC-Z leaves its mix (section 19). Section 19 overrides sections 9, 10 and 13 to 15 for v2 only, where they speak of video or BC-Z.

**Changed on 24 December 2026.** v1 gets its own stage 4, which continues stage 3 from its checkpoint at step 20,800 instead of starting from stage 2a (section 18). Section 18 overrides section 10 for v1 only.

**Changed a third time on 21 December 2026: no bolt-ons, and two runs.** Stages 4 and 5 are no longer fine-tunes. Reasoning (π1's full stack, with our own labelled dataset) and a value expert trained with the policy join the joint run from the same stage-2a checkpoint, as video did in section 9; each piece is measured by switching it off at test time or against a separately trained run (sections 10 to 12). The work now runs twice: v1, Bridge-only, now; v2, the full π1-style run with broad robot data, visual memory, video, reasoning, the value expert and simulator long demos, once the preparation is done (sections 10 and 13 to 15). A long-task test (section 16) and a stage-gating rule (section 17) are added. Sections 10 to 17 override sections 1 to 7 where they differ.

**Changed again on 21 December 2026.** Stage 3 is no longer a fine-tune. It is the stage-2b run again, from the same stage-2a checkpoint with the same seed, data order and steps, with video prediction added to the action expert as in π1, section 3.3, and it is compared with the plain 2b run step for step (section 9). Section 9 overrides the stage-3 lines of section 4.

**Changed on 21 December 2026.** Stage 2 follows π1's joint recipe (section 8). Stage 2a shrinks to 2,000 steps that only connect the language model to the image, with the vision encoder fixed, and its gate compares with a projector-only baseline instead of a fixed VQAv2 bar. Stage 2b is the joint run: image-text on every step at weight 0.1, the vision encoder training from step 300, a direct ℓ1 action loss on the vision encoder, and a mix that is 60% Bridge grounding. Section 8 overrides the stage-2 schedule in sections 3, 4 and 7 where they differ.

**Changed again on 20 December 2026.** The stage-2 image-text data grows from about 100,000 to about 0.9 million examples, about half of them grounding, and stage 2 now starts with stage 2a, a short image-text-only part with a gate before robot training (sections 2 and 4). The Google Robot data stays out (section 2).

**Changed on 20 December 2026.** Stage 2 is now one base model built the way π1 was built: a text-only language model (Qwen3-1.7B-Base) learns to read images from a pretrained SigLIP 2 vision encoder, which is fine-tuned along with the action losses, about 2.5B parameters in all (section 3). The old stage 6 (action training for an image encoder) is merged into stage 2, and the old stage 7 is now stage 6. There are no control runs for now (section 4). Stage 2 now aims for the highest simulator score we can reach, and the budget is re-priced in days from a measured pilot speed (section 1). The pilot also showed that testing fits on 11 GB cards. The previous design, built on Qwen3-VL-2B, is in the git history.

Only the stage-1 toy and a memory and speed pilot have been run. Every other speed, cost and score below is an estimate until it is measured.

## 1. What kind of project this is

This is a one-person open robotics lab, building in public. The aim is to see each idea in the π1 recipe built and shown working or failing, with a readable note for each, on top of a base model that is as strong as we can make it.

| Phase | What it does | 48 GB card-days (estimate) | What can honestly be claimed |
|---|---|---|---|
| Build (now) | One model per stage. Stage 2 trains the base model for as long as it keeps improving. Each later stage is one fine-tune of the previous stage's checkpoint. A matched control run is added only when a spare 48 GB card is free to run it at the same time. (Changed on 21 December: the pieces join one joint run, in v1 and then v2, section 10; v2 costs several times this column.) | about 5 to 7 with stage 2 stopped at 20,000 steps; about 11 to 14 with stage 2 at 50,000; plus up to about 2.6 for stage 2a on both language models; testing on 11 GB cards on top | "This checkpoint scores this much, and the previous stage's checkpoint scored that much, on the same starting states." |
| Ablations (later) | For each idea, a control run that starts from the same checkpoint, sees the same data for the same steps, and leaves the idea out. Then more random seeds. | not priced | "These two runs differ only in this idea, and their scores differ by this much." With several seeds, "this idea helped here". |
| Full research version (not planned) | Every stage trained from the start, three seeds each, a leave-one-out table | not priced | Claims about each piece of the recipe. |

**Why before-and-after comparisons are not enough.** A later checkpoint differs from the earlier one in the idea that was added, but also in extra training steps, extra data and chance. So a before-and-after comparison cannot show what caused a change. Every note says this plainly. The ablations that can show it come later, once the models work.

**Where the budget comes from.** The memory and speed pilot of 20 December 2026 ran a stand-in of the same size on one 48 GB card: the previous design's language model and vision encoder (Qwen3-VL-2B) with a 443M stand-in action expert, random data and no data loading. With everything training and activations recomputed, it reached 15.7 examples a second at a micro-batch of 32, using 43.5 GB. That is the setting we plan with; a batch of 256 is reached by accumulating 8 micro-batches. These speeds are measured on a stand-in with random data, so real training will be somewhat slower.

| Item | One 48 GB card | Four 48 GB cards on one machine |
|---|---|---|
| Stage 2a, image-text only: 2,000 steps at a batch of 256 (512,000 examples), for each language model | at most about 9 hours | at most about 3 hours (estimate) |
| Stage 2b, first 5,000 steps at a batch of 256 (1.28 million robot examples, plus as many image-text examples) | about 30 to 45 hours | about 9 to 13 hours (estimate) |
| Stage 2b continued to 20,000 steps | about 5 to 7.5 days | about 1.5 to 2.2 days (estimate) |
| Stage 2b continued to 50,000 steps | about 12.5 to 19 days | about 3.6 to 5.4 days (estimate) |
| Stages 3, 4 and 5: one fine-tune each, 4,000 steps at a batch of 128 (old plan; since 21 December they join the joint run, sections 9 to 12) | about 3 to 8 hours each | |
| Pipeline check with the public model | about half a day | |
| Simulator testing across all stages | none: testing runs on 11 GB cards, about 2 to 6 days there (estimate) | |

The one-card stage-2 rows are 0.51, 1.28, 5.12 and 12.8 million examples at 15.7 a second (our arithmetic). Stage-2a examples have no action tokens and skip the action expert and the vision encoder's backward pass, so the stage-2a row is an upper bound. Since 21 December (section 8) stage 2b adds an image-text batch of 256 on every step; such an example costs less than a robot example (no action expert), so the 2b rows add 30% to 100% to the robot time (estimate). `--text-batch 128` keeps the same loss weight at half the image-text cost. The fine-tune row uses the pilot's other measured speeds: 60.7 examples a second with the language model frozen and 21.5 with the vision encoder frozen, plus about 20% for the video loss (our arithmetic and estimate). Training on four cards with sharded training (FSDP) has not been measured; the four-card column assumes it is about 3.5 times faster than one card, which is a guess, and costs about 15% more card-days (4 / 3.5 ≈ 1.14). The card-day totals in the first table add these rows and allow for real training being slower than the pilot (estimates).

**What score to expect.** Our rough guess for the base model after long training is 40 to 60% on the four standard tasks. This is a guess, not a measurement. Published reference points, none of them directly comparable with ours:

- VLM4VLA trained its models for 50,000 steps on Bridge (arXiv 2601.03309).
- starVLA lists 69.8% for its Qwen3-VL-4B model with a flow-matching action head, trained on Bridge plus Google Robot data and tested with its own settings.
- SimVLA 2.0 reports 91.7% (arXiv 2611.39682), but its code patches the simulator: it switches the arm to absolute hand positions and moves the camera and robot pose of the eggplant scene to match the Bridge camera. So our numbers cannot be compared one-to-one with it.

## 2. Data

- **Core dataset:** BridgeData V2 in the LeRobot-format copy `IPEC-COMMUNITY/bridge_orig_lerobot`: 53,192 episodes, 1,893,026 frames, 5 frames per second, 7-number actions (change in position, change in rotation, gripper). The standard fixes are already applied in this copy and must not be applied twice.
- **Camera:** only the fixed over-the-shoulder camera (`image_0`). That part of the dataset is 11.69 GB.
- **Storage of frames:** decoded once and stored as JPEG at quality 90, about 30 to 38 GB (estimate).
- **Robot episodes used for training:** every training episode that has a written instruction (about 1.31 million frames before the splits). The 27% without an instruction stay out.
- **Image-text mix for stage 2:** about 0.9 million unique examples (about 815,000 records holding about 1.9 million questions; estimates), about half of them grounding, so that the language model learns to read images and keeps its text ability. Every model that turned a text-only language model into a working vision-language model saw about 1 million examples or more, and almost all had a separate image-text stage first (LLaVA-1.5: 558,000 + 665,000, Table 7; Prismatic: 665,000, Section 4; OpenVLA's Prismatic backbone about 1 million, Section 3.1). The results that keep about 95% of LLaVA-1.5 with about 100,000 examples (COINCIDE Table 1, TIVE Table 1) kept the 558,000-example alignment stage first. With 100,000 examples, 20,000 steps of co-training would also have shown the model each example about 25 times (our arithmetic). The mix, in five groups:
  - **A, Bridge grounding, 250,000:** built by us from the ECoT labels on our own `train` frames: 50,000 object lists, 100,000 object boxes, 50,000 gripper points and 50,000 five-point gripper traces. Grounding on robot images is the best-supported kind of image-text data for manipulation (ST4VLA Table 6: SimplerEnv WidowX 54.9% with no extra pretraining, 73.1% after pretraining on points, boxes and traces in robot scenes).
  - **B, Visual Genome, 200,000:** region descriptions answered with boxes, and object names answered with points.
  - **C, spatial, about 51,000 records:** about 100,000 SAT questions, VSR, and about 26,000 CLEVR images.
  - **D, VQA, about 114,000 images:** all of VQAv2 (443,757 questions), A-OKVQA and Visual7W, from The Cauldron (`HuggingFaceM4/the_cauldron`).
  - **E, captions, 200,000:** all of Localized Narratives, from The Cauldron.
  - Boxes and points are written as plain text on a 0–1000 grid, so no new tokens are needed. All images are resized to 256 × 256.
  - The Bridge questions now include boxes and gripper positions; the earlier rule of object lists only is dropped. This is safe while stage 4 trains and tests only `Subtask:` text. If a later stage adds boxes or gripper positions as thinking text, the trace questions are held back first.
  - About 64 GB to download and about 12 GB once built (estimates). The annotation licences are CC BY 4.0, MIT and Apache-2.0; the images are COCO and Flickr photos under their own terms, Visual Genome (CC BY 4.0) and synthetic. None of it is committed here. The details are in `docs/data.md`, step P12.
- **Scripted episodes:** not used before stage 5, and only then if the value model needs more variety.
- **Validation and held-out scenes:** 4% of episodes for validation, plus three whole scenes held out (proposed: `robot_desk`, `tool_chest`, `realkitchen1`, pending a visual check). They give an out-of-distribution action error.
- **Thinking labels** (the subtask labels are replaced by our own reasoning dataset, section 11): subtask labels from `Embodied-CoT/steering_features_bridge`; move labels, gripper pixel positions and object boxes from `Embodied-CoT/embodied_features_bridge`. Neither is committed to this repository. The steering labels have no stated licence, so they are used for research only.
- **Joining labels to episodes:** the LeRobot copy has no key back to the labels. The join matches on instruction and length, then on a fingerprint of the motion, then on position in the file. It matched every episode in a 4% sample. Before the full run it must be made strict: record the best and second-best match, require equal lengths, require a perfect fingerprint match, and allow each label to be used once. Unmatched episodes are dropped.
- **Alignment:** dataset frame `j` uses label step `j + 1`.
- **Video targets:** the Wan 2.1 video compressor, applied to single frames at 256 pixels, cached to disk. About 300,000 frames are cached first (about 10 GB). The full cache would be about 62 GB.
- **Simulator rollouts for the value model:** about 2,400 episodes, collected only on practice tasks (section 5), from v1 checkpoints (section 12).
- **Not used in v1:** the Google Robot dataset (so that robot stays never-trained-on), DROID, and human video. v2 adds Fractal, DROID and other robots (section 14). These are possible later additions. Adding the Google Robot data to Bridge was also checked as a way to raise the WidowX score and rejected: without robot pretraining it moved WidowX scores by only +1.5 to +7 points (VLAFlow Table 6; CronusVLA Table 13), inside SimplerEnv's noise of about ±10 points per task at 24 trials, and with robot pretraining a Bridge-only stage did better (VLAFlow Table 6; RoboVLMs Extended Table 3).
- **Disk:** about 150 to 160 GB of data at the peak, of which about 64 GB is image-text downloads that are deleted once built, and about 60 to 70 GB after clean-up, plus roughly 100 GB or more for model checkpoints, because a stage-2 checkpoint that can resume training is about 36 to 40 GB (estimates, worked out in `docs/data.md`).

## 3. Model

| Part | Choice | Parameters |
|---|---|---|
| Language model | `Qwen/Qwen3-1.7B-Base` (Apache-2.0), text only: 28 layers, width 2,048, word table shared with the output head | 1,720,574,976 (read from the model's files) |
| Vision encoder | `google/siglip2-large-patch16-256` (Apache-2.0): 24 layers, width 1,024, 256 patch tokens for a 256 × 256 frame. Its pooling head is dropped. | about 303M (316.0M read from the files, minus the 12.6M pooling head) |
| Projector | New. Merges each 2 × 2 group of patch tokens into one and maps it to width 2,048, giving 64 tokens per frame | about 25M (our arithmetic, same shape as Qwen3-VL's merger) |
| Action expert | New. Flow matching, 28 layers of width 1,024, one for each language-model layer, reading that layer's keys and values, in the layout of arXiv 2610.19825 | about 0.44B (our arithmetic, to be confirmed when it is built) |
| Action-token output, state input | New. A small head that predicts FAST action tokens, and the projection of the robot state | about 4M (our arithmetic) |
| **Whole base model** | 1,721M + 303M + 25M + 444M + 4M | **about 2.5B** |
| Value expert, stage 5 (changed on 21 December, section 12) | A third expert reading the language model's keys and values, trained with the policy | about 0.15B to 0.44B [open] |

The word "brain" in older notes means the language model, "eyes" means the vision encoder, "hands" means the action expert, and "judge" means the value model.

- **Why a text-only language model.** π1 started from a text-only Qwen3 model (8B) and trained its vision encoder together with actions. In its own ablation, an off-the-shelf Qwen3-VL of the same size did worse. Qwen3-1.7B has the same shape as the language model inside Qwen3-VL-2B (28 layers, width 2,048), so the action-expert design carries over unchanged.
- **Why Qwen3-VL-2B was replaced.** It is a ready-made vision-language model, so it could not test π1's main idea: a language model that learns to see at the same time as it learns to act.
- **Why the Base model and not the chat model.** This is a judgement, not a measured result for robot models. The chat model `Qwen/Qwen3-1.7B` is post-trained for a "thinking" chat format that we would have to work around, while we train on short answers and action tokens. PaliGemma started from a raw pretrained language model, and Prismatic found no significant gain from an instruction-tuned language model over its base version, with more verbose answers. π1 does not say which version it used.
- **Two language models, compared at 5,000 steps.** In December 2026 we surveyed the small text-only base models (about 0.5B to 3B) and found no clear reason to replace Qwen3-1.7B-Base. The newer small Qwen3.5 and Gemma 4 models come with vision built in, which rules them out for this design. The hybrid models (LFM3, Falcon-H1) mix in layers without attention and need custom code. SmolLM3-3B-Base and Granite-4.1-3B-Base score higher on some text tests but are about twice the size. Papers on robot models find that a pretrained language model matters a great deal, but that its general benchmark scores predict robot scores poorly (VLM4VLA). So we train a second version on `ibm-granite/granite-4.0-1b-base` (1.63B parameters, width 2,048, 40 layers, Apache-2.0) next to Qwen3-1.7B-Base through stage 2a and the first 5,000 steps of stage 2b, test both on the same scenes, and keep the better one. Two things change for Granite: the action expert reads 40 layers instead of 28, and the hidden states it reads are normalised, because Granite scales them differently.
- **Why a pretrained vision encoder, fine-tuned.** π1 trained its vision encoder from scratch, which needs far more data than we have. SimVLA 2.0 used this same SigLIP 2 checkpoint on Bridge. With a randomly initialised vision encoder its WidowX score fell from 91.7% to 11.5% (one seed). VLM4VLA found that freezing the vision encoder roughly halves the Bridge score of a Qwen2.5-VL-3B model (48.0% to 23.95%). So the encoder starts pretrained and is fine-tuned with the action losses.
- **Image size:** frames are used at their own 256 × 256 pixels, with no resizing. The encoder gives 256 patch tokens, and the projector merges them into 64. One preprocessing function is used in training and in testing.
- **Robot state:** 7 numbers, given to the language model as one token and also added to the action tokens.
- **Actions:** by default the model predicts 8 future actions and the robot executes 4 before the model predicts again. Sampling uses 10 flow steps. Re-planning, chunk blending and chunk length are tuned on practice layouts in stage 2 (section 4).
- **Knowledge insulation is on from the start.** The action expert reads the language model's keys and values, but its training signal is stopped from flowing back. The language model learns about actions through the FAST action-token loss. LeRobot's `fineart_vla` is the reference we check ours against. There is no comparison without insulation for now; that is an ablation for later.
- **Training schedule, stage 2a (our choice; changed on 21 December, section 8).** Image-text only, with the next-token loss on answers at full weight, for 2,000 steps at a batch of 256. For the first 400 steps only the projector trains; then the language model joins, its rate rising over 200 steps. The vision encoder stays fixed. Learning rates in stage 2a: the projector warms up over 50 steps to 3e-4 while it trains alone, then comes down to 1e-4 over the language model's 200-step ramp; language model 2e-5 (LLaVA-1.5's value for its language model). Every rate then cools down along a half cosine over the last 15% of the steps, to a tenth, before the gate scores the model (section 8, "Second change, same day").
- **Training schedule, stage 2b (copied, untested for us; the vision encoder's part changed on 21 December, section 8).** For about the first 1,000 steps the language model is frozen, and the new parts train: the projector, the action expert, the action-token head, the state input and the ViT action head. The vision encoder joins at step 300, its rate rising over 500 steps. The language model's rate rises linearly from zero over 2,000 steps from step 1,000 and stays constant afterwards. The 1,000 frozen steps are copied from SimVLA 2.0's code. The 2,000-step ramp is an option in that code which its Bridge script leaves off; we switch it on (our choice).
- **Learning rates:** 1e-4 for the new parts (copied from starVLA and SimVLA 2.0), 1e-5 for the language model (copied from starVLA), and 0.05 to 0.1 times 1e-4 for the vision encoder (SimVLA 2.0 used 0.05 on WidowX). The word table is frozen (our choice).
- **No long projector-only stage.** Prismatic found that a projector-only alignment stage is unnecessary and that single-stage training did better. Molmo skips it too. Stage 2a trains the projector alone for only its first 400 steps, as a cheap guard and to measure the gate's baseline, and the frozen start of stage 2b is the cheap safety step for the action parts.
- **Co-training in stage 2b (changed on 21 December, section 8):** image-text examples are added on every optimiser step, with their next-token loss weighted 0.1, about ST4VLA's best ratio of 1:10. The weight is copied from NEO-VLA, a model with a different design. The examples are drawn with these shares (our choice): Bridge grounding 60%, the small spatial sets VSR and CLEVR 15%, VQA 13%, captions 12%; Visual Genome and SAT are left out. The stage-2a checks are rerun at every saved checkpoint; if either drops by more than 5 points, the weight is raised to 0.3.
- **Memory:** on the pilot's same-size stand-in, training everything on one 48 GB card fits at a micro-batch of 32 (43.5 GB) when activations are recomputed, and only at a micro-batch of 8 (44.1 GB) without (measured on a stand-in with random data). Sharded training (FSDP) would split the weights, gradients and optimiser state, an estimated 36 GB, to roughly 9 GB per card on four cards (our arithmetic, not measured).
- **Testing hardware:** running the stand-in for one action chunk (one language-model pass and 10 action-expert steps) at full precision needs 10.4 GB and took 272 ms on an 11 GB card (measured). So simulator testing runs on 11 GB cards.
- **Starting weights are checked at step 0:** the language model's next-token loss on plain text through our code must equal the library's, and the vision encoder's features must equal the reference implementation's.
- **Reference code:** starVLA for the Bridge data loader, the simulator client and a cross-check of the flow head; SimVLA 2.0's code (Apache-2.0) for the vision learning rate and the frozen start; LeRobot's `fineart_vla` for knowledge insulation. SimVLA 2.0 has released no trained weights.
- **No small fallback.** The first small design (SmolVLM2-500M, about 460M in all) is dropped. It is a ready-made vision-language model, so it no longer fits the design, and the plan already depends on 48 GB cards. If those cards cannot be had, the plan is rethought then. The old design is in the git history.

## 4. Stages

There are no control runs for now. Each stage trains one model, which starts from the previous stage's checkpoint and is compared with it on the same starting states. A matched control run is added only when a spare 48 GB card is free to run it at the same time.

**Changed on 21 December 2026 (sections 9 to 12).** Stages 3, 4 and 5 no longer start from the previous stage's checkpoint: each trains from the stage-2a checkpoint inside the joint run, and the table rows for them below are kept only as the old plan.

The old stage 6 (action training for an image encoder) is merged into stage 2, and the old stage 7 is now stage 6.

| Stage | What is built | Steps and batch | Hardware |
|---|---|---|---|
| 0 | Set the table: cluster tests, data download and processing, label join, both simulators running, reproduce a public model's score, memory and speed pilot | none | 11 GB cards, a few short jobs on 48 GB cards |
| 1 | Turning noise into motion: a two-dimensional toy (done), then a tiny policy of about 36M on Bridge | 5,000 × 256 | 11 GB card |
| 2 | The base model: a text-only language model connects to the image (2a), then learns to see and act together (2b) | 2a: 2,000 × 256, image-text only, vision encoder fixed. 2b: 5,000 × 256 first, then continued to 20,000 to 50,000 or more | up to four 48 GB cards on one machine |
| 3 | Imagining the future: future-video prediction added as a fine-tune, language model frozen | 4,000 × 128 | 48 GB card |
| 4 | Saying what you are about to do: subtask text added as a fine-tune (replaced by section 11: π1's reasoning in the joint run) | 4,000 × 128 | 48 GB card |
| 5 | Learning from good and bad attempts: rollouts, a value model, then a policy conditioned on action rank (replaced by section 12: a value expert trained with the policy) | value 3,000 × 128, policy 4,000 × 128 | 48 GB card for the policy, 11 GB card for the value head |
| 6 | The honest scorecard: every checkpoint of the chain on the full test | none | 11 GB cards for testing |

Stage details:

- **Stage 1** has no simulator pass mark. A policy this small is expected to score near zero in the simulator. It passes if its error on held-out data beats the "always predict the average action" baseline.
- **Stage 2** aims for the highest SimplerEnv WidowX score we can reach. It has two parts.
  - **Stage 2a, connecting** (section 8). Image-text only, at full weight, 2,000 steps at a batch of 256, with the projector training alone for the first 400 steps and the vision encoder fixed throughout. It runs for both language models, Qwen3-1.7B-Base and Granite, and its check scores are an early comparison of the two.
  - **The gate before robot training** (evaluation.md, stage 2; the rule is in section 8): on held-out questions, the scores with shuffled images must fall clearly below the real ones, and VQAv2 accuracy and the Bridge box score must both rise clearly above the projector-only baseline that stage 2a records at step 400. If the gate fails, stage 2a trains longer before stage 2b starts.
  - **Stage 2b, the joint run**, starts from the stage-2a checkpoint and adds the robot data, the action parts and the ViT action head; actions and image-text train together from its first step. Its steps are counted from its own start.
  1. A first run of 5,000 steps of stage 2b is a go/no-go check. The working mark is about 15% (our choice), measured on the practice layouts, never on the test tasks. If it falls short, the cause is found and the run is trained for longer.
  2. Then the cheap levers are turned on, each chosen on the practice layouts: re-planning after every step, blending overlapping chunks, chunk length and the number of steps executed, image augmentation (random crops and colour jitter, for the gap between real and simulated images), and careful action normalisation. Settings used when the model runs are compared on one checkpoint. Settings used in training are switched on when the run continues and kept if practice-layout scores and validation loss do not get worse; that is a before-and-after check, not a controlled one.
  3. Then the same run continues to 20,000 to 50,000 steps or more. Nothing is wasted, because the learning rate is constant after the warm-up. Practice-layout scores are checked along the way. The checkpoint that goes forward is chosen from validation loss and practice layouts, never from test scores.
  - Training uses as many 48 GB cards as we can fairly get, up to four on one machine, with sharded training (FSDP). Runs are chained jobs that save and resume across the two-day job limit, so resuming must work before the first long run. We keep to shared-cluster etiquette: no idle reservations, and cards are given back between jobs.
- **Stage 3** (section 9 sets it out): the stage-2b run again with video prediction in the action expert. Targets are the frames 5 and 10 steps ahead (1 and 2 seconds), cut into 128 tokens. Video tokens may look at action tokens; action tokens never look at video tokens. The video loss has a fixed weight of 0.1. A code check: with the weight set to 0, the run must match plain 2b. Letting the video signal reach the language model is a later option.
- **Stage 4** (replaced by section 11) used one short `Subtask:` field, written before the actions and refreshed at every re-plan. It is randomly dropped during training so the model also works without it. The same model is tested with and without its text. The longer motion text is a stretch goal.
- **Stage 5** (replaced by section 12; the length check and the leak rule stay) starts with a check that episode lengths vary enough to carry a signal. The value model never sees the thinking text or the FAST tokens, because both leak the action. Reward is minus one per step with a penalty for failure. The same policy is tested at several requested ranks. A control run with shuffled ranks is an ablation for later. The Q-and-TD version is a stretch goal.
- **Stage 6** tests every checkpoint of the chain on the full test and reports a staircase from the base model through each added idea. A control chain trained for the same steps with nothing added is an ablation for later. It optionally tests the final model on the never-trained-on Google Robot. The expected score is near zero and it is reported as a curiosity.

**Logging, for every training run.** The training code writes `metrics.jsonl` (losses, learning rates and speed at each logging step), sample frames with the predicted action chunk drawn against the true one, and short simulator GIFs for each saved checkpoint, so the project page can show the current run.

## 5. Testing

- **Two simulators, never mixed.** The four standard tasks run in the original SimplerEnv, because only that version can be compared with published tables. Everything else runs on the ManiSkill 3.0.1 copy of the same robot, which is faster and can be extended. Results from the two are reported in separate columns.
- **Fixed settings:** 60 steps per episode (120 for the eggplant task), success judged at the last step, 24 fixed starting states per standard task, full-precision inference. The settings used when the model runs (re-planning, chunk blending, chunk length) are chosen once on practice layouts in stage 2 and then fixed in a new version of the protocol file before any test score of our base model is taken.
- **Checkpoint choice:** from validation loss and practice layouts, written down before testing, never from test scores.
- **Why not the easier setting:** some published scores above 90% use 1,200 steps and count success the first time it happens, and SimVLA 2.0 patches the simulator. Under the standard rule a good model trained on Bridge alone scores about 50 to 70%.
- **Main comparison set:** 576 fixed starting states on the ManiSkill copy. Each stage's checkpoint is compared with the previous stage's checkpoint state by state.
- **Instruction check:** a few test scenes where the same layout is run with different instructions, to check that the model follows the instruction. It is a sanity check, not a baseline. It is needed because SimVLA 2.0 scores 91.7% with no language model at all, which suggests that the standard Bridge tasks barely test language: each standard scene comes with one instruction. It runs on the ManiSkill copy.
- **Extra tasks:** 14 short chained tasks from the LADDER SimplerEnv-Long suite at every evaluation, and about 10 of our own single-step tasks built from existing objects.
- **The camera cannot move** when the real-photo background is used. Camera changes are tested only with the background removed, and labelled as less realistic.
- **Practice and test tasks are kept apart** in one committed list. Rollouts for training are collected only on the 8 practice tasks, only from layouts numbered 1100 and up, and never with test objects. Tuning uses practice layouts 1000 to 1099.
- **Pipeline check before our own model is tested:** first the public open-pi-zero model must reproduce its published average of 68.4% within 6 points using its own script, then our wrapper must match that within 3 points.
- **Rules:** no checkpoint picked from test scores, no extra training decided from test scores, every episode's result published.

## 6. What could block the plan

Three things about the cluster are unknown and are tested first:

1. Whether the simulator can draw images on machines with no screen. Both simulators need the same graphics driver, so this blocks all simulator testing. Fallbacks, in order: a driver configuration fix, a container, the 48 GB-card machines, testing on a rented GPU, and finally a different simulator.
2. How much disk space is allowed.
3. Whether the GPU machines can download from the internet.

Early measurements that decide how fast the plan runs:

- How long the queue for 48 GB cards is, and how many of them we can fairly use at once.
- The pilot answered two questions on a same-size stand-in: the model trains on one 48 GB card with activations recomputed, and it can be run for testing on an 11 GB card. Still open: the speed of FSDP across several cards, an 8-bit optimiser, speed with real data loading, and the new SigLIP 2 vision encoder in place of the stand-in's.

## 7. Open choices

Each has a default so that work is not blocked.

| Choice | Default |
|---|---|
| Licence for the code | Apache-2.0, the same as LeRobot, which this builds on |
| Add a second robot dataset | No in v1; yes in v2 (section 14) |
| Vision-encoder learning rate | 0.05 times the base rate (5e-6) in stage 2b, SimVLA 2.0's WidowX value; 0.1 if the encoder learns too slowly. Fixed in stage 2a (section 8) |
| When to start the ablations | Once the chain works end to end |
| Finish on a real arm | Decide after stage 5 |
| Run order | v1 (Bridge only) now, v2 (the full joint run) after the preparation, each new big stage gated (sections 10 and 17) |

## 8. Stage 2 follows π1's joint recipe (21 Dec 2026)

π1 has no image-text-only phase. It starts from a text-only language model and learns vision and action together in one run, and its vision encoder trains with an ℓ1 action-prediction loss of its own (π1, section 3.1). Our first schedule (sections 3 and 4, as written on 20 December) instead taught the vision encoder in about 7,000 image-text-only steps and added the robot data afterwards. We now follow π1 more closely. Stage 2a shrinks to a short step that only connects the language model to the image, and stage 2b becomes the joint run. The old schedule stays one switch away (`--recipe old` in `train.py`).

**The evidence.**

- **Image-text tuning does not teach the vision encoder to control; action tuning does.** In VLM4VLA (arXiv 2601.03309, Table 4), fine-tuning the vision encoder on image-text data left the control score where it was, while fine-tuning it on Bridge FAST action tokens added 18.1 points.
- **Freezing the vision encoder while the language model learns to read it costs little.** Prismatic (arXiv 2402.07865), PaliGemma and BitVLA all report small or no losses from a frozen encoder during vision-language training. Molmo and LLaVA-OneVision train it at 0.2 to 0.3 times the language model's rate; our old stage 2a used 0.5 times (1e-5 against 2e-5).
- **The vision encoder must train during robot training.** OpenVLA scored 47.0 with it frozen and 69.7 with it trained. SimVLA trains the same SigLIP 2 L encoder at about 5e-6.
- **The ratio of grounding loss to action loss matters.** In ST4VLA (arXiv 2602.10109), a ratio of 1:1 scored 47.2, 1:10 scored 71.7 and 1:20 scored 68.3. Our old "every other step at weight 0.1" is about 1:20.

**What changes.**

| | Old schedule (20 Dec) | New schedule (21 Dec) |
|---|---|---|
| Stage 2a | about 7,000 steps; the vision encoder trains from step 500 at 1e-5 | 2,000 steps; the vision encoder stays fixed throughout |
| Stage 2a data | every training record equally often | Bridge grounding 40%, VQA 12%, captions 48% (was VQA 30%, captions 30% until the second change below) |
| Gate | VQAv2 ≥ 60%, half the Bridge boxes, shuffled images lower | shuffled images clearly lower, and VQAv2 and boxes both clearly above the projector-only baseline |
| Stage 2b image-text | every other step at weight 0.1 (about 1:20) | every step at weight 0.1 (about 1:10) |
| Stage 2b mix | Bridge grounding 40%, Visual Genome 20%, spatial 10%, VQA 15%, captions 15% | Bridge grounding 60%, small spatial sets (VSR, CLEVR) 15%, VQA 13%, captions 12% |
| Vision encoder in 2b | fixed for 1,000 steps, then a ramp to 5e-6 over 2,000 | fixed for 300 steps, then a ramp to 5e-6 over 500 |
| Direct action loss on the vision encoder | none | an ℓ1 head on SigLIP's patch features, weight 0.25 |
| Bridge grounding | 250,000 questions | growing to about 2 million |

**The numbers and why.**

- **Stage 2a lasts 2,000 steps, the first 400 for the projector alone.** Its only job now is to connect the language model to the image tokens. 2,000 steps at a batch of 256 is about 512,000 examples, close to LLaVA-1.5's 558,000-example alignment stage, and it fits in one job on a 71 GB GPU slice. A new projector at 1e-4 settles within a few hundred steps, and 400 steps (about 100,000 examples) is long enough for the projector-only scores to serve as the gate's baseline.
- **The language model's rate in 2a stays at 2e-5,** with one addition: it now rises over 200 steps instead of jumping from 0. Adam's first updates have their full size whatever the gradient, so a sudden start can jolt a model that has not trained before.
- **The vision encoder stays fixed for all of 2a,** for the reasons above: image-text tuning would move it towards features that VLM4VLA found useless for control, and freezing it during this step costs little.
- **Stage 2a's mix drops Visual Genome and the spatial sets.** The gate reads only VQAv2 and Bridge boxes, so 2a needs neither. Captions and VQA are the usual connecting data, and Bridge grounding brings the robot scenes in early.
- **In 2b the vision encoder joins at step 300 and its rate rises over 500 steps to 5e-6** (SimVLA's rate, half the language model's 1e-5). By step 300 the FAST head, the projector and the new ViT head have moved away from their random starts, so the first gradients that change the encoder come from actions and the joint loss rather than from random new parts. The language model keeps its old start (fixed for 1,000 steps, then a ramp over 2,000), so for 700 steps the encoder learns through a fixed language model.
- **Image-text comes in on every step at weight 0.1,** about ST4VLA's best ratio of 1:10. `--text-every 2` brings back the old mode.

**Second change, same day (21 December, after a research round).** We looked again at stage 2a before it first ran, with three research reports on connecting a text-only language model to a vision encoder.

- **The 2a mix moves VQA's share to captions: Bridge grounding 40%, VQA 12%, captions 48%.** VQAv2 answers are one or two words, so a VQA example gives only a few answer tokens of gradient for a whole forward pass. At 30% they took almost a third of the compute for a few percent of the answer tokens. Captions have long answers. The gate still reads VQAv2, and 12% keeps it in the mix.
- **The projector warms up over 50 steps, then trains at 3e-4 while it is alone.** Without a warm-up, Adam's first steps have their full size on a new, random projector. 3e-4 lies between our earlier 1e-4 and the 1e-3 LLaVA uses for its alignment stage, which also sees many more examples than our 400 projector-only steps. Our input scaling (match_input_scale) keeps the image tokens at the size of word embeddings, so the higher rate is safe. When the language model joins at step 400, the projector comes down to 1e-4 over the same 200 steps, so two parts do not take large steps at once.
- **A cool-down over the last 15% of 2a.** Every rate falls along a half cosine to a tenth of its value by step 2,000. Scores taken right after a cool-down are usually higher and steadier than at a constant rate, and the gate scores the final weights. Stage 2b has no cool-down by default (`--decay-frac 0`), so it can be extended; `--decay-frac` can add one before a milestone eval.
- 64 image tokens and SigLIP's final layer stay as they are for v1.
- **The ViT action head** follows π1, section 3.1, which lists an ℓ1 action-prediction loss among the vision encoder's own objectives. One learned query attends over SigLIP's 256 patch features (the shape of SigLIP's own pooling head), and an MLP predicts the normalised 8 × 7 action chunk. It sits on the encoder's output, not on the projector's: on the projector, the loss would also bend the language model's input, and the projector could absorb it and leave the encoder as it was. Its gradient reaches the head and the vision encoder only, so knowledge insulation is untouched. Its weight is 0.25 (`--vit-action-loss-weight`; 0 turns it off). Unlike image-text, it pulls the same way as the main action losses, so ST4VLA's ratio for side tasks does not bound it. It sees no instruction, though, so we keep it well below the main losses, and the ℓ1 gradient stays bounded when its loss is large. Its loss is logged on its own, against the error of always predicting the average action.
- **The 2b mix puts Bridge grounding at 60%** and cuts Visual Genome and SAT. Grounding on robot scenes is the best-supported image-text data for manipulation (ST4VLA, Table 6), and generic image-text tuning did nothing for control in VLM4VLA. Visual Genome is generic boxes on photos, and SAT is generic spatial questions about synthetic house interiors. VQA and captions (25%) keep the language model's text and the gate's VQAv2 score. VSR and CLEVR (15%) are the small spatial sets we keep: spatial relations and counting on real photos and simple rendered objects. They hold about 28,000 records, so 5,000 steps show each about 7 times; we lower their share if the run continues far past 20,000 steps. The mixes are one table in `imagetext_loader.py` (`MIXES`).
- **Bridge grounding grows to about 2 million questions,** because ST4VLA saw its gains only at that size. The new questions arrive as extra D7 shards (`derived/imagetext/records/d7/*.parquet`). The loader reads any number of them, and the sampler weights by bucket, not by file, so more shards spread the same 60% over more records. The gate's held-out questions come from the index alone, so new shards never change them.

**FAST scale 10** (decided on 21 December). Fitted on 30,000 Bridge chunks and checked on 5,000, scale 10 gives a largest round-trip error of 0.116 in normalised units, 22.3 codes per chunk on average and 0.08% of chunks over the 32-code cap; scale 25 halves the error (0.047) but puts 48.8% of chunks over the cap, and scale 50 (0.022) 90%. Scale 10 is the π0-FAST default. Its error is above the 0.02 bound of architecture.md, section 6.6, check 4, and we accept that, because the flow-matching expert makes the real actions and FAST tokens only train the language model.

**The new gate.** The scores are the same as before: VQAv2 exact match, the share of Bridge boxes with IoU ≥ 0.5 (and now the mean IoU), and both again with shuffled images. At step 400, when the projector alone has trained, `train.py` scores the gate on the same held-out questions and writes them to `gate-baseline.json`, with the weights in `baseline.pt`, so the comparison can be made again. The gate passes if both of these hold:

1. **The model uses the image.** For VQAv2 and for boxes, the real-image score beats the shuffled-image score by at least max(2 points, 3 standard errors of the difference).
2. **Training the language model added something.** VQAv2 and the box score each rise over the baseline by at least max(5 points, 3 standard errors of the difference).

The standard error of a difference between two shares p1 and p2, on n1 and n2 questions, is √(p1(1 − p1)/n1 + p2(1 − p2)/n2). On the full held-out sets (about 5,300 VQAv2 and 1,000 box questions) 3 standard errors come to about 3 points for VQAv2 and about 2 to 6 points for boxes, so the 5-point floor usually decides. We drop the absolute bar of 60% on VQAv2: a 2,000-step connecting step on a small language model need not reach it, and the stage-2b go/no-go check judges the model on actions anyway. The gate still reports the absolute numbers and the old bars, and `gate.py --absolute` brings back the old rule.

**21 December, research round (stage 2b).** Before 2b first runs, we went over it once more. These changes are in `train.py` and on by default in 2b; stage 2a and `--recipe old` are unchanged.

- **The LM and the vision encoder start together, at step 200, and reach their full rates at step 500** (each rises over 300 steps; the rates stay 1e-4, 1e-5 and 5e-6, with no weight decay). Under the first plan the LM sat fixed for 1,000 steps and was still ramping until step 3,000, so the 5,000-step go/no-go run would have judged a model whose LM had hardly trained on robot data. 200 steps is enough for the new heads to leave their random starts. This replaces the vision encoder's start at step 300 above.
- **Two gradient clips instead of one.** Early in 2b the new action expert's flow gradient is much larger than the backbone's. With one clip at 1.0 over everything, the larger norm sets the scale and shrinks the other part's step too. We now clip the backbone (LM, vision encoder, projector, state token, FAST parts, ViT head) and the action expert (with the video parts in stage 3) apart, each at 1.0, and log both norms (`--clip-mode joint` brings back one clip). In 2a there is no expert, so nothing changes there.
- **A check on what reaches the vision encoder.** Every 100 steps we measure the gradient norm that reaches SigLIP from the FAST loss, the ViT-head loss and the image-text loss, on 8 examples each. If the action terms fade while image-text stays, the encoder is starving for action signal, and we want to see that in the first thousand steps rather than at the eval. The check reads gradients with `torch.autograd.grad` and leaves the update as it was (a test compares runs with and without it bit for bit).
- **An EMA of the weights for evaluation.** We keep a float32 EMA of every trained weight (decay 0.999, with the warm-up min(d, (1 + s) / (10 + s))) on the CPU, update it every 10 steps, and save it in checkpoints and in `final.pt`. At a constant learning rate, which 2b uses so it can be extended, averaged weights are a cheap way to smooth out the last steps' noise. Whether raw or EMA weights go forward is chosen on practice layouts only, before any test score ([evaluation.md](evaluation.md), section 2.2 and section 6, stage 2). The EMA is separate from stage 3's self-flow teacher (`--ema-decay`).
- **The ViT action head reads the instruction.** On its own the head cannot know which object a frame's actions go for, so part of its loss could never be learned from the image. Its query now gets a zero-started Linear(768 → width) of the instruction's SigLIP 2 text embedding, which stage 0 already cached for stage 1 (P7). That cache has an embedding for every instruction of the training and validation episodes. A learned null vector stands in when there is none, and for 10% of training frames, so the head still has to read the image. The text goes into the head only, never into the vision encoder, so knowledge insulation is unchanged. Validation logs the head's ℓ1 next to always predicting the average action, and again with the null vector, which shows whether the text is used.
- **A wider training crop:** 80 to 100% of the area and a shape ratio of 0.9 to 1.1, the values open-pi-zero and Octo use (was 90 to 100% and 0.95 to 1.05). Evaluation keeps the whole frame.
- **A first-day scorecard.** Validation adds open-pi-zero's action accuracy (the share of chunk steps whose 7 numbers all lie within 0.05, 0.1, 0.2, 0.3 or 0.5 of the recorded ones) and the share of predicted numbers outside −1 … 1. The simulator eval now also records SimplerEnv's own progress flags per episode (object grasped, grasp held, right or wrong object moved). A test runs 32 validation frames through the simulator server and through validation at the same noise and finds the same chunks (largest difference about 1e-6). The gripper actions in Bridge are already binary (on 71,638 frames of two chunks, all but 4 are exactly 0 or 1), so the loader leaves them as they are.
- **No grasp probe on practice layouts yet.** We meant to run the eggplant and spoon tasks on 24 practice layouts at steps 1,000 and 2,000. But SimplerEnv's four standard WidowX tasks take the layout number modulo 24, so layouts 1000 and up are the 24 test layouts in another order. Until practice versions of these tasks exist (evaluation.md, section 4.7), the early checks are the validation numbers, every 250 steps if wanted (`--val-every 250`).

**What this cannot settle yet.** Whether 2,000 steps pass the gate; whether the ViT head helps (a run at weight 0 is the ablation, for later); and whether 1:10 is also the best ratio for our smaller model and data. The old schedule stays reachable for that comparison.

## 9. Stage 3 is 2b plus video, as in π1 §3.3 (21 Dec 2026)

**The decision, in plain words.** For now we do what π1 did. Stage 3 stays the plan of "2b plus video": the action expert changes, the brain (the language model) and the eyes (the vision encoder) do not.

**What that means.** Stage 3 is not a fine-tune on top of a stage-2 checkpoint. It is the stage-2b run again, started from the same stage-2a checkpoint, with the same seed, the same data in the same order and the same steps, and with video prediction added to the action expert (`train.py --stage 2b --video`). We then compare it with the plain 2b run step for step. Knowledge insulation already keeps the expert's gradient out of the language model, and that covers the video tokens too, so the vision encoder and the language model train exactly as in plain 2b, from the FAST loss, the ViT action head and image-text. The two runs differ only in the video part. `--video` is one flag on the 2b run and combines with the others; stage 4 adds reasoning into the same run, and the final π1-style run is 2b plus video plus reasoning. A short bolt-on run on a finished 2b checkpoint (`--video-debug-from`, a few hundred steps) exists only as a cheap check of the video loss before the real run.

**What we copy from π1, section 3.3.**

| π1 | Ours |
|---|---|
| One generation expert, trained from scratch, predicts the action chunk and future video latents in a single sequence, both by conditional flow matching, in one forward pass | The same: 8 action tokens, then the video tokens, in one pass of the 0.44B action expert |
| Future latents from a frozen video VAE (Wan) | Wan 2.1 latents of frames t+5 and t+10 from the P8 cache |
| Asymmetric mask: noisy video features attend to the actions, never the other way round, so inference needs no video | The same. With video tokens dropped, the action velocity is unchanged |
| Knowledge insulation: the expert reads the backbone's keys and values without its gradient reaching the backbone | The same stop-gradient, for video tokens as for action tokens |
| Decoupled noise schedules: π0's β schedule for actions, a heavily noise-skewed one for video | Actions keep τ = 0.999 · Beta(1.5, 1) + 0.001; video uses a shifted logit-normal (below). Each sample draws its action and video times independently, the video ones from their own random-number generator |
| One shared time projection, with zero-initialised per-layer offsets, applied to every RMSNorm, so tokens at different noise levels each get their own conditioning (π1 cites Wan and PixArt-α, whose "adaLN-single" is this design) | The same on the video tokens (below for the action tokens) |
| Video self-flow [Chefer et al. 2026] as an auxiliary loss | The paper's method at our scale (below) |

**What we chose where π1 gives no details.** Each line gives the reason and where it came from.

| Choice | Reason | Source |
|---|---|---|
| Frames t+5 and t+10, 64 tokens each (4 × 4 patches of the 16 × 32 × 32 latent), a learned 8 × 8 spatial embedding | 1 and 2 seconds at 5 frames per second; the token layout of architecture.md, section 7 | our earlier decision (section 4) |
| Positions on the action time axis: the current frame at p + 1 (with action 0), t+5 at p + 6, t+10 at p + 11 | π1 indexes positions "from a shared time origin"; we have one camera and the language model's one-axis rotation, so only the time axis | π1, section 3.3, reduced to one camera |
| The clean latent of the current frame as 64 more tokens, at noise level 0, seen by the video tokens only | π1's "no video co-training" ablation keeps "VAE latents as inputs", so π1 feeds clean latents in. We keep them out of the actions' view, so the robot never needs the VAE and the actions never depend on anything video. `--no-video-context` drops them | π1, section 5.5; our choice |
| Video noise schedule: τ = sigmoid(N(0, 1) + ln 3), a logit-normal shifted towards noise; median 0.75, 86% of draws above 0.5 | Self-Flow trains its video model on Wan latents with a logit-normal schedule shifted by α = 2.95; we round it to 3. It replaces LeRobot FastWAM's 5u / (1 + 4u), which skews about as much (83% above 0.5) but puts more draws at the extremes. `--video-shift` | Self-Flow, appendices A.2 and C |
| The adaptive RMSNorm on video tokens only; action tokens keep stage 2b's π0-style time input | So that the two runs differ only in the video part, and a video weight of 0 reproduces plain 2b. π1 conditions every token this way; `--action-adarms` gives that form | our choice |
| Scale and shift on every RMSNorm (attention, MLP and final), no gate; the last layer of the shared projection zero-initialised too | π1 names only RMSNorm and zero offsets. A zero last layer makes every adaptive norm the plain norm at step 0, as adaLN-Zero does in DiT | π1; DiT |
| Self-flow, at the paper's settings: an EMA teacher (decay 0.9999); 10% of the video tokens at a second time s, the rest at t, both from the video schedule; the teacher sees every video token at min(t, s); the student's layer 0.3 L through a projection head MLP(1,024 → 2,048 → 2,048 → 1,024), with PyTorch's default init as in REPA, is pulled towards the teacher's layer 0.7 L by cosine similarity; γ = 0.8 | The paper's video settings (R_M = 0.1, layers 0.3 D and 0.7 D, γ = 0.8, an EMA teacher, a head of about 10M parameters in REPA's shape). The teacher is an EMA copy of the expert and the video parts only, about 1.8 GB in 32-bit, plus one pass without gradient through 70% of the expert per micro-batch: affordable, so we keep the faithful version rather than a cheaper stand-in. `--self-flow-weight 0` turns it off | Self-Flow, sections 3.3 and A.3 |
| The EMA decay warms up as min(0.9999, (1 + n) / (10 + n)) at step n | At a flat 0.9999 the teacher would still be about 60% the random start after 5,000 steps; the paper trains far longer than our go/no-go run | our choice; the usual EMA warm-up |
| Loss: L_2b + 0.1 × (L_video + 0.8 × L_self-flow), L_video a plain mean squared error over the latent numbers | π1 gives no weight; 0.1 is our earlier decision; the self-flow term sits inside the video weight, as in the paper's L_gen + γ L_rep | section 4; Self-Flow |
| Latents rescaled per channel to unit scale, (z − mean) / std, with statistics from 4,096 frames of the cache's training episodes, kept in the checkpoint | The cache uses Wan's published constants, measured on Wan's own videos; on Bridge the channel standard deviations come out at 0.29 to 0.51. Flow matching mixes the data with unit-scale noise, so data at a third to a half of that scale has 4 to 12 times less signal power at every τ: an extra, unplanned shift towards noise on top of the chosen one, and a velocity target dominated by the noise. Per channel, because the channels differ by almost a factor of 2. Training-split statistics only, as for every other statistic | data.md, P8; our choice |
| Which samples carry video | Both runs draw robot samples from all Bridge training episodes in the same order. A sample from a cached episode gets the video loss; any other trains exactly as in plain 2b. The cache holds about 9,000 of about 34,700 training episodes, so about a quarter of the robot samples carry video. The comparison stays fair either way. We recommend encoding the rest before the real run: all stage-2 frames come to about 40 GB and about 3 to 4 GPU-hours on 11 GB cards at 108 frames a second, under 1% of the 2b run's compute, and then every robot sample carries video, as in π1. The code needs no change for that | our choice |
| The action expert recomputes its activations in the backward pass when video is on | Its sequence grows from 8 tokens to 200; without recomputing, its activations would add about 15 GB at a micro-batch of 64 | our arithmetic [est] |

**What plain 2b is, next to π1's ablation.** π1's "no video co-training" model drops the video loss and keeps the VAE latents as inputs. In our design the action tokens never see any video token, so latent inputs without a video loss cannot change the actions at all: plain 2b, which has no video tokens, is π1's ablation in effect. We use it as the baseline and do not train a third run.

**π1's own numbers, for context** (π1, figure 17, short-horizon tasks): without video co-training, 44.0 successes per hour and 76% task progress; with it, 49.9 and 83%. Its ablations matched the number of robot samples seen in training, as our two runs do. The no-video model did not go on to π1's longer-horizon round.

**What this cannot settle.** Whether a video loss that reaches only a 0.44B expert changes it enough to show on our test; π1's expert sits next to an 8B backbone and trains on far more data. Each run is one seed, so a small difference stays within run-to-run noise (evaluation.md, section 5.4). And whether the shift of 3 is skewed enough: π1 says only "heavily".

## 10. No bolt-ons, and two runs: v1 and v2 (21 Dec 2026)

**The decision, in plain words.** Stages 3, 4 and 5 are no longer pieces added to a finished model. As in π1, every piece (video, reasoning, the value expert, and later visual memory) trains from the same stage-2a checkpoint in one joint run. In the user's words (spelling tidied): "even in stage 5 we won't just bolt a value expert, we will do what we did in stage 3 and 4, which is go from start". Section 9 already did this for video. This section extends it to stages 4 and 5 and overrides the fine-tune lines of sections 1, 3 and 4.

**How we measure a piece without bolting it on.** π1 measured its pieces in two ways (π1, section 5.5): by switching a piece off at test time in the same trained model, and by training a separate model without it. We do the same.

| Piece | How we measure it | π1's matching ablation |
|---|---|---|
| Video (stage 3) | Separately trained runs: plain 2b against 2b + video, step for step (section 9) | "no video co-training", a separate model |
| Reasoning (stage 4) | The same model with reasoning off at test time | "no reasoning", switched off at inference |
| Value expert and advantage (stage 5) | The same model at quality level q = 0 at test time, which is plain behaviour cloning | "no advantage", q = 0 at inference |
| Visual memory (v2) | The same model with history off at test time (current frame only) | none in π1 |
| The whole recipe | v2 against v1's best run, on the same test | "Qwen3-VL base" is the nearest |

A test-time switch measures how much the trained model relies on a piece. It does not measure what training with the piece did to the rest of the model. Each note says which of the two a number is.

**Two runs.** In the user's words: "what if we do this preparation and run our 2b and other stages in parallel, and when prep is done we go back and restart with the lessons?" We agreed on this framing:

- **v1, now: Bridge-only robot data.** Plain 2b, then 2b + video (stage 3, already coded as `--video` on the 2b run), and maybe a light reasoning run (2b + video + reasoning on the first labelled Bridge chains) [open: whether it runs before v2]. v1 tests the recipe end to end, measures speed and memory, and its checkpoints collect the simulator practice runs that v2's value expert needs (section 12). Its single-frame, single-robot runs keep every v1 comparison as clean as section 9's.
- **v2, after the preparation: the full π1-style joint run** from the same stage-2a checkpoint, with v1's lessons: broad robot data (section 14), visual memory (section 13), video (section 9), reasoning (section 11), the value expert (section 12) and the simulator long demos (section 15), all together from step 0.
- **Why 2a carries over.** Stage 2a trains only the projector and the language model on image-text data. It sees no robot actions and builds no action parts (its Bridge grounding questions use Bridge frames as images, not as robot data). So v2 can start from it unchanged. The new history embedding is zero for the current frame (section 13), so at step 0 v2 reads the current frame exactly as 2a did.
- **What carries over from v1 to v2:** the run-time settings chosen on practice layouts (chunk length, re-planning, blending), the learning-rate schedule if v1 shows a problem with it, the measured speed and memory, the failure modes, and the reasoning-label pipeline. v1's weights do not carry over, apart from their use as practice-run policies.

**Compute, said honestly.** v2 costs several times more than the earlier estimates in section 1, which priced a single-frame, Bridge-only model. Per robot sample, the language model reads about 6 frames instead of 1 (384 image tokens instead of 64) and writes reasoning text on about half the samples; our token arithmetic gives about 550 to 750 tokens per sample against about 110 in plain 2b, and the vision encoder runs on up to 6 frames instead of 1 [est, not measured]. The value expert adds a third set of weights reading the same keys and values, and the broad data set needs more steps to cover. Together, a v2 step costs roughly 4 to 8 times a plain 2b step [est]. We do not trust that range: the v2 pilot (section 17) measures it before any long run, and the budget in section 1 is re-priced from that measurement.

**What this cannot settle yet.** The v2 step count and batch; whether v2 matches v1's number of robot samples for the comparison (π1's ablations matched robot samples, section 9); and whether a light reasoning run in v1 is worth its labels before the full dataset exists.

## 11. Stage 4 is π1's full reasoning stack in the joint run (21 Dec 2026)

**The decision, in plain words.** Stage 4 follows π1, section 3.5, in full: visual and text memory, task-level reasoning with coordinates, a subtask, motion-level reasoning, then actions, all in one sequence, trained in the joint run from the 2a checkpoint (section 10). It replaces the earlier plan of one `Subtask:` field added in a 4,000-step fine-tune. In the user's words (spelling tidied): "stage 4 will be updated and that's what I want of course :) ... we will have to do our own dataset for chain-of-thought type data ... push to HF for the community".

**What π1 does** (π1, section 3.5). Its memory follows MEM [arXiv 2603.03596]: a short visual memory (section 13) and a long text memory, which π1 extends with a plan section of open and done subtasks and a list of task-relevant objects with their state. The model reads the previous inference's memory and writes an updated one. Task-level reasoning, every 1 to 2 seconds, describes the scene for the task, checks whether the last subtask worked, citing what the image shows, corrects the memory, and picks the next subtask after checking its preconditions. Motion-level reasoning, every 250 ms or so, describes the manipulated objects and their contacts, states the goal for the next few seconds and the motion that reaches it. The action expert reads the latest motion-level reasoning. A reasoning-effort token switches between short and long reasoning.

**What we build.**

- **One sequence per training sample:** the image(s), the instruction and the state; then `<memory>` (the previous task-level step's memory, as input); then the model writes `<effort>`, `<think>` (task-level, with object coordinates on the 0–1000 grid), `<subtask>`, the updated `<memory>`, `<motion>`, and the FAST tokens. The exact fields, limits and cadence are the P13 format in [data.md](data.md), step P13 (task level every 8 frames, 1.6 seconds; motion level every 4 frames, 0.8 seconds, our re-plan interval).
- **The action expert reads the backbone's keys and values, reasoning tokens included,** with the gradient stopped (knowledge insulation), as for the prefix in stage 2.
- **Losses:** next-token cross-entropy on the reasoning text, FAST cross-entropy, and the flow loss behind the knowledge-insulation wall. Training uses teacher forcing: the reasoning in the sequence is the label text, never the model's own.
- **Reasoning dropout of about 50%,** so one model runs with or without thinking. We split the dropped half between no text at all and the subtask alone, so that π1's "no reasoning" mode (instruction to subtask to action, π1, section 5.5) and a bare policy are both in the training distribution [ours; the split is open].
- **The effort token** is optional at first: `low` gives a short `<think>`, `high` the full one [src: π1, section 3.5; whether we use it at test time is open].
- **At test time** the model writes the reasoning by greedy decoding at each step of the cadence, and the action expert reads it. The simulator waits for the model, so slow decoding does not cost success as it does on π1's real robots; we report the time per control step instead.

**π1's own numbers** (π1, figure 17; we checked them in the report). The "no reasoning" model is the same model with reasoning switched off at inference. Short-horizon tasks: 41.7 successes per hour without reasoning against 49.9 with it, and 78% against 83% task progress. Longer-horizon tasks: 6.5 against 9.8 successes per hour, and 71% against 79% task progress. π1's "no reasoning" still predicts a subtask; it drops the rest.

**Our own reasoning dataset.** No open Bridge labels cover π1's fields, and the steering labels we planned to use have no licence (section 2). So we make our own and publish it on Hugging Face for others.

- **Labeller:** Qwen 3.5 397B, an open-weight model, labels Bridge chains (section 13: neighbouring episodes of one session, in recording order). We first chose Claude Sonnet, but Anthropic's terms do not allow training a model on Claude's outputs without written permission, so on 21 Dec 2026 we switched to an open model whose outputs we may train on and publish. Our object detector supplies every coordinate; the labelling model writes object names, never numbers, and `fill()` adds the points (P13).
- **MEM-style rules:** one label set per chain, written in order; the memory updates only when a subtask succeeds; a failed step stays open in the plan; 10 to 20% of training samples get a stale or corrupted input memory with the correct target, so the model learns to repair its memory [src: MEM].
- **Automatic checks:** the memory at time t mentions nothing that happens after t; the plan items map one to one onto the chain's segments; every named object is found by the detector at that frame; the memory length stays under its cap. We also audit 100 chains by hand.
- **Licence** [open]: our labels and code would go out under an open licence, with the Bridge frames referenced, not copied; we check the terms for publishing model-written labels before release.

**What changes elsewhere.** The ECoT steering labels and the one-field `Subtask:` format (data.md, section 5.3) drop out of the plan; the old fine-tune design is in the git history. The value expert never reads any of this text (section 12). The Bridge grounding questions with gripper traces stay in the image-text mix, because the reasoning text writes object points, not future gripper paths [check against P13 before v2].

**What this cannot settle yet.** Whether a 1.7B language model writes useful reasoning at all; how good the open model's labels are on Bridge's short, low-resolution clips (the hand audit answers part of this); and whether reasoning helps on short single-step tasks or only on chains, which the long-task test (section 16) is built to show.

## 12. Stage 5 is a value expert trained with the policy (21 Dec 2026)

**The decision, in plain words.** Stage 5 follows π1, section 3.4: a value expert with its own weights, attached to the backbone, trained at the same time as the policy in the joint run. In the user's words (spelling tidied): "even in stage 5 we won't just bolt a value expert, we will do what we did in stage 3 and 4, which is go from start". It replaces the earlier design: a small head on stored features of a frozen language model, trained separately with cross-fitted labels, followed by a rank-conditioned fine-tune (sections 3 and 4 as written on 20 December).

**What π1 does** (π1, sections 3 and 3.4). The value expert has separate weights and reads the backbone's keys and values, like the generation expert, under knowledge insulation. It learns a value function V and a Q-function together, for the reference policy, with a distributional temporal-difference (TD) loss; π1 needs Q to compute quantiles for actions. The advantage is a continuous quantile q ∈ [0, 1] that says how good an action is compared with other actions in the same situation. The policy is conditioned on q: q → 1 extracts near-optimal behaviour, and q = 0 is standard behaviour cloning. Training the value functions with the policy amortises the backbone's cost, and they inherit the policy's context and data mix.

**What we build** (architecture.md, section 9).

- **The value expert:** a third expert beside the action expert, reading the language model's keys and values with the gradient stopped, so the value loss never reaches the backbone [src: π1]. Its size is open: the action expert's shape (about 0.44B) or half its width (about 0.15B) [est; open].
- **V and Q, learned together** with a distributional TD loss over return bins. Rewards follow the earlier plan: −1 per step and a penalty for failure [copied: π*0.6]. A slow (EMA) copy of the value expert gives the TD targets [ours].
- **Advantages computed on the fly** during training, as a quantile q ∈ [0, 1]. The policy sees q in its input, as π1 does; with probability 0.25 it sees q = 0, and otherwise a random fraction of the action's quantile, so q = 0 always means "any action", which is behaviour cloning [copied: `quac-rl`; π1's q = 0 meaning]. At test time q goes near 1; the exact value is chosen on practice layouts only.
- **A warm-up:** while the value expert is still near its random start, its quantiles are noise, so the policy sees q only after the value loss settles [ours; the step is open].
- **Leak rules.** V never sees the reasoning text, the FAST tokens or the action chunk. Q sees the action chunk but no reasoning written after it; by default it sees exactly what V sees plus the action [ours]. Both read the input memory, which holds only the past (section 11's checks guarantee that) [ours; open].

**Data.** The robot demonstrations (Bridge, and in v2 the broad mix) count as successes. In v2, SOAR adds real WidowX successes and failures in equal numbers, for the value expert only (section 14). Simulator practice runs, with successes and failures, come from v1 checkpoints (the licence of the simulator assets they render is open, section 14), on practice tasks only, with the strict practice and test split of section 5 and evaluation.md, section 4.8. The episode-length check of section 4 still runs before any value compute: demonstrations of one task must vary in length enough to carry a signal.

**π1's own numbers** (π1, figure 17; checked in the report). The "no advantage" model is the same model run at q = 0. Short-horizon tasks: 44.8 against 49.9 successes per hour, and 79% against 83% task progress. It did not go on to the longer-horizon round.

**What we lose against the old design, and how we watch for it.** The old design kept the language model frozen and cross-fitted the labels, so no frame was scored by a value model that had trained on it. A value expert trained with the policy sees every episode, so it can memorise episodes and give over-confident advantages on training data. We log the value checks of evaluation.md (stage 5) on held-out episodes from the start of the run, and keep two remedies ready: compute q from the slow copy, or split the episodes in two halves with one value output head per half [open].

**What this cannot settle yet.** π1's exact advantage formula, reward and discount are not public; how q is taken from V and Q (the rank of Q − V among recent samples of the same source, or the position of Q inside V's return distribution) is open; and whether nearly all-success demonstrations plus a few thousand simulator runs carry enough signal.

## 13. Long tasks and visual memory (v2) (21 Dec 2026)

**Bridge is continuous play.** The Bridge team recorded without resets: the operator ran one task after another in the same scene, so consecutive trajectories in one recording session often join up (BridgeData V2 paper, arXiv 2308.12952). The raw release keeps the session folders: `raw/<source>/<env>/<task>/<NN>/<YYYY-MM-DD_HH-MM-SS>/raw/traj_group0/traj<i>/`, which holds 50,420 teleoperated trajectories in 2,379 sessions [measured]. We sampled consecutive pairs and checked whether the next trajectory starts where the last one ended (time gap and arm jump). The share that join up: bridge_data_v2 69%, rss 88%, icra 82%, bridge_data_v1 0% [measured on a sample]. That gives about 37,000 chainable trajectories in about 1,564 sessions [est from the sample]. Details are in data.md, section 13.

**How we chain.**

- **Link classes:** continuous (keep); an arm jump within the same scene (keep, but mask the action loss across the gap and put a gap marker in the history); a different scene (cut).
- The TFDS release splits sessions at random between train and validation, so we merge the two before chaining, and then split by whole session [ours].
- **A control run** trains on chains made of random joins, to test whether real continuity matters.
- **Training windows** hold 2 to 10 subtasks, and 30 to 50% of samples stay single episodes [sweep].

**Visual memory** (π1, section 3.2; MEM). The model sees the current frame and 5 past frames at 1 Hz, 64 tokens each. Each past frame gets a sinusoidal time-offset embedding that is zero for the current frame [src: MEM, which sets e(0) = 0], so the current frame looks exactly as in 2a. Positions stay one-axis (1D RoPE), the frames in time order [ours, as in architecture.md, section 1.6]. History dropout: 80% of samples see the full history, 20% see 0 to 4 past frames, and each past frame is also dropped with probability 0.1 [ours].

**The copycat risk.** A policy that sees past frames can learn to repeat the last action instead of reading the scene (de Haan et al., arXiv 1905.11979). BPP (arXiv 2602.15010) reports that naive history often hurts for this reason. Our checks: closed-loop success with and without history; the same with shuffled history; a probe that reads the previous action from the model's features; the stuck-or-repeat rate in rollouts; the autocorrelation of actions; and the offline loss at sharp action changes.

**Why it is worth trying.** On Bridge and SimplerEnv WidowX, ContextVLA (arXiv 2510.04246, table 6) raised π0 from 41.8 with 1 frame to 47.8 with 8 raw frames and 56.2 with 8 frames pooled.

**What this cannot settle yet.** Whether the past frames go through the vision encoder with its gradient on, or without it to save compute [open]; how many sessions survive the link checks once the whole release is measured, not a sample; and whether history helps on the 60-step standard tasks at all, or only on the long-task test (section 16).

## 14. Broad robot data, permissive licences only (v2) (21 Dec 2026)

**The decision, in plain words.** v2 trains on several robots, not Bridge alone. In the user's words (spelling tidied): "I'm more inclined to a broad set of datasets and robots". v1 stays Bridge-only, and section 2's "Not used" line and section 7's "no second robot dataset" now apply to v1 only.

**The sets** (data.md, section 12, rows marked "planned, v2"):

| Robot | Data |
|---|---|
| WidowX | Bridge; SOAR for the value expert only (24 December, below) |
| Google robot | Fractal (RT-1) |
| Franka | DROID, about 76,000 episodes and about 1.7 TB |
| SO-100 and SO-101 | LeRobot community datasets |
| Optional | Taco Play, BC-Z, Language-Table |

- **Licences.** Only permissive licences. We skip sets under non-commercial or no-derivatives terms: AgiBot World, Galaxea, EgoDex, EPIC-KITCHENS, and the non-commercial parts of RH20T. The code stays Apache-2.0 and the weights stay fully open. A separate research-only model on non-commercial data is only a later option.
- **SOAR is in, for the value expert only** (24 Dec 2026). Its data has no public licence, and we now have approval to use it. It is an exception to the permissive-only rule. It never trains the policy, and we never redistribute it: the raw and packed data stay in private storage. It enters in pairs, as many successes as failures in every robot and scene, because a source that only fails teaches "this lab fails" instead of "this attempt fails". The labels come from a vision-language model, so we keep a success only when the gripper shows a grasp, a carry and a release ([pilot](pilots/2026-12-24-soar.md)). It is packed and tested: 5,519 successes and 5,519 failures.
- **Still to check:** the licences of Taco Play, SSv2 and each Open X-Embodiment subset. ShareRobot states no licence, so it stays out.
- **The Google robot.** Fractal in training means the Google robot is no longer unseen in v2. Its SimplerEnv tasks become a second benchmark (section 16), and v1 keeps the never-trained-on test. Section 2 rejected Fractal as a way to raise the WidowX score; v2 takes it for breadth, not for that.

**The mix.** We weight each task-robot pair by n^0.43, where n is its number of samples, as π0 does; Bridge has a guaranteed share and every source has a cap [ours for the share and caps; open]. We train on the mix, then finish Bridge-heavy, about 80% Bridge.

**The evidence.** RoboVLMs (arXiv 2412.14058) studied cross-embodiment data for VLAs. Octo reports 43% with Bridge only against 83% with its mix. DROID co-training reports +22% in distribution and +17% out of distribution.

**What the code needs:** padded action vectors with a mask; an embodiment tag; fixed camera slots; per-dataset quantile normalisation; chunks that span the same time on every robot; and a FAST tokenizer that can be swapped per embodiment.

**Image-text in v2** (licences checked on 21 Dec 2026; EgoPlan-IT dropped as CC BY-NC, SSv2 dropped as research-only, ShareRobot states no licence): the stage-2b mix stays as it is (section 8), and v2 adds Cosmos-Reason1's Bridge part (CC BY 4.0), RoboVQA (Apache-2.0) and a subset of RefSpatial [check: EgoPlan-IT's licence].

**The simulator assets** (decided 21 Dec 2026). The ManiSkill Bridge assets carry conflicting licence statements, and we treat them as non-commercial (data.md, section 9.3). We keep the original assets and train only on the rollouts we record with them: the practice runs for the value expert and the simulator long demos (section 15). The user judged this fine. The rollouts are our own recordings of our own policies, and they include none of the asset files. We never publish or redistribute the mesh or texture files. The model card says that part of the training data is renders of simulator assets whose licence may be non-commercial, and explains why we judge this acceptable.

**What this cannot settle yet.** The caps and the Bridge share; how many camera slots v2 uses (DROID has three cameras, Bridge's plan uses one); whether 1.7 TB of DROID fits the storage we have, or only a subset; and whether the broad mix helps the WidowX tests or only the breadth.

## 15. Simulator long demos (v2) (21 Dec 2026)

**What we add.** Long demonstrations collected in simulation, to give v2 chains, recoveries and labels that Bridge lacks. We use RL4VLA's ManiSkill fork (arXiv 2505.19789) with its WidowX motion planner, chain skills into long tasks, add recovery demos in the style of FailSafe (arXiv 2510.01642), and write the labels from the simulator's state.

**Strict separation from the test.** No test meshes, no test overlay photos, other layouts, and each scene's distance to the test grid logged. A 22M policy reached 94.8% with demos near the test grid (arXiv 2606.04233), so a jump on the standard tasks after these demos join training is a leak flag, not a result. Models trained on them carry `sim_data=true` (evaluation.md, rule R8).

**How much.** About 20,000 to 50,000 episodes; we sweep the simulator share of robot samples at 10%, 25% and 50%.

## 16. The long-task test (21 Dec 2026)

The four standard tasks test 60-step single moves and cannot show what memory, reasoning or chains add. So we build a long-task test, set out in evaluation.md, section 4.10: about 40 tasks (single-step calibration tasks, 12 chains, 6 memory tasks, 6 recovery tasks, 6 language tasks, plus distractor versions), each on 24 layouts with 3 seeds. It reports success, progress, average chain length and recovery rate, with Wilson intervals and the STEP sequential test (arXiv 2503.10966). Published baselines run through the SimplerEnv-OpenVLA fork. The test seeds are frozen before training, and a third of them stays private. If LADDER's SimplerEnv-Long (arXiv 2610.18053) code covers these tasks, we adopt it rather than build our own. The Google-robot SimplerEnv tasks are a second benchmark for v2.

## 17. Stage gating (21 Dec 2026)

Before any new big stage (v2, or any run that adds a new piece), three steps come in order: a research round, then a pilot, then the user's go. If the user is asleep, we proceed after the pilot and report. The pilot measures speed and memory, runs the step-0 checks, and trains long enough to see every loss fall.

## 18. Stage 4 in v1 continues stage 3 (24 Dec 2026)

**The decision, in plain words.** On 24 December at 23:43 UTC we stopped stage 3 (`s3-qwen3-1`) at step 21,200 and started stage 4 (`s4-qwen3-1`) from stage 3's full checkpoint at step 20,800. It runs on 2 H100s and ends at step 30,000, likely around midday on 25 December (about 750 steps an hour). The measured speed will be added here.

**What it adds,** all in the same model:

- **Reasoning:** our Bridge reasoning text, cleaned. Of the labelled samples, 50% get the full text, 25% the subtask alone and 25% no text. The text loss has weight 0.8. Reasoning is off at test time.
- **The value expert:** V, how well things are going, and Q(s,a), how good an action chunk is. It changes no other weight.
- **Best-of-N:** draw N action chunks and keep the one with the highest Q. We use it only if the value checks pass; otherwise N stays 1. v1 does not feed the quality level q of section 12 to the policy.

**The graft check passed.** All 1,115 optimiser states moved by name, and the first step matches stage 3 exactly.

**The schedule.**

| Steps | What happens |
|---|---|
| 20,800 to 21,800 | the value expert warms up |
| up to 25,000 | everything at its peak learning rate |
| 25,000 to 30,000 | cosine down to 0.1x |

We keep the weights at 22,000, 24,000, 26,000, 28,000 and 30,000 steps, and run the simulator test on each.

**What this changes in section 10.** Section 10 says every piece trains from the stage-2a checkpoint. Stage 4 in v1 is an exception, because reasoning and the value expert join at step 20,800. v2 still trains every piece together from its own stage 2a.

**What we can and cannot compare.** Stage 3's last test is the one at 20,000 steps: 31.2% plain and 37.5% with adaptive decoding. So 20,000 is the last step for stage 3 against stage 2b. A stage-4 score above stage 3's does not show which addition helped, because stage 4 also has more training steps and the cool-down. The fair tests are inside stage 4: reasoning on against off, and best-of-N against N = 1, on the same checkpoint.

**What we publish.** Stage 4 uses private data, so it has no public run page or weights for now. Results will be posted; weights stay private for now.

## 19. v2 predicts V-JEPA 2.1 features, not video (31 Dec 2026)

**The decision, in plain words.** π1 predicts video, and v1's stage 3 did the same with Wan 2.1 latents. v2 predicts the features of V-JEPA 2.1 instead, a frozen vision model (ViT-L, MIT licence, run at 256 pixels). The rest stays: a text-only Qwen3-4B, SigLIP 2, FAST tokens, a flow-matching action expert, reasoning and the value expert. **The 4B model has not been trained with this design yet.**

**How it works.**

- **64 future rows in the action expert.** They form an 8 × 8 grid over the picture. Each row starts from what the language model sees in its own square, and the rows are read out after three quarters of the layers. In one forward pass they predict two things: the change in features from now to 0.8 and 1.6 seconds ahead (0.6 and 1.2 on human video), and the features of two-frame clips [now, later]. The actions read the rows, on 85% of the samples in training. The rows never read the actions.
- **64 future queries in the language model.** They predict the same targets, so this loss also trains Qwen3, the projector and SigLIP 2. No other token reads them. They exist in training only.
- **On the robot** V-JEPA 2.1 never runs, nothing is decoded and the 64 queries are dropped. The 64 rows stay, because the actions read them, and they add a little work. The Wan VAE, which the earlier v2 design ran on the current frame, is gone.

**Why.**

| Question | What we measured | Reading |
|---|---|---|
| Does future prediction with V-JEPA help? | 1-to-1 test with V-JEPA 2 at 1.7B, 288 tries: +10.4 points at step 10,000 (95% range 4.9 to 16.0), higher at every EMA checkpoint, and 42.4% against 37.2% at step 27,172 (+5.2, range -2.1 to 12.2) | Clear early, within noise at the end. One seed each. |
| Which encoder gives a clean target? | One grey level of pixel noise, as a share of what real motion does, on 1,000 windows from 500 Bridge episodes: V-JEPA 2 last layer 40.6%, V-JEPA 2 layer 12 9.6%, V-JEPA 2.1 at 256 pixels 0.9%. Same encoder speed | 2.1 is much cleaner. |
| Does 2.1 give better actions? | 1,400 steps at 1.7B, one seed: action loss 0.2215 with 2.1, 0.2236 with V-JEPA 2 layer 12. A step about 4% slower | Too close to call. We chose 2.1 for its target. |
| Does the final code run? | One GPU, 1.7B model: no NaN, losses within noise, about 6% faster a step with three speed options together, over 20 steps | It runs. 4B on 8 GPUs is not tested. |

**The settings.** `--no-video --jepa-future 1 --jepa-look 1 --jepa-weight 0.1 --jepa-joint 0.5 --jepa-lm-queries 0.1 --jepa-side 256 --jepa-human-weight 1 --jepa-sample-cap 4 --reason-denom 390`. `--jepa-human-weight` and `--jepa-sample-cap` share the loss fairly. Human video was 17 to 18% of the samples but about 25 to 34% of the prediction loss, so robots and people now get their own score, weighted by their samples. One sample can count for at most 4 times the median change of its group.

**The data changes.**

- **BC-Z goes to 0.** In 3,028 of 7,401 episodes where the jaws move (41%, in the quarter of the set we checked), the stored gripper command stays "open" while the jaws close or hold. Its 2.51% goes to the other demonstration sets in proportion. The value data, human video and ArmNetBench keep their shares.
- **SO-100 and SO-101** (`--so100-mirror 0.5 --so100-owner-power 0.5 --so100-cam-drop 0.2`): half of the samples are mirrored, unless the text names a side or a chess square; the 240 owners weigh like about 142 equal ones instead of about 75; and a fifth of the samples with a wrist view lose the main picture. No full run has used these yet.

**A new arm needs a fine-tune.** The 1.7B model does not work on arms from owners it has never seen. We fine-tuned it for 500 steps on each of eight such SO-101 sets, with 8 demos to train on and 2 held out. All eight got better: the average match rose from 0.53 to 0.84 and the average error fell from 13.5 to 7.6 degrees, in 13.5 to 16.2 minutes on one GPU. These are recordings; no real arm has tried it yet.

**Still to do before launch.** A 400-step drill of the 4B model on 8 GPUs with these settings. It measures the real speed. Until then, 18 to 19 days on 8 H100s for 750,000 steps is an estimate.
