# Decisions

This file records the choices made after four rounds of research and review on 19 and 20 December 2026. Where another document in this repository disagrees with this file, this file is right and the other document should be fixed.

Nothing here has been run yet. Every speed, cost and score is an estimate until the first measurements come in.

**Changed on 20 December 2026: a bigger brain.** The first version of this file used SmolVLM2-500M, for a model of about 460M parameters. The brain is now Qwen3-VL-2B and the whole model is about 2.6B. The reason is in section 3. The data, the test and the list of stages are unchanged. The costs in section 1 and the hardware in section 4 changed a lot, and they are rougher than before because they have not been through the same review. The other documents in this repository have been updated to match, and each says at the top what changed.

## 1. What kind of project this is

This is a learning project. The aim is to see each idea in the π1 recipe built and shown working or failing, with a readable note for each one. It follows the **learning track** below. Two larger tracks exist on paper and can be picked up later.

| Track | What it adds | Large-GPU hours | Small-GPU hours | What can honestly be claimed |
|---|---|---|---|---|
| Learning track (the plan) | One trained parent model, then each idea as a short fine-tune next to a twin that leaves the idea out. One random seed. | roughly 160 to 330 | not re-estimated, and smaller than before | "These two trained models differ by this much", with a confidence interval, meaningful from about 10 points. Each idea shown working or failing, with diagnostics. |
| Minimum credible comparison (optional) | Three parent seeds trained to full length, for video, text and advantage only. | not re-priced, expect several times the learning track | not re-priced | Effects with the same sign across three seeds, about 5 points detectable. Claims are about "added as a fine-tune". |
| Full research version (not planned) | Every stage trained from the start with three seeds, the from-scratch image encoder, a leave-one-out table. | not re-priced | not re-priced | Per-stage claims about the recipe. |

"Large GPU" means a 48 GB card. "Small GPU" means an 11 GB card. All hours are estimates.

Where the learning-track figure comes from. One published project (arXiv 2610.19825) trained this same layout, Qwen3-VL-2B with a 28-layer action network, and reports 6.4 million training examples in 69.7 GPU-hours on H100 cards (8 cards for 8.71 hours, by our notes). That is about 25 examples a second for each card. Our parent sees 1.28 million examples, so about 14 hours on one such card. We assume a 48 GB card is three to four times slower, which gives 40 to 60 hours for each stage-2 run. Each later fine-tune sees 40% as many examples, and we allow 10 to 25 hours for each of the eight of them. Two stage-2 runs, eight fine-tunes and the pipeline check add up to roughly 160 to 330 hours. The slowdown factor is a guess and nothing has been timed. With the smaller brain the same track was priced at 23 to 55 large-GPU hours plus 85 to 330 small-GPU hours.

The honest limit of the learning track: each result answers "does adding this idea as a short fine-tune help?". π1 trained everything together from the start, which is a different question.

## 2. Data

- **Core dataset:** BridgeData V2 in the LeRobot-format copy `IPEC-COMMUNITY/bridge_orig_lerobot`: 53,192 episodes, 1,893,026 frames, 5 frames per second, 7-number actions (change in position, change in rotation, gripper). The standard fixes are already applied in this copy and must not be applied twice.
- **Camera:** only the fixed over-the-shoulder camera (`image_0`). That part of the dataset is 11.69 GB.
- **Storage of frames:** decoded once and stored as JPEG at quality 90, about 30 to 38 GB (estimate).
- **Which episodes train stages 1 to 4:** only episodes that have a written instruction (about 1.31 million frames). The 27% without an instruction stay out.
- **Scripted episodes:** not used before stage 5, and only then if the value network needs more variety.
- **Validation and held-out scenes:** 4% of episodes for validation, plus three whole scenes held out for probes (proposed: `robot_desk`, `tool_chest`, `realkitchen1`, pending a visual check).
- **Thinking labels:** subtask labels from `Embodied-CoT/steering_features_bridge`; move labels, gripper pixel positions and boxes from `Embodied-CoT/embodied_features_bridge`. Neither is committed to this repository. The steering labels have no stated licence, so they are used for research only.
- **Joining labels to episodes:** the LeRobot copy has no key back to the labels. The join matches on instruction and length, then on a fingerprint of the motion, then on position in the file. It matched every episode in a 4% sample. Before the full run it must be made strict: record the best and second-best match, require equal lengths, require a perfect fingerprint match, and allow each label to be used once. Unmatched episodes are dropped.
- **Alignment:** dataset frame `j` uses label step `j + 1`.
- **Video targets:** the Wan 2.1 video compressor, applied to single frames at 256 pixels, cached to disk. The learning track caches about 300,000 frames first (about 10 GB). The full cache would be about 62 GB.
- **Simulator rollouts for the value network:** about 2,400 episodes for the learning track, collected only on practice tasks (section 5).
- **Not used:** the Google Robot dataset (so that robot stays never-trained-on), DROID, and human video. These are possible later additions.
- **Disk needed for the learning track:** about 80 to 88 GB at the peak and about 50 to 58 GB after clean-up (estimates). The peak includes the public model used for the pipeline check and the original video files before they are decoded. The bigger brain adds about 3 GB to these figures.

## 3. Model

| Part | Choice | Size |
|---|---|---|
| Brain | Qwen3-VL-2B (`Qwen/Qwen3-VL-2B-Instruct`, Apache-2.0), with all 28 language layers kept, width 2,048 | 2.13B including the image encoder (read from the model's files) |
| Eyes | The image encoder that ships inside Qwen3-VL-2B: 24 layers, width 1,024 | about 0.4B (the total minus the language model) |
| Hands | A flow-matching action network in the layout of arXiv 2610.19825: 28 layers, width 1,024, one layer for each brain layer | about 0.45B (our arithmetic, to be confirmed when it is built) |
| Judge | Version 1: a small head on stored features. Version 2 (stretch): a separate network | small |
| Whole model at the end of stage 5 | | about 2.6B |

- **Why the bigger brain:** we found no published score on our test for a model as small as the first design, so there was a real chance it would sit near zero and show nothing. Qwen3-VL is the family π1 itself started from. A public recipe (starVLA) reports 60.9 to 69.8% on the four standard tasks with Qwen3-VL brains (69.8% is its flow-matching head, the closest to ours, in its model list as read on 20 December 2026). Those are the 4B size, trained on the Google Robot data as well, and tested with its own settings. So there is still no published number for exactly our setup.
- **What it costs:** roughly five times more large-GPU time, and the twin fine-tunes no longer fit on small cards, so nearly all training needs the large cards.
- **Fallback:** if the large cards cannot be had for long enough, the first design (SmolVLM2-500M, about 460M in total) is the fallback. It is summarised in Appendix A of `docs/architecture.md`, and the full first design is in that file's git history.
- **Image size:** frames are used at their own 256 pixels, which gives 64 image tokens. No enlarging is needed. One preprocessing function is used in training and in testing.
- **Robot state:** 7 numbers, given as one token.
- **Actions:** the model predicts 8 future actions and the robot executes 4 before the model predicts again. Sampling uses 10 flow steps.
- **Starting weights:** the Qwen3-VL-2B weights are loaded explicitly and checked at step 0, by confirming the model can still describe an image before any training.
- **All layers kept:** the brain is not cut down, so it can already write text. The pilot that the first design needed for this is dropped.
- **Reference code:** starVLA, which already trains Qwen3-VL with a flow-matching action network on this dataset and tests it in this simulator. It has no video prediction and no knowledge insulation, so those are ours to add. The code for arXiv 2610.19825 has not been released.
- **Memory:** training all 2.6B parameters needs an estimated 35 to 45 GB for the weights and the optimiser alone. On a 48 GB card that only works with memory-saving tricks, such as recomputing activations or training small adapters on the brain in place of its full weights. A short pilot in stage 0 decides which.
- **Knowledge insulation:** the action network reads the brain's internal state but its training signal is blocked from flowing back. The brain learns actions through a separate small output head that predicts coarse action tokens. The existing implementation in LeRobot (`fineart_vla`) is used as a reference to check ours against. Note that arXiv 2610.19825 trained this layout with no such wall and reports good results, so the plain twin in stage 2 is a real contest.
- **Text-only twin of the brain, a stretch goal:** Qwen3-1.7B has the same shape as the language model inside Qwen3-VL-2B, but different weights. Pairing it with our own image encoder would be the closest small copy of what π1 did.

## 4. Stages

All later stages start from one **parent** model and are run as **twins**: two fine-tunes that share the parent, the data order and the random noise, and differ only in the idea being tested.

| Stage | Experiment | Steps and batch | Hardware |
|---|---|---|---|
| 0 | Cluster tests, data download and processing, label join, both simulators running, reproduce a public model's score | none | small GPUs, a few short large-GPU jobs |
| 1 | A two-dimensional toy that shows why flow matching is used, then a tiny policy (about 36M) on Bridge | 5,000 × 256 | small GPU |
| 2 | The parent: brain plus hands with knowledge insulation, next to a plain twin without it | 5,000 × 256 each, continuable to 20,000 | large GPU, about 40 to 60 hours each |
| 3 | Future-video prediction twin against a no-video twin, brain frozen | 4,000 × 128 each | large GPU |
| 4 | Subtask-text twin against a no-text twin | 4,000 × 128 each | large GPU |
| 5 | Rollout collection, value model, then a policy conditioned on action rank against a twin with shuffled ranks | value 3,000 × 128, policy 4,000 × 128 | large GPU for the policy, small GPU for the value head |
| 6 | Give a ready-made image encoder action-prediction training, then measure with probes on scenes it never saw | 3,000 steps | small GPU |
| 7 | The final stacked model against a control chain that trained for the same steps with nothing added | two extra fine-tunes | large GPU |

A stage-2 run is longer than the two-day limit on a single job, so saving and resuming must work before it starts.

Stage details:

- **Stage 1** has no simulator pass mark. A policy this small is expected to score near zero in the simulator. It passes if its error on held-out data beats the "always predict the average action" baseline.
- **Stage 2** is the checkpoint for the whole plan. The parent must score clearly above zero in the simulator before anything is built on it. The working pass mark is about 15% (our choice), measured on the practice tuning layouts and not on test tasks. If it falls short, it is trained for longer. That decision is made from validation loss and the tuning layouts, never from test scores.
- **Stage 3:** targets are the frames 5 and 10 steps ahead (1 and 2 seconds), cut into 128 tokens. Video tokens may look at action tokens; action tokens never look at video tokens. The video loss has a fixed weight of 0.1. If the weight is set to 0 the result must match the no-video twin exactly. If a large GPU is free, one extra arm lets the video training signal reach the brain, because that is the route behind the published gains on this data.
- **Stage 4** uses one short `Subtask:` field, written before the actions and refreshed every 4 steps. It is randomly dropped during training so the model also works without it. The longer motion text is a stretch goal.
- **Stage 5** starts with a check that episode lengths vary enough to carry a signal. The value model never sees the thinking text or the coarse action tokens, because both leak the action. Reward is minus one per step with a penalty for failure. The Q-and-TD version is a stretch goal.
- **Stage 6** can show whether action training made the encoder's features better at predicting actions on unseen scenes. It cannot say anything about π1's from-scratch encoder. Training an encoder from scratch is a stretch goal.
- **Stage 7** optionally tests both models on the never-trained-on Google Robot. The expected score is near zero and it is reported as a curiosity.

## 5. Testing

- **Two simulators, never mixed.** The four standard tasks run in the original SimplerEnv, because only that version can be compared with published tables. Everything else runs on the ManiSkill 3.0.1 copy of the same robot, which is faster and can be extended. Results from the two are reported in separate columns.
- **Fixed settings:** 60 steps per episode (120 for the eggplant task), success judged at the last step, 24 fixed starting states per standard task, final checkpoint only, full-precision inference.
- **Why not the easier setting:** some published scores above 90% use 1,200 steps and count success the first time it happens. Under the standard rule a good model trained on Bridge alone scores about 50 to 70%.
- **Main comparison set:** 576 fixed starting states on the ManiSkill copy, run for both twins and compared pair by pair.
- **Extra tasks:** 14 short chained tasks from the LADDER SimplerEnv-Long suite at every evaluation, and about 10 of our own single-step tasks built from existing objects.
- **The camera cannot move** when the real-photo background is used. Camera changes are tested only with the background removed, and labelled as less realistic.
- **Practice and test tasks are kept apart** in one committed list. Rollouts for training are collected only on the 8 practice tasks, only from layouts numbered 1100 and up, and never with test objects.
- **Pipeline check before our own model is tested:** first the public open-pi-zero model must reproduce its published average of 68.4% within 6 points using its own script, then our wrapper must match that within 3 points.
- **Rules:** no best-checkpoint picking, no extra training decided from test scores, every episode's result published.

## 6. What could block the plan

Three things about the cluster are unknown and are tested first:

1. Whether the simulator can draw images on machines with no screen. Both simulators need the same graphics driver, so this blocks all simulator testing. Fallbacks, in order: a driver configuration fix, a container, the large-GPU machines, testing on a rented GPU (roughly $10 to $80 for the whole learning track), and finally a different simulator.
2. How much disk space is allowed.
3. Whether the GPU machines can download from the internet.

Three more early measurements decide which version of the plan runs:

- How long the queue for large GPUs is. With the bigger brain almost everything depends on this.
- Whether the 2.6B model trains inside 48 GB, with which memory-saving trick, and how many examples a second it manages. A pilot of a few hundred steps answers this before any long run.
- Whether the model can be run for testing on an 11 GB card. If not, simulator testing also needs the large cards.

If the large cards turn out to be out of reach, the plan falls back to the first, smaller design.

## 7. Open choices

Each has a default so that work is not blocked.

| Choice | Default |
|---|---|
| Licence for the code | Apache-2.0, the same as LeRobot, which this builds on |
| Add a second robot dataset | No |
| Go on to the "minimum credible comparison" after the learning track | Decide after stage 3 |
| Finish on a real arm | Decide after stage 5 |
