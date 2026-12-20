# Decisions

This file records the choices made after four rounds of research and review on 19 and 20 December 2026. Where another document in this repository disagrees with this file, this file is right and the other document should be fixed.

Nothing here has been run yet. Every speed, cost and score is an estimate until the first measurements come in.

## 1. What kind of project this is

This is a learning project. The aim is to see each idea in the π1 recipe built and shown working or failing, with a readable note for each one. It follows the **learning track** below. Two larger tracks exist on paper and can be picked up later.

| Track | What it adds | Large-GPU hours | Small-GPU hours | What can honestly be claimed |
|---|---|---|---|---|
| Learning track (the plan) | One trained parent model, then each idea as a short fine-tune next to a twin that leaves the idea out. One random seed. | 23 to 45, possibly up to about 55 with the two-step pipeline check | 85 to 330 | "These two trained models differ by this much", with a confidence interval, meaningful from about 10 points. Each idea shown working or failing, with diagnostics. |
| Minimum credible comparison (optional) | Three parent seeds trained to full length, for video, text and advantage only. | 138 to 235 | 320 to 910 | Effects with the same sign across three seeds, about 5 points detectable. Claims are about "added as a fine-tune". |
| Full research version (not planned) | Every stage trained from the start with three seeds, the from-scratch image encoder, a leave-one-out table. | 1,600 to 3,000 | 200 to 1,100 | Per-stage claims about the recipe. |

"Large GPU" means a 48 GB card. "Small GPU" means an 11 GB card. All hours are estimates.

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
- **Disk needed for the learning track:** about 80 to 88 GB at the peak and about 50 to 58 GB after clean-up (estimates). The peak includes the public model used for the pipeline check and the original video files before they are decoded.

## 3. Model

| Part | Choice | Size |
|---|---|---|
| Brain | SmolVLM2-500M, keeping the first 16 of the language model's 32 layers | about 350M including the image encoder and the output head |
| Eyes | The SigLIP image encoder that ships inside SmolVLM2 | 86M |
| Hands | A flow-matching action network in the SmolVLA layout: 16 layers, width 720 | about 100M |
| Judge | Version 1: a small head on stored features. Version 2 (stretch): a 16-layer network, width 576 | small, or about 65M |
| Whole model at the end of stage 5 | | about 460M with the small judge, about 520M if the larger judge is built |

- **Image size:** frames are enlarged from 256 to 512 pixels, which gives 64 image tokens. (384 pixels would give only 36.) One resize function is used in training and in testing.
- **Robot state:** 7 numbers, given as one token.
- **Actions:** the model predicts 8 future actions and the robot executes 4 before the model predicts again. Sampling uses 10 flow steps.
- **Starting weights:** the SmolVLM2 weights are loaded explicitly and checked at step 0. (The reference code builds a randomly initialised model by default.)
- **Known traps in the reference code,** each with a test before any long run: an embedding scale factor that the language model was never trained with; a frozen last layer, final norm and output head, which must train for the model to write text; a cache that is modified in place, so each reader needs its own copy.
- **Sixteen layers or thirty-two:** a short text-only pilot decides whether the cut-down language model can write usable text. If not, all 32 layers are kept.
- **Knowledge insulation:** the action network reads the brain's internal state but its training signal is blocked from flowing back. The brain learns actions through a separate small output head that predicts coarse action tokens. The existing implementation in LeRobot (`fineart_vla`) is used as a reference to check ours against.
- **Larger pair, not planned:** Qwen3-VL-2B and Qwen3-1.7B. They have the same shape but different weights.

## 4. Stages

All later stages start from one **parent** model and are run as **twins**: two fine-tunes that share the parent, the data order and the random noise, and differ only in the idea being tested.

| Stage | Experiment | Steps and batch | Hardware |
|---|---|---|---|
| 0 | Cluster tests, data download and processing, label join, both simulators running, reproduce a public model's score | none | small GPUs, one large-GPU job |
| 1 | A two-dimensional toy that shows why flow matching is used, then a tiny policy (about 36M) on Bridge | 5,000 × 256 | small GPU |
| 2 | The parent: brain plus hands with knowledge insulation, next to a plain twin without it | 5,000 × 256 each, continuable to 20,000 | large GPU |
| 3 | Future-video prediction twin against a no-video twin, brain frozen | 4,000 × 128 each | small GPU |
| 4 | Subtask-text twin against a no-text twin | 4,000 × 128 each | small GPU |
| 5 | Rollout collection, value model, then a policy conditioned on action rank against a twin with shuffled ranks | value 3,000 × 128, policy 4,000 × 128 | small GPU |
| 6 | Give a ready-made image encoder action-prediction training, then measure with probes on scenes it never saw | 3,000 steps | small GPU |
| 7 | The final stacked model against a control chain that trained for the same steps with nothing added | two extra fine-tunes | small GPU |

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

Two more early measurements decide which version of the plan runs: how long the queue for large GPUs is, and whether the model fits and trains on an 11 GB card with the image encoder frozen.

## 7. Open choices

Each has a default so that work is not blocked.

| Choice | Default |
|---|---|
| Licence for the code | Apache-2.0, the same as LeRobot, which this builds on |
| Add a second robot dataset | No |
| Go on to the "minimum credible comparison" after the learning track | Decide after stage 3 |
| Finish on a real arm | Decide after stage 5 |
