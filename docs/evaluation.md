# Evaluation

> **Changed again on 21 December 2026: no bolt-ons, v1 and v2.** Stages 4 and 5 train inside the joint run, and each is measured by switching it off at test time in the same model: reasoning off, and quality level q = 0 ([decisions.md](decisions.md), sections 10 to 12; section 6 below). v2 adds visual memory (history off is its test-time switch), broad robot data including Google robot data, and simulator long demos, so rule R7 now applies to v1 only and a new rule R9 fences off the demos (section 4.8). A long-task test is added (section 4.10), and for v2 the Google-robot tasks become a second benchmark (section 4.6).

> **Changed on 21 December 2026.** Stage 2 follows π1's joint recipe ([decisions.md](decisions.md), section 8): a short stage 2a with the vision encoder fixed, and a gate that compares the final stage-2a model with its projector-only baseline instead of a fixed VQAv2 bar (section 6, stage 2).

> **Changed again on 20 December 2026.** Stage 2 now starts with stage 2a, image-text training only, and a gate on held-out VQAv2 and Bridge box questions must pass before robot training starts (section 6, stage 2).

> **Changed on 20 December 2026.** The model is now a text-only language model with a fine-tuned SigLIP 2 vision encoder, about 2.5B parameters ([decisions.md](decisions.md), section 3), and the stages are renumbered (old stage 6 merged into stage 2, old stage 7 is now stage 6). There are no control runs for now: each stage's checkpoint is compared with the previous stage's, and section 5 says what such a comparison cannot show. The settings used when the model runs are now chosen on practice layouts in stage 2, the tested checkpoint is chosen from validation loss and practice layouts, an instruction check is added (section 4.9), and testing runs on 11 GB cards, as the stage-0 pilot showed.

This document says how every model in this project is tested: which simulators, which tasks, which settings, how two models are compared, and what each stage reports. It is the final version of the evaluation plan, after three reviews. Where it disagrees with `decisions.md`, `decisions.md` is right and this document should be fixed.

**Nothing in this document has been run yet.** Every speed, cost and score below is an estimate or a published figure until the first measurements come in. Estimates are labelled as estimates.

## Why testing is the hardest part to get right

Training a model is mostly engineering: if the loss goes down, something is working. Testing a robot policy in a simulator is harder to get right, for three reasons.

1. **The test sets are small.** The standard benchmark for this robot has four tasks with 24 starting positions each, so 96 starting positions in total. With so few, a difference of 10 to 20 percentage points between two models can be luck. Section 5 explains how this project gets a larger and fairer comparison.
2. **Settings that look like details change scores by tens of points.** How many steps the robot is allowed, whether success is judged at the end or the first time it happens, how many predicted actions are executed before the model looks again, how the image is resized, which way the gripper sign points: each of these can move a score by more than any idea we want to test.
3. **Published numbers are mostly not comparable.** Some published scores above 90% on these tasks allow 1,200 steps and count success the first time it happens. Under the standard rule (60 steps, success judged at the last step), a good model trained only on the same robot data scores about 50 to 70%. A published paper found that only 19.7% of claimed improvements on this simulator were statistically significant [FC, S8].

So this document fixes every setting in advance, checks the whole testing pipeline against a public model before testing our own, and words every result so that it claims no more than the test can support.

## Words and abbreviations used

| Term | Meaning |
|---|---|
| Policy, model | The trained network that looks at a camera image and an instruction and outputs robot actions. |
| VLM | Vision-language model: an image encoder feeding a language model. |
| VLA | Vision-language-action model: a VLM with an action output. |
| Language model, vision encoder, action expert | The main parts of our model (`decisions.md` §3). Older notes call them the brain, the eyes and the hands. |
| KI | Knowledge insulation. The action expert reads the language model's internal state, but its training signal is blocked from flowing back into it. |
| Flow matching | The method the action expert uses to turn random noise into an action sequence in a fixed number of small steps ("flow steps"). |
| WidowX | The small robot arm used in the BridgeData V2 dataset and in the simulator tasks. |
| Bridge | BridgeData V2, the real-robot dataset used for training (`decisions.md` §2). |
| End effector (EE) | The gripper end of the arm. |
| Episode | One attempt at a task, from a starting state until the step limit. |
| Starting state, layout | One fixed arrangement of objects and robot at the start of an episode. Each has a number (its id). |
| Checkpoint | A saved copy of a model at one training step. Each stage's checkpoint is compared with the previous stage's (`decisions.md` §4). |
| Control run, ablation | A second run from the same checkpoint, with the same data and steps, that leaves one idea out. None are planned for now. |
| Base model | The stage-2 model that every later stage builds on. |
| Paired comparison | Two models run on exactly the same list of starting states, compared state by state. |
| Disagreement rate | The share of starting states on which two models get different outcomes (one succeeds, the other fails). |
| CI | 95% confidence interval: the range the true difference probably lies in. |
| Pass mark | A threshold that a stage must reach before later stages build on it. |
| Practice task | A simulator task on which training rollouts may be collected and settings may be tuned. Never used for test scores. |
| Dev split | Layouts 1000 to 1099 of the practice tasks. All tuning decisions are made here. |
| Rollout | An episode run by a policy in the simulator, recorded for later use. |
| Scripted expert | A hand-written controller that solves a task using the simulator's exact object positions. Used to check that a task is solvable. |
| SAPIEN | The physics and rendering engine underneath both simulators. |
| Vulkan | The graphics interface SAPIEN uses to draw images. It needs a working graphics driver on the machine. |
| Large GPU, small GPU | A 48 GB card and an 11 GB card (`decisions.md` §1). |
| fp32, bf16 | 32-bit floating point (full precision) and a 16-bit format. The small cards do not support bf16. |

### Where numbers come from

Each number is either in `decisions.md` (tagged **[D §n]**) or in the research notes behind it. The notes are tagged as follows. Tags marked "code" mean the cloned public source code was read; nothing was run.

| Tag | Research note |
|---|---|
| [EV] | Round-3 evaluation plan draft (the document this one replaces) |
| [TR] | Round-4 technical review |
| [FC] | Round-4 fact check |
| [LT] | Round-4 learning-track note |
| [SC] | Round-2 simulator code and task-suite review |
| [BR] | Round-2 baseline recipe and targets |
| [VA] | Round-2 value and advantage specification |
| [DP] | Round-3 data and labels plan |
| [est] | An estimate or a choice made in this document, with no other source |

---

## 1. Two simulators, never mixed

Both simulators model the same WidowX arm, the same objects, and the same trick for realism: a real photograph of the Bridge lab is pasted behind the simulated robot and objects ("visual matching", also called the photo background).

| Simulator | Version | Used for | Why |
|---|---|---|---|
| **Original SimplerEnv** | SimplerEnv `main` at commit `eddb569`, on the `ManiSkill2_real2sim` physics fork at commit `ef7a4d4` | The four standard tasks, for comparison with published tables. The pipeline check (section 3). The optional Google Robot test. For now also the practice tasks (section 4.7). | Every published table for this robot uses it. Only its numbers can sit next to published numbers. [D §5], [EV §1] |
| **ManiSkill 3 port** | `mani_skill==3.0.1` with `sapien==3.0.3` (commit `62ff3a5`); the LADDER code at commit `eeddf1b`, used as a library | Everything else: the main comparison set, the chained tasks, our own tasks, controlled changes, the camera test, and practice rollouts | It runs many episodes in parallel on one GPU and is roughly 10 times faster. New tasks are short additions to existing code. [D §5], [SC] |

**Why the port cannot replace the original for published comparisons.** The port changes the eggplant task's starting grid (64 tilted configurations instead of 24). Its arm controller's inverse kinematics (the calculation from a desired gripper pose to joint angles) was changed in August 2025, after the port was validated against the real robot. Its CPU and GPU versions also differ [SC], [EV §1].

**Version pin.** ManiSkill must stay at 3.0.1. The later `maniskill-v4` branch deleted the Bridge tasks and the WidowX robot [FC, S2].

**The rule:** results from the two simulators are never averaged together, never put in the same column, and never put on the same plot axis [D §5]. In practice:
- Two separate Python environments are kept, because the simulators need different SAPIEN versions and the original needs `numpy==1.24.4`. Both import the same policy code; only a thin simulator adapter differs [EV §1].
- Every per-episode record carries the fields `sim`, `sim_version`, `sapien_version`, `controller`, `success_rule` and `step_limit`. The plotting code refuses to put two `sim` values on one axis [EV §1].
- Suite names carry the simulator. In this document, results from the original are always labelled "original SimplerEnv" and results from the port "ManiSkill 3 port".

---

## 2. Fixed settings

These settings are written once into a committed protocol file that the training code, the data builders, the rollout collector and the evaluator all read [TR §5.2 item 6]. Changing any row creates a new protocol version, and results from different versions are not compared.

### 2.1 The three settings that matter most

**The step limit: 60 steps (120 for the eggplant task).** The robot is controlled 5 times per second, so 60 steps is 12 seconds. This is the standard limit for these tasks [D §5], [FC, S3]. Some published results allow 1,200 steps, which gives a model many chances to fumble, retry and eventually succeed. That makes scores much higher and hides whether the model acts decisively.

**When success is judged: at the last step.** An episode counts as a success only if the task is complete when the step limit is reached [D §5], [FC, S6]. A model that puts the carrot on the plate and then knocks it off fails. The alternative rule, "success the first time it happens", rewards such episodes. We always log both ("succeeded at the last step" and "ever succeeded") and the step of first success, because the gap between them is itself informative: a large gap means the model often succeeds and then undoes it [EV §2.1]. Only the last-step result is the score.

**How many predicted actions are executed.** The model predicts several future actions at once (an "action chunk"). The robot executes some of them, then the model looks at a new image and predicts again. Executing fewer means more frequent correction but more model calls; executing all means acting longer on a stale view. Blending overlapping chunks smooths the motion. These choices alone can change scores by many points. So they are chosen once, in stage 2, on the practice dev split only: steps executed per chunk (1, 2, 4 or all), blending, and chunk length [D §4]. Until then the default is predict 8, execute 4, no blending [D §3]. Once chosen they are written into a new protocol version and fixed for every later model.

### 2.2 All fixed settings

| Setting | Fixed value | Source |
|---|---|---|
| Step limit | Standard tasks and our own single-step tasks: 60 (eggplant and sink-scene tasks: 120). Chained tasks: 100 per goal. Google Robot: 80. Practice tasks: 60 for every task. | [D §5], [FC, S3], [EV §2.1], [TR C36] |
| Success rule | Standard tasks, own tasks and controlled changes: task condition true at the last step. Chained tasks: LADDER's own rule (stop at the first step where all goals hold; a distractor moved more than 5 cm fails the episode; ordered tasks check the order). Always log "ever succeeded", "succeeded at the last step" and the first-success step. | [D §5], [SC], [EV §2.1] |
| Actions predicted and executed | Chosen once in stage 2 on the practice dev split (section 2.1), then fixed. Default before that: predict 8, execute 4, no blending of overlapping chunks. | [D §3, §4] |
| Flow steps | 10. The starting noise for each model call comes from a random generator keyed on (task, starting state, evaluation seed, call number), identical for every model. This is called "common random numbers": it removes one source of noise from paired differences. | [D §3]; keying [EV §2.1] |
| Inference precision | fp32 (full precision), because the reference model's authors measured drift between bf16 and fp32 inference. In the stage-0 pilot a same-size stand-in ran one chunk in fp32 in 10.4 GB and 272 ms on an 11 GB card (measured), so the policy runs on an 11 GB card. That leaves little room on the same card, so the simulator may need its own card, using the split between a policy server and a simulator client. | [D §3, §5], [EV §2.1] |
| Image | Render the simulator's `3rd_view_camera` at 640×480. Resize to 256×256 the same way Bridge frames were stored (whether Bridge was squashed or centre-cropped must be checked on day 1; see section 11, job 3). Then pass the 256×256 frame to the vision encoder unchanged (256 patches, merged to 64 tokens by the projector), using the one preprocessing function from the training code. No augmentation at test time. Never render at a smaller size in the simulator. | [D §3], [FC #15], [TR §3.5, C1] |
| Robot state input | 7 numbers given as one token: gripper pose converted to Bridge's top-down frame, plus gripper opening. A unit test checks that both simulator adapters give the same numbers for the same pose, and that simulated starting states fall inside the range of first-frame states in Bridge. | [D §3], [EV §2.1] |
| Control mode | Change in gripper pose (`arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos`), added to the previous target pose. Also used for the chained tasks, which LADDER itself runs with absolute poses. | [SC], [EV §2.1] |
| Rotation convention | The model outputs Bridge rotation changes as roll, pitch and yaw. Original SimplerEnv: convert to axis-angle (its controller reads a rotation vector). ManiSkill 3 port: convert to a rotation matrix, then to intrinsic XYZ angles (its controller reads those). One adapter per simulator, each with a unit test. | [FC, S5], [EV §2.1] |
| Gripper | Model output between 0 and 1, where 1 means open. Send +1 (open) if above 0.5, otherwise −1 (closed). No "sticky" gripper. | [BR], [SC] |
| Action scaling | Map the 6 motion outputs back to real units using the 1st and 99th percentile statistics of the training set, saved inside the checkpoint, after clipping the output to [−1, 1]. The gripper is not scaled. | [BR] |
| Control and physics rate | 5 control steps per second, 500 physics steps per second. Google Robot: 3 and 513. | [SC] |
| Instruction | The task's registered instruction string, byte for byte. Reworded instructions appear only in the controlled-change suite. | [SC] |
| Starting states | Original SimplerEnv: `--obj-variation-mode episode --obj-episode-range 0 24`, with robot pose, scene and photo exactly as in its `octo_bridge.sh` script. ManiSkill 3 port: frozen, committed lists of episode ids. | [FC, S6], [EV §2.1] |
| Evaluation seeds | Standard tasks on the original: seeds 0, 1 and 2 (provisional until job 7 measures run-to-run noise). ManiSkill 3 port: seed 0. Chained tasks: seeds 0 and 1. | [EV §2.1] |
| Batch layout, port | 24 parallel environments in one environment object per process, reused with reset, because repeatedly creating environments leaks memory (ManiSkill issue #1474, SimplerEnv issue #87). Eggplant runs in batches of 8 that share one rotation (section 9.2). | [SC] |
| Checkpoint tested | Chosen from validation loss and success on the practice dev split, and written into the stage's pre-registration file before any test-task evaluation of it. Never chosen from test scores. Raw or EMA weights (since 21 Dec 2026 stage 2b keeps an EMA for evaluation: `train.py --eval-ema`, `sim_server.py --ema`): picked on the practice dev split only, before any test score, and written into the same file. | [D §5], [TR §4.1] |
| Stage-specific inference | Stage 3: video tokens are dropped at test time. Stage 4: greedy text decoding, task-level fields every 8 steps and the motion field every 4 steps (at every re-plan); reasoning off is the ablation. Stage 5: the requested quality level q is fixed on the practice dev split, never on test tasks, and q = 0 is the ablation. v2: history off is the ablation. | [D §10–§13] |
| Hardware and software | Every model of ours that is compared runs on the same GPU type, an 11 GB card. The public reference model in the pipeline check needs 13.6 GB in fp32 and runs on a 48 GB card. Driver, CUDA, PyTorch, `mani_skill`, `sapien` and every repository commit are logged. | [EV §2.1], [TR §4.1] |

---

## 3. Pipeline check

Before any of our own models is tested, the testing pipeline must reproduce a published result. The reference is the public open-pi-zero model (a 3.3-billion-parameter re-implementation of π0) with its Bridge checkpoint, `bridge_beta_step19296_2024-12-26_22-30_42.pt` [D §5], [FC, M15].

**What "68.4%" is.** The open-pi-zero authors publish per-task fp32 scores on the four standard tasks: carrot 55.8, eggplant 85.4, spoon 84.6, stack 47.9. The figure 68.4% is the mean of these four, not a number the authors state. They ran it on their own fork of SimplerEnv, which adds the robot-state ("proprio") input their model needs, not on upstream SimplerEnv [FC #14, M16]. Each task used 24 starting states × 10 trials = 240 episodes, 960 in total.

**Settings the reference checkpoint needs.** Its own preprocessing (224 pixels, Lanczos resize), 4 executed actions per chunk, 10 flow steps, fp32, and the two settings its README warns about: `time_max_period` and `action_expert_rope_theta` both set to 10000 [FC, M16 and notes].

The check has two steps, so that a failure points at one cause [D §5], [TR §4.2].

**Step 1. Reproduce the published number with the authors' own code.** Run open-pi-zero's own evaluation script, unmodified, on the authors' SimplerEnv fork, with the settings above, on all 960 episodes.
- **Pass:** the four-task average is within 6 points of 68.4.
- What it tests: whether our machines, drivers and simulator build can reproduce the published result at all.

**Step 2. Match step 1 through our own wrapper.** Run the same checkpoint through our own simulator adapter, on our pinned original-SimplerEnv build, on the same 960 episodes. Our adapter must supply the robot-state input the way the authors' fork does.
- **Pass:** the four-task average is within 3 points of the step-1 result.
- What it tests: whether our adapter (frames, signs, rotations, gripper, image path) is right.

**Per-task gaps are warnings, not failures.** With 24 starting states per task, the difference between two correct runs of one task can easily be 10 to 14 points, so a per-task bar would fail correct pipelines often [TR §4.2]. A per-task gap of more than 15 points is logged and looked at.

**If a step fails,** check in this order: gripper sign, rotation conversion, robot-state frame, action scaling statistics, step limit, image resize [BR], [EV §2.2].

**After the check passes** (no pass mark, measurement only): run the same checkpoint once on the four standard tasks in the ManiSkill 3 port and on the 14 chained tasks. The gap between its original-SimplerEnv score and its port score is a reference for reading our own port numbers [EV §2.2].

---

## 4. Test suites

All suites below are test suites unless marked practice. Every list of starting states is generated once, checked by the scripted expert, frozen, hashed and committed before any model is tested.

### 4.1 The four standard tasks

The tasks are: put the spoon on the towel, put the carrot on the plate, stack the green block on the yellow block, and put the eggplant in the basket.

| Suite | Simulator | Starting states | Episodes per model | Used |
|---|---|---|---|---|
| Standard tasks, published setting | Original SimplerEnv | 24 per task (eggplant: 8 positions × 3 turns) = 96 | 96 × 3 seeds = 288 | At milestones only: the stage-1 model, the chosen stage-2 checkpoint, and the final model in stage 6. The only numbers placed next to published tables. [LT §2e] |
| Standard tasks, port | ManiSkill 3 port | 24, 24, 24, and all 64 eggplant configurations = 136 | 136 | Part of the main comparison set (section 5) |
| Standard tasks, randomised | ManiSkill 3 port | 100 per task, sampled once inside each task's standard region (15 cm square for carrot and spoon, 20 cm for stack, the eggplant grid box), with turns from the standard range. Kept only if the scripted expert solves it. | 200 in the main set (the first 50 ids per task); all 400 in the later ablations | Main comparison set |

On the port, eggplant ids 0 to 23 would cover only 3 of the 8 positions, which is why all 64 are used [EV §3.1].

**Published reference points for the original-SimplerEnv numbers**, always labelled with their protocol: open-pi-zero 68.4 (3.3B, Bridge only, author's fork); miniVLA with SALT 71.9 (0.5B, protocol not fully stated); Octo-Small 26.7 [BR], [FC, S12]. Scores around 95% use 1,200 steps and first-time success and are not comparable [FC, S10, S11]. SimVLA 2.0's 91.7% was measured in a patched simulator, with the arm switched to absolute hand positions and the eggplant scene's camera and robot pose moved to match the Bridge camera, so it is not comparable either [D §1].

### 4.2 Chained tasks (LADDER SimplerEnv-Long)

LADDER is a published benchmark of chained tasks ("put everything on the plate", "everything except the eggplant", tasks in a set order) built on the ManiSkill 3 port. Its SimplerEnv-Long suite has 54 tasks [FC, S7]. Its own low-level policy scores 8.7% on the full suite, so long chains would sit at zero for us. The 14 shortest chains run at every evaluation [D §5].

| Subset | Tasks (LADDER names) | Goals | Used |
|---|---|---|---|
| **The 14 short chains** | `all1_plate`, `all1_towel`, `all2_plate`, `all2_towel`, `all3_plate`, `split2`, `split3`, `ordered_plate_2`, `ordered_plate_3`, `except_eggplant_2`, `except_eggplant_3`, `spoons2`, `move_plate_to_towel_2`, `relay2e` | 30 in total | Every evaluation |
| The 40 other chains | All remaining SimplerEnv-Long tasks | — | Optional, once, on the final model only |

- **States:** LADDER's 24 standard layouts per task, 2 evaluation seeds, so 14 × 24 × 2 = 672 episodes per model [EV §3.2].
- **Measures:** task success under LADDER's rule, and **progress**, the share of goals completed. Progress is the more sensitive measure at our level.
- `all1_plate` and `all1_towel` are the carrot and spoon standard tasks with a 100-step budget, so they link the chained-task numbers to the standard tasks.
- All 54 LADDER tasks are test tasks. No rollouts are collected on any of them [DP §5].
- **Comparability:** we drive LADDER tasks with the change-in-pose controller and our own runner, while LADDER uses absolute poses. Our chained-task numbers are therefore our own and are not placed next to LADDER's leaderboard.
- **Packaged version.** LADDER also publishes SimplerEnv-Long as a packaged environment for LeRobot's evaluation tool (`lerobot-eval --env.type=envhub`, a container image of about 11 GB). Its stated action convention is rotation in the gripper's frame and gripper 1 = open, 0 = closed [FC #4]. It does not include the four standard tasks. It is used as an optional cross-check of our runner on a few tasks if a container can be run; any difference in convention is documented.

### 4.3 Our own single-step tasks

New tasks built from objects that already exist in the simulator, in the ManiSkill 3 port with the photo background. Each task gets 48 layouts (ids 100 to 999) from LADDER's layout generator, filtered by the scripted expert, run with 1 seed and the 60-step limit [EV §3.3].

**First batch, 10 tasks** [D §5], [EV §3.3]. Build effort: E is under 2 hours, M is about half a day [SC].

| # | Instruction | Build | What it probes |
|---|---|---|---|
| 3 | put the eggplant on the plate | E | known object, new target |
| 6 | put the yellow block on the towel | E | known object, new target |
| 7 | put the apple on the plate | E | object never seen in Bridge tasks |
| 8 | put the orange on the towel | E | new object |
| 10 | put the coke can on the towel | E to M | new object, upright and easy to tip |
| 12 | put the carrot on the towel (plate also present) | E | choosing the target from the words |
| 14 | put the carrot on the plate (spoon and eggplant present) | E | choosing the object among distractors |
| 15 | stack the yellow block on the green block | E | reversed instruction |
| 18 | stack green on yellow while yellow rests on a third cube | M | stacked support |
| 23 | put the spoon to the left of the plate | M | spatial language (needs a new success test) |

- Tasks 3, 6, 7, 8 and 10 (the first five) are in the main comparison set: 5 × 48 = 240 states [LT §2e].
- Tasks 12, 14, 15, 18 and 23 run at every evaluation once built, as a separate suite of 240 episodes. They matter most for stage 4.
- **Gate before freezing a task:** the scripted expert must solve at least 90% of the candidate layouts. Failing layouts are replaced. A task with under 70% scripted success is dropped [EV §3.3].
- A later batch (stacking on a block on the plate, eggplant into the sink, pushing, the YCB banana) is not part of the current plan.

### 4.4 Controlled changes (photo background kept)

Each change is measured as a **paired drop**: the same model, on the same starting states, with and without the change. The anchors are the four standard tasks on the port plus own tasks 3 and 12, 24 states each, 1 seed [EV §3.4]. With the photo background in place, only changes that keep the camera fixed are possible [SC].

| Id | Change | Levels |
|---|---|---|
| D1 | Extra distractor objects | +2 and +4 from {pepsi, 7up, blue bottle, apple, orange} |
| D2 | Wider object position range | grid half-size 7.5 → 12 cm, any turn from 0 to 360° |
| D3 | Robot start pose | joint noise with a standard deviation of 0.1 rad |
| D4 | Reworded instruction | 5 frozen rewordings per task, rotated over the states |
| D6 | Lighting | ambient light ×0.5 and ×2. Only the robot and objects are relit; the background photo cannot change [SC]. |
| D7 | Target variants | a smaller plate, a larger towel, an unmodified carrot model |
| D8 | Mismatched background | a flat-table photo from a slightly different view that no task uses |

(D5, swapped instructions, is covered by own tasks 12, 14 and 15.) That is 9 levels × 6 anchors × 24 = 1,296 episodes. This suite runs once, on the final model in stage 6 [TR §5.1].

### 4.5 Camera test without the photo background

The background photo is aligned to one camera pose, so the camera cannot move while the photo is used [D §5], [SC]. Camera changes are therefore tested only with the photo turned off (`rgb_overlay_mode="none"`), which shows the plain simulated table.

- **Levels:** no photo at the standard camera (the baseline for this test); camera moved 2 cm; moved 4 cm; turned 5°; focal length +10%.
- **Size:** 5 levels × 6 anchors × 24 = 720 episodes, once, on the final model in stage 6.
- **Measure:** each drop is taken against the no-photo baseline, never against the photo version.
- **Label:** every figure from this test is labelled "simulated rendering, not visually matched; less realistic". The step from photo to no photo is reported on its own: it measures the rendering gap, not camera robustness [EV §3.4].

### 4.6 Optional: a robot never trained on (Google Robot)

No Google Robot data is used in v1 training [D §2], so for v1 models this tests a robot the model has never seen. v2 trains on Fractal [D §14], so for v2 these tasks are a second benchmark of a trained robot, and both labels are kept apart in every table. It runs in the original SimplerEnv only, because these tasks were never ported [SC]. It is optional and run on the final model only [D §4].

| Task | Starting states | Steps |
|---|---|---|
| Pick up the coke can | 25 positions × 3 orientations × 4 robot colourings = 300 | 80 |
| Move an object near another | 60 × 4 robot colourings = 240 | 80 |

The drawer tasks are left out, because they need ray tracing and support for it on our hardware is unverified [TR §4.1]. The expected success is near zero, so the grasp rate (the object was grasped at any point) is reported as well. The result is reported as a curiosity [D §4].

### 4.7 Practice tasks

**Why they exist.** The four standard WidowX tasks have only 24 layouts each (SimplerEnv takes the layout number modulo 24), and all 24 are test layouts. So we have no layout on those tasks where tuning or practice runs would be clean. On 21 December 2026 we decided to build our own practice tasks with other objects instead, and to leave the four test tasks untouched until they exist. The practice tasks serve three uses: (a) a quick grasp probe during stage 2b, at steps 1,000 and 2,000; (b) the dev split on which we choose raw or EMA weights, chunk length and re-planning settings; (c) the stage-5 practice runs, whose successes and failures the value expert learns from.

**What they share with the test tasks.** The practice tasks run in the original SimplerEnv (ManiSkill2_real2sim on SAPIEN 2), in the flat-table scene of the carrot, spoon and block tasks, with the same background photo, robot pose, camera, control mode (change in gripper pose, 5 actions a second), action space and 60-step limit. They go through the same client (`sim_client.py --suite practice`), with the same image resize, state and action conversions and noise keys, so a policy runs on them unchanged. Section 1 planned practice runs in the ManiSkill 3 port, but the port is not set up yet and the stage-2 simulator bridge drives the original, so that is where the practice tasks live for now. Their numbers are labelled "original SimplerEnv, open-π1 practice tasks" and never sit next to test numbers.

**What differs.** Only the objects, the layouts and the success checks:

| # | Task (`practice_tasks.py`) | Instruction | Objects | Success at the last step | Class |
|---|---|---|---|---|---|
| P1 | `practice_strawberry_in_bowl` | put the strawberry in the bowl | YCB strawberry, red YCB bowl | in | PRACTICE, probe |
| P2 | `practice_marker_in_bowl` | put the marker in the bowl | YCB marker, bowl | in | PRACTICE, probe |
| P3 | `practice_strawberry_in_purple_cup` | put the strawberry in the purple cup | strawberry, purple YCB stacking cup | in | PRACTICE |
| P4 | `practice_strawberry_on_sponge` | put the strawberry on the sponge | strawberry, YCB sponge | on | PRACTICE |
| P5 | `practice_golf_ball_in_blue_cup` | put the golf ball in the blue cup | YCB golf ball, blue YCB stacking cup | in | PRACTICE |
| P6 | `practice_pick_up_strawberry` | pick up the strawberry | strawberry | lift | PRACTICE, probe |
| P7 | `practice_lego_on_sponge` | put the pink lego on the sponge | pink YCB Duplo brick, sponge | on | PRACTICE |
| P8 | `practice_golf_ball_in_bowl_choice` | put the golf ball in the bowl | golf ball, bowl, and the strawberry as a second object | in | PRACTICE |
| V1 | `practice_marker_on_sponge` | put the marker on the sponge | marker, sponge | on | VALUE-CHECK |
| V2 | `practice_lego_in_bowl` | put the pink lego in the bowl | Duplo brick, bowl | in | VALUE-CHECK |

**The stage-5 tasks (25 December 2026).** Thirteen more PRACTICE tasks in four families, and five of a new class, HOLDOUT: tasks that no model trains on and no scripted demonstration shows. They are used only to decide whether a round of practice is kept, on dev layouts. Families: **a**, the object lies turned by any angle; **b**, a small raised target; **c**, an open box with a rim 6 to 9 cm high; **d**, the same boxes seen from the sink scene's camera, with 120 steps instead of 60.

| Family | PRACTICE | HOLDOUT |
|---|---|---|
| a | white lego on sponge, blue lego on grey mat, marker on grey mat, stick on sponge | pink lego on grey mat, stick on grey mat |
| b | purple lego on red brick, red lego on white stand, blue cylinder on red brick | blue cylinder on white stand |
| c | strawberry in blue box, golf ball in wooden box, plum in white box | blue ball in wooden box |
| d | strawberry in white box, plum in blue box, golf ball in blue box | strawberry in wooden box |

The legos, plum, ball, brick and marker are YCB scans; the sticks (four sizes), cylinder, mat, stand and boxes are simple shapes of our own. Two Duplo scans that are green and yellow are painted white and red (R4). The plum and the ball have 0.8 of their real size, because at full size the open gripper jams on them, and no stick is thinner than 2.1 cm, because the simulated fingers do not close further. The held-out tasks pair objects with targets that no other task pairs. A task was admitted only if a scripted expert solved at least 90% of 20 dev layouts; a sixth held-out task (blue ball in white box, family d) solved 17 and was dropped.

- **Success rules.** "on" is SimplerEnv's own put-on rule (the carrot task's): the object rests on the target and touches nothing but the target and the robot. "in": the object's centre lies inside the container's opening and below its rim (plus 1 cm), and it touches the container and nothing but the container and the robot. "lift": the object is grasped and its centre is at least 4 cm above where it settled. As in the test tasks, the score is the result at the last step; whether it ever succeeded and the first step of success are logged too.
- **Progress flags.** Every episode logs the test tasks' flags: source grasped, grasp held for 5 steps in a row, the right object moved, a wrong object moved (ever and at the last step).
- **Layouts.** `practice_tasks.layout(task, id)` draws each layout from a random generator seeded on the task name and the layout id only, so a layout never changes and two tasks never share one. Objects are placed anywhere in the standard tasks' 15 cm square with at least 1 cm between their footprints, turned up to 30° from their usual direction (R4), and each layout has no distractor or one, drawn from SimplerEnv's Sprite, Fanta and Red Bull cans and its grey sponge (R3; never one the instruction names). Practice ids start at 1000: 1000 to 1099 are the dev split, 1100 and up are for practice runs (R2). A practice task refuses any id below 1000.
- **The value-check tasks** pair objects and targets that the practice tasks use, in pairings they never use. No practice runs are collected on them and no setting is tuned on them; they only check the stage-5 value model on tasks it never saw.
- **The grasp probe** (`--suite practice --probe`): P6, P1 and P2 on dev layouts 1000 to 1023, one seed, 72 episodes. We expect about 10 to 15 minutes on one GPU (the simulator alone took about 10 seconds an episode on a CPU, and the 2.8B model adds 15 calls of 0.1 to 0.25 seconds); the first measured time replaces this estimate. It reports success and the grasp flags per task. It is a learning check during 2b, not a score.
- **Scripted check.** `practice_check.py --expert N` runs a scripted gripper that reads the true object poses through each task on dev layouts. A task is kept if the expert solves at least 90% of them (section 4); the first results are in [the pilot note](pilots/2026-12-21-practice-tasks.md).
- **Assets and licences.** YCB object scans (CC BY 4.0, ycbbenchmarks.com; Calli et al. 2015), in the ManiSkill2 conversion from the `haosulab/ManiSkill2` dataset on Hugging Face (Apache-2.0), at a pinned revision and sha256 (`setup.sh --steps ycb`). The cans, the grey sponge, the scene, the robot and the background photo come with ManiSkill2_real2sim (Apache-2.0) as the test tasks do. None of the objects above is used by any test suite.
- **What we replaced.** The earlier practice list (carrot on towel, spoon on plate, eggplant on towel, green block on plate, sponge on plate, spoon on plate with a carrot, carrot in the basket, pick up the carrot, and the value-check tasks sponge on towel and spoon in the basket) reused the test objects. The new list shares no object, target or instruction word with the four test tasks.

### 4.8 Rules that keep practice and test apart

These rules are enforced by **one committed task list** (the registry in `stages/02-base-vla/practice_tasks.py`; earlier plans called it `task_registry.yaml`), read by both the rollout collector and the evaluator [D §5], [TR §4.5]. Every task in it has a class: TEST, PRACTICE, VALUE-CHECK or HOLDOUT. `sim_client.py` refuses practice tasks on the test suite, test tasks and ids below 1000 on the practice suite, and any run that crosses from the dev split into the rollout split; `test_practice.py` checks the registry against these rules on a laptop. The collector refuses any task that is not PRACTICE, any layout id below 1100, and any test object. The training data loader refuses any rollout whose task is not in the practice list. A check script fails the job if any collection or demonstration configuration names a TEST task.

| Rule | Statement | Source |
|---|---|---|
| R1. Task identity | A task identity is (scene, objects to move, targets, instruction template, distractors). Each identity has exactly one class. | [EV O1], [TR §3.8] |
| R2. Layout numbers | TEST layouts use ids 0 to 999 (standard 0 to 23; randomised and own-task layouts 100 to 999). The practice dev split uses ids 1000 to 1099 and is used only for tuning. Rollouts are collected only from ids 1100 and up, so that settings are never tuned on episodes the models trained on. The random generators for the ranges are separate. | [D §5], [TR C14] |
| R3. Objects reserved for testing | Apple, orange, coke can, pepsi, 7up, blue bottle and the YCB banana never appear in any practice episode, as object or as distractor. Practice distractors come only from {sprite, fanta, redbull, sponge}. | [EV O3], [TR C13] |
| R4. Changes reserved for testing | Camera moves, the no-photo mode, the background swap, reworded instructions and target-object variants are never used in practice. Lighting and position range may vary in practice only at levels that do not overlap the test levels: lighting ×0.75 and ×1.5; position half-size up to 7.5 cm with turns up to ±30°. **Amended on 25 December 2026** (below this table): stage-5 practice tasks may turn the object any way, may use the sink scene's camera and robot pose, and show our own table photos. | [EV O4], [TR C13], 25 December 2026 |
| R5. Standard tasks are untouchable | The four standard tasks, in either simulator and at any layout, together with LADDER `all1_plate` and `all1_towel`: no rollouts, no scripted demonstrations, no tuning, no checkpoint choice, no decision about training length. Ever. | [EV O5], [TR C26] |
| R6. Shared sub-skills are allowed | Putting an object on a flat target happens in practice tasks (P4, P7) and in test tasks and chains. So chained-task results support "practised skills combined in new ways", not "new skills". | [EV O6] |
| R7. No Google Robot data in v1 | No Google Robot (Fractal) data enters v1 training. v2 trains on it, and its Google-robot results are reported as a trained robot. | [D §2, §14] |
| R8. Simulator-trained models are flagged | Any model that trained on simulator data (practice runs, long demos) carries `sim_data=true`, and its results are reported separately from models trained on real data only. | [EV O8] |
| R9. Simulator long demos stay away from the test | The long demos (v2) use no test meshes and no test overlay photos, other layouts, and log each scene's distance to the test grid. A jump on the standard tasks after they join training is treated as a leak flag: a 22M policy reached 94.8% with demos near the test grid (arXiv 2606.04233). | [D §15] |
| R10. Practice objects stay out of the test | The YCB objects of the practice tasks (strawberry, marker, Duplo bricks, golf ball, bowl, purple and blue cups, sponge, and since 25 December plum, racquetball and foam brick) appear in no test suite, so a practice gain is never a gain on a test object. | 21 December 2026 |

**Amendment of 25 December 2026 to R4, for stage 5.** Made before the first stage-5 training step and before any stage-5 model met a test task.

- **What practice may now do.** (1) Turn the object to grasp by any angle from 0 to 360°, in the tasks of family a (section 4.7). (2) Use the camera and the robot's starting pose of the eggplant task's sink scene, with nothing else of that scene. (3) Replace the flat table's background photo by one of 16 table photos of our own (`tools/sim_practice/backgrounds/`), as the practice runs since 23 December do.
- **What this costs.** The turns of D2 (section 4.4) are no longer unseen for a model that trained on practice runs. For such a model, D2 tests a wider position range only, and we never call its turns unseen. The sink scene's camera is not unseen for it either. Its background-swap result carries the same note.
- **What stays banned in every practice task,** also in the held-out ones: the sink mesh, the basket and the sink photo (`bridge_sink.png`); every test model and every test word; 3 cm cubes; green or yellow blocks and boxes; any "stack ... block" wording; spoon and carrot shapes; layout ids below 1000. In the tasks with the sink scene's camera, no object starts within 3 cm of the points where the eggplant test puts the eggplant and the basket. `test_practice.py` fails if any of this appears.
- **How the results are marked.** A model that trained on practice runs carries `sim_data=true` (R8) and is reported apart from the Bridge-only models. Its weights and its practice data stay private, because the ManiSkill object files may not be passed on in every form.
- **What decides during stage 5.** Only held-out practice tasks (class HOLDOUT) and the error on Bridge's validation split. The four test tasks run once, on the final weights (R5).

### 4.9 Instruction check

**Why it exists.** SimVLA 2.0 scores 91.7% on the four standard tasks with no language model at all: its instructions go through a tokenizer into word vectors learned from the action loss alone [D §1]. Each standard scene comes with one instruction, so a model can succeed by reading the scene and ignoring the words. Our reading is that the standard tasks barely test language. This check asks whether the model does what the words say. It is a sanity check, not a baseline, and it has no pass mark.

**What runs** [est: a proposal, to be fixed in the stage-2 pre-registration file]. A few scenes, each with two instructions that need different actions in the same layout. Each layout is run once with each instruction, with the same seed and flow-noise keys.

| Scene | Instruction A | Instruction B |
|---|---|---|
| Carrot, plate and towel (the scene of own task 12) | put the carrot on the plate | put the carrot on the towel |
| Carrot, spoon, eggplant and plate (the scene of own task 14) | put the carrot on the plate | put the eggplant on the plate |
| Green and yellow blocks | stack the green block on the yellow block | stack the yellow block on the green block |

- **Size:** 3 scenes × 24 layouts (ids 100 to 999) × 2 instructions = 144 episodes per model, in the ManiSkill 3 port, like everything except the four standard tasks [D §5].
- **Measure:** for each layout, whether the model did what instruction A asked under A and what B asked under B. Also logged: how often it did the other instruction's task. A model that ignores the words can at best do one of the two in each layout.
- **Rules:** all scenes are TEST tasks under section 4.8. None overlaps a practice task identity.
- **Used:** on the chosen stage-2 checkpoint and on every later stage's checkpoint. It matters most for stage 4.

### 4.10 The long-task test (v2)

**Why it exists.** The four standard tasks give the robot 60 steps for one move. They cannot show what visual memory, reasoning or chained training add, which are exactly the pieces v2 brings ([decisions.md](decisions.md), sections 13 and 16). π1 measured these pieces on long tasks too (π1, section 4). The 14 short LADDER chains of section 4.2 stay, but they are short and few.

**What runs** [decisions.md, section 16; the exact split is open]. About 40 tasks in the ManiSkill 3 port, all TEST under section 4.8:

| Group | Tasks | What it probes |
|---|---|---|
| L1 calibration | single-step tasks, linked to the standard tasks | that the long suite scores agree with the standard ones at length 1 |
| Chains | 12 | two or more goals in a row, in a set order or as a set |
| Memory | 6 | something seen earlier and then hidden or moved, which the robot must remember |
| Recovery | 6 | a scripted disturbance (an object knocked back, a grasp undone) that the robot must notice and fix |
| Language | 6 | the same layout under instructions that need different chains |
| Distractors | versions of the above with extra objects | robustness of the chains |

- **Size:** each task on 24 layouts with 3 evaluation seeds, so about 40 × 24 × 3 = 2,880 episodes per model [est, arithmetic]. The cost is not priced yet (section 9).
- **Measures:** success, progress (the share of goals done), average chain length (goals completed in order before the first failure) and recovery rate (the share of disturbances fixed). Single rates get Wilson intervals; comparisons between two models use the paired test of section 5 and, where episodes run one by one, STEP (arXiv 2503.10966), a sequential test that can stop early once the difference is clear.
- **Baselines:** published open models run through the SimplerEnv-OpenVLA fork with their own settings, so our numbers sit next to someone else's on the same suite [which models is open].
- **Seeds:** the test seeds are frozen and committed before v2 trains, and a third of them stays private (unpublished until the final report), so neither we nor the training data can drift towards them.
- **LADDER.** If LADDER's SimplerEnv-Long code (arXiv 2610.18053) covers these task types, we adopt its tasks rather than build our own [check: R9 pins a commit; whether it holds all 54 tasks and their layouts].
- **Practice versions** of each long-task type, on other objects and layouts, are needed for tuning and for practice runs (section 4.7) [open].
- **The Google robot** (section 4.6) is a second benchmark for v2.

---

## 5. How two models are compared

### 5.1 The main comparison set

Every comparison between two checkpoints uses the same **576 fixed starting states**, all in the ManiSkill 3 port [D §5], [LT §2e]:

| Part | States |
|---|---|
| Standard tasks on the port (24 + 24 + 24 + 64 eggplant) | 136 |
| Randomised standard tasks (first 50 ids per task) | 200 |
| Own tasks 3, 6, 7, 8 and 10, 48 layouts each | 240 |
| **Total** | **576** |

The set uses only the newer simulator, so it never mixes simulators [TR §4.3]. It starts as the first two parts and grows as the own tasks are built; a comparison is always made on the set as it stood when the stage's pre-registration file was committed.

### 5.2 Pairing on identical starting states

Both checkpoints run the identical list of starting states, with the identical evaluation seed and the identical flow-noise keys (section 2.2). The unit of comparison is the starting state: for each state, the difference between the two models' outcomes (+1, 0 or −1). Pairing removes the variation that comes from some states being easier than others, which is most of the variation. When a suite has several evaluation seeds, the seeds of one state are averaged into one value first, because they are not independent [EV §4.2].

### 5.3 The test

- **Test:** a two-sided paired sign-flip permutation test on the per-state differences, stratified by task, with 10,000 random flips. In plain words: if the two models were really equal, each state's difference would be equally likely to have either sign, so we flip signs at random many times and see how often a difference as large as the observed one appears by chance [EV §4.2], [TR §4.3].
- **Interval:** a 95% CI for the difference from a bootstrap over states (resampling states with replacement within each task), 10,000 resamples. Single success rates get Wilson intervals [EV §4.2].
- **Several comparisons in one stage:** each stage names at most 3 primary comparisons in its pre-registration file. They are corrected with the Holm–Bonferroni method at an overall error rate of 0.05. There is no correction across stages, because each stage asks a separate question [TR §4.3]. Everything else is labelled exploratory.
- **Pre-registration:** before a stage's first evaluation, a file `prereg/stage_k.yaml` is committed with the protocol version, the two checkpoints and their steps, the primary comparisons, the test, the pass marks and the suites. Results produced before that commit are not used for decisions [EV §4.4].

### 5.4 What size of difference 576 paired states can detect

The number of independent paired states needed to detect a difference Δ is approximately

n ≈ (z₁ + z₂)² × d / Δ²

where d is the disagreement rate, z₁ = 1.96 for a 5% error rate and z₂ = 0.84 for an 80% chance of detection [EV §4.3], [TR §4.3]. Solving for Δ with n = 576 gives the smallest detectable difference [est, arithmetic]:

| Disagreement rate d | 0.10 | 0.15 | 0.20 | 0.30 | 0.50 |
|---|---|---|---|---|---|
| Smallest detectable difference (points) | 3.7 | 4.5 | 5.2 | 6.4 | 8.3 |
| Same, with Holm correction over 3 comparisons | 4.3 | 5.2 | 6.0 | 7.4 | 9.5 |

The rate matters because only states where the models disagree carry information. Two near-identical checkpoints disagree rarely, which makes small differences easier to detect. The formula treats states as independent, which overstates precision a little, because states of one task are related.

**The disagreement rate.** With no second training run, it is read from each comparison itself: the share of the 576 states on which the two checkpoints disagree. The table then says how large a difference that comparison could have missed. Comparing stage 1 with stage 2 says little: stage 1 scores about zero, so the disagreement rate there just equals stage 2's success rate.

### 5.5 What a before-and-after comparison can and cannot support

Each stage trains one model, once, with one random seed, and compares it with the checkpoint it started from [D §1, §4].

- **It can support:** "this checkpoint and the previous one differ by Δ points (CI) on 576 paired states".
- **It cannot support:** "the idea added in this stage caused the difference". The later checkpoint also trained for more steps, on more or different data, and with different random draws. A control run from the same checkpoint that leaves the idea out is needed to separate those, and none is planned for now [D §1].
- **It cannot support:** "this idea helps" in general. Training-seed variation is about the size of the effects we hope to see: one published model's three-seed spread was 2.1 points on the four-task average and 9.6 points on the eggplant task alone [BR], [FC, S11]. So differences below about 10 points are not treated as meaningful in the learning notes [D §1].
- It also cannot say how the idea would behave if trained in from the start, as π1 does.

### 5.6 Ablations, later

Since 21 December, pieces are measured in two ways [D §10]. A test-time switch runs the same model with one piece off (reasoning off, q = 0, history off) on the same states, noise keys and seeds; this is a paired comparison of one model with itself, and shows how much the trained model relies on the piece. A separately trained run leaves the piece out from the start (plain 2b against 2b plus video); this shows what training with it changed. Later, the ablations add a separately trained run for each remaining piece, with the same data, order, noise and steps [D §1]. A control run may also be added earlier, whenever a spare 48 GB card is free to run it at the same time. With control runs the claim becomes "these two runs differ only in this idea, and differ by this much". With three seeds and the same sign every time it becomes "this idea helped here". The disagreement rate is then measured between seeds of the control run. None of this is priced yet.

---

## 6. Stage by stage

Stage 3 compares two separately trained runs; stages 4 and 5 compare one model with itself, a piece switched on and off [D §10]. "Full suites" below means: the main comparison set (576), the 14 short chains (672), the other five own tasks (240) and, from stage 2 on, the instruction check (144). Every evaluation also logs the failure labels of section 8.

### Stage 1: flow matching and a tiny policy

- **What runs:** a two-dimensional toy that shows why flow matching is used, and a tiny policy of about 36M parameters trained on Bridge for 5,000 steps at batch 256 [D §4].
- **Compared with:** nothing. This stage tests that the whole evaluation runs end to end on our own model.
- **Suites:** the standard tasks in the original SimplerEnv once, as a smoke test of the harness [TR §2.7]; full suites on the port.
- **Diagnostics:** error on held-out Bridge data against the "always predict the average action" baseline; "ever succeeded" against "succeeded at the last step"; the failure-label histogram; 8 rollout videos per task; the failure-labeller check against hand labels (section 8.3).
- **Pass mark:** there is **no simulator pass mark**. A policy this small is expected to score near zero in the simulator. The stage passes if its error on held-out data beats the average-action baseline [D §4], [TR C20].
- **Picture for the learning note:** a grid of rollout frames, each with its failure label.

### Stage 2: the base model

- **What runs:** stage 2a, 2,000 steps × 256 on image-text data only with the vision encoder fixed; then stage 2b, the joint run, trained first for 5,000 steps × 256 on robot data and image-text data together, then continued to 20,000 to 50,000 steps or more [D §8].
- **The stage-2a gate, before any robot training** (changed on 21 December 2026, [D §8]). It needs no simulator and uses held-out sets that no training step sees ([data.md](data.md), step P12). It measures VQAv2 exact match on the held-out VQAv2 slice (about 1,000 images and 5,300 questions, after lower-casing and removing punctuation and articles; the slice comes from the VQAv2 training split and has one answer per question, so it is not comparable with published VQAv2 scores) and the share of the 1,000 held-out Bridge box questions (from `val` episodes) whose predicted box overlaps the label with IoU ≥ 0.5 (an answer that does not parse as four numbers is a miss). Both are measured with real images and with each question paired with another question's image (a fixed permutation), on the final stage-2a model and on the projector-only model at step 400, the baseline. Both conditions must hold [thresholds our choice]:
  1. **Shuffled images:** for both scores, real images beat shuffled ones by at least max(2 points, 3 standard errors of the difference). This shows the model reads the image rather than guessing from the question.
  2. **A clear rise over the baseline:** VQAv2 and the box score each rise over the projector-only baseline by at least max(5 points, 3 standard errors of the difference). This shows that training the language model taught it to read the image tokens.
  - The old absolute bars (VQAv2 at least 60%, half of the boxes) are still reported but no longer decide.
  - The same three numbers are logged for both language models (Qwen3 and Granite), as an early comparison. If the gate fails, stage 2a trains longer; robot training does not start until it passes.
  - During stage 2b the VQAv2 and Bridge box scores are rerun at every saved checkpoint. If either falls by more than 5 points below its stage-2a value, the image-text loss weight is raised from 0.1 to 0.3 [D §4].
- **Go/no-go:** after the first 5,000 steps of stage 2b (counted from the start of 2b, not of 2a), the model should reach about 15% on the practice dev split (our choice) [D §4]. The exact number is written in the stage-2 pre-registration file first. Test tasks are not run for this decision.
- **Levers, on the practice dev split only:** steps executed per chunk (1, 2, 4 or all), blending of overlapping chunks, chunk length, image augmentation, action normalisation, and the step limit as a diagnostic of time-outs [D §4]. Run-time settings are compared on one checkpoint with the same layouts and noise keys. The chosen run-time settings become protocol version 2. Reported test scores always use the standard step limit.
- **Along the way:** practice-dev-split success at saved checkpoints, to draw a learning curve and decide how long to train. **The checkpoint that goes forward is chosen from validation loss and the dev split, never from test scores** [D §5], [TR C26].
- **Raw or EMA weights** (21 December 2026, [D §8]): stage 2b saves an EMA of its weights next to the raw ones. Which of the two goes forward is decided on the practice dev split only, on one checkpoint with the same layouts and noise keys, before any test score is taken. `run.sh eval 2b:N --ema` runs the EMA weights.
- **No practice layouts on the standard tasks.** SimplerEnv's four standard WidowX tasks take the layout number modulo 24: layout 1000 is layout 16, and layouts 1000 to 1023 are the 24 test layouts in another order. So the practice dev split exists only on the practice tasks of section 4.7, and `sim_client.py` refuses layout numbers above 23 on the standard tasks. Since 21 December 2026 the practice tasks exist; the early checks of 2b (steps 1,000 and 2,000) run the grasp probe of section 4.7 (`box/run.sh eval 2b:N --probe`) next to the validation numbers.
- **Suites, on the chosen checkpoint:** full suites; the standard tasks in the original SimplerEnv (milestone); the instruction check.
- **Diagnostics:** the "ever succeeded" against "last step" gap; SimplerEnv's own progress flags per episode (source object grasped, grasp held for 5 steps, right or wrong object moved; ever and at the last step, summed per task in `results.json`); in validation, open-pi-zero's action accuracy at 0.05, 0.1, 0.2, 0.3 and 0.5, the share of predicted numbers outside −1 … 1, the ViT head's ℓ1 against always predicting the average action, and the gradient reaching the vision encoder from each loss; failure-type mix per task; the stage-2a gate scores at every checkpoint (does the language model still read images?); next-token loss on held-out plain text before and after training (does it keep its text?).
- **Compared with:** the stage-1 model on the main set, which mainly shows that the base model is well above zero.
- **If it stays weak:** if the chosen checkpoint still misses the go/no-go level on the dev split after long training, later stages are still run but are judged mainly on offline measures, and the notes say that simulator comparisons are floor against floor [LT §6a H4].
- **Picture:** dev-split success against training steps, and sample simulator clips from saved checkpoints.

### Stage 3: predicting future video

- **What runs:** the stage-2b run again, from the same stage-2a checkpoint with the same seed, data order and steps, with video prediction added to the action expert (π1, section 3.3): targets 5 and 10 steps ahead, loss weight fixed at 0.1, the self-flow loss inside it, the language model and the vision encoder trained exactly as in plain 2b [decisions.md, section 9]. The weight is fixed and not tuned [TR C28].
- **Compared with:** the plain 2b run, checkpoint for checkpoint at the same steps (5,000 first, then each later step both runs reach), on the same states. This is a matched comparison of one idea, not a before-and-after one: same start, same data, same steps [decisions.md, section 9].
- **What the simulators offer for this robot.** The original SimplerEnv lists four WidowX tasks, all in its visual-matching setting; its variant suites (other lighting, backgrounds, table textures and distractors) exist only for the Google robot. Harder WidowX scenes therefore come from the ManiSkill 3 port, where sections 4.3 and 4.4 build them from objects the simulator already has.
- **Suites: the smallest honest set.** Two primary comparisons, Holm-corrected:
  1. **The main comparison set** (576 states, section 5.1): the four standard tasks on the port (136), their randomised layouts (200), and own tasks 3, 6, 7, 8 and 10 (240), which already bring new objects (apple, orange, coke can) and new targets.
  2. **Harder scenes** (144 states): own task 14 (the carrot among the spoon and the eggplant, 48 layouts) and change D1 at +4 distractors on the four standard tasks (24 states each, 96). D1 otherwise waits for stage 6; it runs here because "does imagining the future help in clutter" is the question this stage asks of distractors.
  - The four standard tasks in the original SimplerEnv (96 states × 3 seeds) run once, on the chosen checkpoint of each run, only for the published comparison. The chained tasks and the instruction check are exploratory here.
- **For context, π1's ablation** (π1, figure 17, short-horizon tasks): without video co-training 44.0 successes per hour and 76% task progress, with it 49.9 and 83%. With Holm correction, our 576 paired states detect a 7-point difference only if the two runs disagree on at most about a quarter of them (section 5.4).
- **Diagnostics:**
  - with the video loss weight at 0, the run must match plain 2b [decisions.md, section 9];
  - "video off" test: action outputs identical with and without video tokens;
  - video loss by action-noise level, logged during training and drawn as a curve (if video uses the actions, its loss should fall when actions are less noisy), and at each validation the video loss with clean against pure-noise actions;
  - future-frame quality against a "copy the current frame" baseline, compared as a clean-latent estimate at the training noise levels, not from full samples (a sharp sample can lose to the copy baseline while being correct) [TR §2.4];
  - decoded predicted frames against real frames on held-out Bridge data, with the copy baseline alongside;
  - a probe of future gripper position from the action expert's features, against the same probe on the plain 2b run's expert.
- **Pass mark:** the predicted future must beat the copy-the-current-frame baseline by at least 10% in latent error on held-out Bridge data. Otherwise the video branch is not learning anything about motion, and the comparison is reported as uninterpretable [EV §5].
- **What comes next:** stage 4 adds reasoning into the same run. This comparison only says whether video helped; no choice for later stages depends on its test score [LT §2a].
- **Picture:** a frame strip (current, predicted 1 s ahead, real 1 s ahead, predicted 2 s ahead, real 2 s ahead, copy baseline), and the paired difference with its CI per suite.

### Stage 4: reasoning

- **What runs:** reasoning in the joint run from the stage-2a checkpoint (π1, section 3.5): memory, task-level thinking with coordinates, a subtask, motion-level thinking, then actions, with about 50% of samples dropping the text [D §11]. In v1 at most a light run; in v2 with everything else.
- **Comparisons:** the same model with reasoning on against reasoning off at test time (primary), as π1's "no reasoning" ablation; and reasoning on against subtask only, π1's exact ablation mode. Both compare one model with itself, so the only difference is the text.
- **For context, π1's ablation** (π1, figure 17): without reasoning, 41.7 successes per hour against 49.9 and 78% against 83% task progress on short tasks; 6.5 against 9.8 and 71% against 79% on longer ones.
- **Suites:** full suites, with attention on the long-task test (section 4.10), the instruction check, own tasks 12, 14, 15 and 23, and the ordered and "except" chains.
- **Diagnostics:**
  - **All offline action measures use decoded text or no text, never the label text.** The text summarises the target actions, so with label text the action network could copy instead of plan [TR change 7].
  - **Swap test:** in the task-12 and task-14 scenes (48 states), once the object is grasped, replace the subtask and motion text with text naming the other target. The follow rate is the share of episodes that end with the object on the injected target, minus the same share without injection [EV §5].
  - Text quality on held-out chains: subtask agreement with the labels, the distance from the points in the thinking to the detector's boxes, and whether the plan's done flags match.
  - Memory against simulator state: does the plan mark a step done exactly when the simulator says it is?
  - Time per control step with reasoning on and off.
- **Pass marks:** the labelled data passes its checks before training [D §11]; the subtask agreement bar and the follow rate (at least 20 points) are fixed in the pre-registration file. If the follow rate is near zero, the action network ignores the text and no gain can be credited to it [EV §5].
- **Picture:** a rollout strip with the thinking, subtask and memory under each frame, and the swap-test bar.

### Stage 5: value expert and advantage conditioning

- **What runs first:** the check that episode lengths vary enough within a task to carry a signal [D §4], and the practice runs: about 2,400 or more episodes from v1 checkpoints, on the practice tasks only (section 4.7) [D §12]. Then the value expert trains with the policy in v2's joint run, learning V and Q with a distributional TD loss, and the policy is conditioned on the quantile q [D §12].
- **Comparisons:** the same model at its chosen q against q = 0 (primary), as π1's "no advantage" ablation; and success against requested q across {0, 0.3, 0.6, 0.9, 1.0} on the main set.
- **For context, π1's ablation** (π1, figure 17, short tasks): at q = 0, 44.8 successes per hour against 49.9, and 79% against 83% task progress.
- **Suites:** the main set at each q; full suites and the long-task test at the q fixed beforehand on the practice dev split. V is also scored as a success predictor on logged test episodes, which involves no training [EV §5].
- **Diagnostics:** the value checks from the value specification [VA], on held-out episodes, logged during training: V1, how well V tracks time-to-go on held-out successes (target above 0.8); V2, how well V separates success from failure halfway through an episode (area under the ROC curve, target above 0.75); V3, the same on training episodes against held-out ones, to catch memorisation (gap under 0.1), which matters more now that the value expert trains on every episode; V7, whether V is just a clock (a fit from the step number alone). Value traces for 10 successes and 10 failures. The two value-check tasks of section 4.7. The gap between dev-split and test success, as a sign of familiarity with the simulator.
- **Pass mark:** V1, V2 and V3 meet their targets; the primary comparison passes its test and success does not fall from 0.6 to 1.0. If the primary comparison is flat, the value checks are the result [VA], [EV §5]. Every model trained on practice runs carries `sim_data=true`.
- **Picture:** success against requested q with a CI band, and a panel of value traces.

### Stage 6: the honest scorecard

- **What runs:** no new training. The v1 runs (plain 2b, 2b plus video, any reasoning run) and the v2 run on the full suites and the long-task test; the v2 model also with reasoning off, at q = 0 and with history off; the standard tasks in the original SimplerEnv for the final models (milestone); the controlled changes (section 4.4) and the camera test (section 4.5) once on the final model; optionally the 40 longer chains; and the Google Robot test, as a curiosity for v1 models and as a second benchmark for v2 [D §10, §16].
- **Diagnostics:** v1 against v2 on every suite; the v2 model with each piece switched off; the shift in failure types from plain 2b to v2; chained-task progress against chain length; the instruction check across runs.
- **What it cannot show:** what v2 would be without a piece trained in; switch-off results show only what the trained model relies on. v2 against v1 differs in many things at once. Separately trained runs without each piece are ablations for later [D §10].
- **Pass mark:** none; this is the report.
- **Picture:** v1 and v2 side by side, and the v2 model with each piece switched off, with CIs and `sim_data` models marked.

---

## 7. Reporting

- **Per-episode release:** for every evaluated checkpoint, a JSONL file is published with `sim`, `suite`, `task`, `state_id`, `eval_seed`, `train_seed`, `ckpt_step`, `success_final`, `success_ever`, `first_success_step`, `progress`, `failure_label`, `exec_steps` and all versions [EV §4.6], [D §5].
- **Every tested checkpoint is reported,** including failed ones. No checkpoint chosen from test scores, no extra training decided from test scores [D §5].
- **Protocol card** next to every original-SimplerEnv table: step limit, success rule, executed actions, control mode, number of episodes, checkpoint rule, and the number of training steps [LT Part 4].

---

## 8. Failure labels from simulator state

### 8.1 What is logged at every step

For every object: pose and velocity. Also whether the gripper is grasping each object (the simulator's `is_grasping` test: at least 0.5 N of force at an angle under 85°), gripper pose, gripper command and opening, contact force between object and target, and each goal's condition for chained tasks. Per episode: the settled positions and the full simulator state at the start [SC], [EV §6.2].

### 8.2 Labels

The first rule that matches wins. "Thr" is the task's own success distance in the table plane: half the target's diagonal plus 3 mm [SC]. Thresholds are the simulator review's proposals or this document's choices [EV §6.3].

| Order | Label | Rule |
|---|---|---|
| 1 | Success | Task condition true at the last step (chained tasks: LADDER's rule). |
| 2 | Success then undone | Condition true at some step, false at the last step. |
| 3 | Off the table | Any task object ends more than 5 cm below the table height. |
| 4 | Wrong object | An object that is neither the one to move nor the target is grasped for at least 3 steps in a row, or it moves more than 3 cm while the right object moves less than 1 cm. |
| 5 | Missed grasp, never reached | The object is never grasped, and the gripper never comes within 5 cm of its centre. |
| 6 | Missed grasp, reached | The object is never grasped for 3 or more steps in a row, and the gripper came within 5 cm with the gripper closed at least once. |
| 7 | Holding at timeout | The object is grasped at the last step. |
| 8 | Dropped on the way | The object was grasped, then lost while more than 2 × Thr from the target, and not picked up again. |
| 9 | Near miss | The object is released and resting, not on the target, within 2 × Thr. |
| 10 | Wrong place | The object is released and resting, more than 2 × Thr from the target. |
| 11 | Other timeout | None of the above. |

- **Flags recorded with the label:** target knocked (target moved more than 2 cm); a distractor moved more than 5 cm (which also fails LADDER episodes); number of re-grasps.
- **Chained tasks:** each goal gets its own label, plus "stalled at goal k" and "order broken", from LADDER's record of when each goal was first done.

### 8.3 Checking the labeller

100 episode videos from the stage-1 and pipeline-check runs, chosen to cover all labels, are labelled by hand. The automatic labels must agree on at least 90%. The rules are fixed before stage 2 [EV §6.3].

### 8.4 Known problems in the simulator code, and the workaround for each

These were found by reading the ManiSkill 3 source at commit `62ff3a5` (file `mani_skill/envs/tasks/digital_twins/bridge_dataset_eval/base_env.py`) [SC], [EV §6.1].

| Problem | What goes wrong | Workaround |
|---|---|---|
| **Bounding box taken from environment 0 only** | The rotated bounding boxes of the object and target are taken with index `[0, :, 0]`, so every parallel environment uses environment 0's object orientation in its success test. This matters for the eggplant task, whose 64 configurations include 8 different object turns. | Run eggplant in batches of 8 environments that share one turn. The turn index is the episode id modulo 8, as the reset code computes it. Also recompute success for each environment with its own settled bounding box, as LADDER does, and report any disagreement. |
| **Crash when an object has no "scales" entry** | When the object metadata lacks "scales", the code calls `.append` on a dictionary, which raises an error. Hidden for the stock objects; it will crash for new ones. | Every object metadata file we write gives every object `"scales": [1.0]`. A unit test loads every task once. |
| **Dead diagnostic flags** | `moved_correct_obj` and `moved_wrong_obj` are commented out and always false. The original SimplerEnv computes them. | Our logger computes object movement itself in both simulators. |
| **Episode statistics not saved with the state** | Statistics such as consecutive grasp steps are kept as Python attributes outside the saved simulator state. | Our logger records the per-step state itself (section 8.1). |
| **Memory leak when environments are re-created** | Repeatedly creating environments leaks memory (ManiSkill issue #1474, SimplerEnv issue #87). | One environment object per process, reused with reset. |
| **Controller and backend drift** | The port's inverse kinematics changed after validation, and CPU and GPU simulation differ. | Pin `mani_skill==3.0.1` and `sapien==3.0.3`, run all port evaluations on one backend, and record it. |
| **A permissive success test** | The spoon counts as on the towel without contact. | Not changed, because it is the standard rule. Listed in section 12. |

---

## 9. Cost

All figures in this section are **estimates**. They are replaced by measurements after job 2 (section 11).

### 9.1 Assumptions

- **ManiSkill 3 port:** about 2,900 single-step episodes per hour on one small GPU, and about 45 seconds per batch of 24 episodes per 100-step chained goal. Up to 3 times slower in the pessimistic case [SC], [EV §7.1].
- **Original SimplerEnv:** about 15 seconds per standard-task episode on average (eggplant runs 120 steps), and about 25 seconds per Google Robot episode [EV §7.1].
- **Policy:** fp32, about 2.5B parameters, on an 11 GB card. In the stage-0 pilot a same-size stand-in took about 272 ms per action chunk there (measured on a stand-in). The times in this section were estimated for a 0.5B model, so the policy's share of them will be larger, and larger again if the model re-plans after every step. Text decoding from stage 4 on multiplies time by about 1.3 [EV §7.1].

### 9.2 One evaluation of one model (small-GPU hours)

| Block | Episodes | Central | Pessimistic |
|---|---|---|---|
| Main comparison set | 576 | 0.2 | 0.6 |
| 14 short chains | 672 | 0.75 | 2.3 |
| Other five own tasks | 240 | 0.1 | 0.3 |
| **Full suites (every evaluation)** | **1,488** | **about 1.05** | **about 3.2** |
| Standard tasks, original SimplerEnv (milestones) | 288 | 1.2 | 3.6 |
| Controlled changes and camera test (stage 6) | 2,016 | 0.8 | 2.4 |
| Google Robot (optional, stage 6) | 540 | 3.5 | 10.5 |

Sources: [EV §7.2], [LT §2e]; the totals are this document's arithmetic.

### 9.3 The whole plan

| Item | Small-GPU hours | Large-GPU hours |
|---|---|---|
| First jobs (section 11) other than the pipeline check | 10 to 30 [LT §2f] | — |
| Pipeline check, both steps (2 × 960 episodes), plus the calibration run | — | 6 to 16 [est: twice the 3 to 8 of LT §2f] |
| About 15 full-suite evaluations across stages 1 to 6, plus dev-split checks during stage 2 | 21 to 64 | — |
| About 5 milestone runs on the original SimplerEnv | 6 to 18 | — |
| Stage 6 extras (changes and camera; Google Robot optional) | 2 to 26 | — |
| Stage 5 rollouts | 1 to 3 [LT §2f] | — |
| **Total for evaluation** | **about 40 to 140** | **about 6 to 16** |

This is more than the learning-track note's evaluation estimate (about 25 to 70 small-GPU hours [LT §6b]), because the 14 short chains now run at every evaluation [D §5]. It is a rough estimate made for a smaller model. If simulator rendering works only on a rented GPU, evaluation is paid for by the hour; an earlier estimate, made for a smaller model, was roughly $10 to $80 for all of it.

---

## 10. Before the first evaluation: rules that apply to every stage

- The checkpoint tested is chosen from validation loss and the practice dev split, and written down before it is tested.
- No setting, checkpoint or training length is chosen from test scores. Tuning uses the practice dev split; training length uses validation loss and the dev split [D §5].
- Every result is published per episode, including failures.

---

## 11. First jobs, in order

| # | Job | What it shows |
|---|---|---|
| 1 | **Rendering test.** On one small-GPU machine with no screen, check that the graphics driver and Vulkan libraries are present, then render 4 parallel carrot-on-plate environments in the port and one in the original SimplerEnv, and save one frame from each. Look at the frames to check that the background photo lines up. If it fails, try in order: a driver configuration fix (writing the Vulkan driver description file by hand and pointing `VK_ICD_FILENAMES` at it), a container, the large-GPU machines, a rented GPU, and finally a different simulator [D §6]. | Whether simulator images can be drawn at all. Both simulators need the same graphics driver, so this blocks all simulator testing. |
| 2 | **Simulator speed test, no policy.** The port at 24, 48 and 64 parallel environments for 60 zero-action steps; the original at one environment per process and 2 to 4 processes per card; one chained task. Run twice to check whether repeated runs are identical. | Replaces every speed figure in section 9 with a measurement. |
| 3 | **Image check.** Compare Bridge frames with simulator frames to see whether Bridge was squashed or centre-cropped from 640×480 to 256×256, and fix the resize path to match. | A wrong guess would distort every test image [TR §3.5]. |
| 4 | **Open-loop replay.** Replay the recorded actions of 20 Bridge episodes through our adapters in both simulators, with no model. Pass if the simulated gripper path follows the recorded one with a median position error under 2 cm and no sign flips on any axis [EV §2.2]. | Frames, signs and rotations are right before any model is involved. |
| 5 | **Scripted completability and frozen lists.** Run LADDER's scripted policy through our change-in-pose runner on the 14 short chains (pass: at least 90% complete) and our scripted expert on the randomised and own-task candidates. Freeze, hash and commit the test layout lists and `task_registry.yaml`. Generate noisy scripted rollouts on practice tasks to give the failure labeller inputs with known causes. | Every test task is solvable, and all test lists exist before any model is tested. |
| 6 | **Pipeline check** (section 3), step 1 then step 2, on a large GPU. Then the calibration run on the port. | The testing pipeline reproduces a published result. |
| 7 | **Noise sizing.** The reference model, 12 repeats on the 24 states of the carrot and stack tasks, on two different machines. | How much scores vary between repeat runs; sets the number of evaluation seeds for the original-SimplerEnv standard tasks (3 is provisional). |
| 8 | **Policy and simulator memory test.** The pilot showed that the policy alone fits on an 11 GB card in fp32 (10.4 GB, measured on a stand-in). Test whether 24 and 48 port environments fit beside it on the same card, or whether the simulator needs its own card through the policy-server and simulator-client split. | Fixes the batch size and the card layout for testing. |
| 9 | **Stage-1 evaluation,** then the labeller check (section 8.3). | The evaluation runs end to end on our own model. |

---

## 12. What this evaluation cannot tell us

1. **How the model would do on a real robot.** The match between this simulator and the real robot was checked on only 3 weak policies from 2024, and one well-known model worked on the real arm while scoring near zero in the simulator [EV §9]. Our numbers rank our own models in the simulator.
2. **What an idea does when trained in from the start.** Every result from stage 3 on is about adding an idea as a fine-tune of a trained model. π1 trains everything together, which is a different question [D §1].
3. **Whether a difference would survive a different seed.** With one seed, results are "these two trained models differ", and differences under about 10 points are not treated as meaningful [D §1].
4. **The effect of each idea on its own.** The stages are chained: the stage-4 comparison sits on top of the video model, and stage 5 on top of stage 4 [LT §2b].
5. **What caused a change.** Each comparison is before and after: the later checkpoint also trained for more steps and on different data. Only the later ablations can separate the idea from the extra training (section 5.5).
6. **Real-world behaviour after stage 5.** Practice rollouts share the robot, the photo background, the camera and the physics with every test task, so a stage-5 gain may be familiarity with the simulator. The `sim_data` flag marks this but cannot remove it [EV §9].
7. **How well our port suites track reality.** The port's controller changed after validation, and our own tasks use objects whose textures are not matched to Bridge. These suites measure differences between models, not absolute ability [EV §9].
8. **Camera robustness in a realistic setting.** The camera test exists only without the photo background, so its drops mix the camera change with a rendering style the model never saw.
9. **Lighting robustness.** Only the robot and objects are relit; the background photo never changes [SC].
10. **Comparability with LADDER's own leaderboard,** because we use a different controller and runner.
11. **New skills.** Test chains reuse placement skills that also appear in practice tasks, so chained results speak to combining skills, not to learning new ones.
12. **Whether the success tests match human judgement.** For example, the spoon counts as on the towel without touching it. The labeller is checked against hand labels; the success tests themselves are not.
13. **Robustness to unfamiliar backgrounds.** The background photo is a real Bridge scene, so the standard tasks are familiar in that respect.
14. **Real-time behaviour.** The simulator waits for the model, so slower text decoding costs nothing here although it would on a robot. Only time per step is reported.
15. **Transfer to another robot.** A model trained only on Bridge will probably score near zero on the Google Robot, so that test says little either way.
