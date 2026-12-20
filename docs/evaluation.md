# Evaluation

> **Changed on 20 December 2026.** The brain is now a bigger model, Qwen3-VL-2B (see [decisions.md](decisions.md), section 3). The tasks, settings, splits and statistics in this document did not change. The lines on which card runs the tests have been updated, because the bigger model does not fit on an 11 GB card at full precision. The time estimates were made for the smaller model and are now too low.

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
| Brain, hands | This project's names for the VLM backbone and the action network (see `decisions.md` §3). |
| KI | Knowledge Insulation. The action network reads the brain's internal state, but its training signal is blocked from flowing back into the brain. |
| Flow matching | The method the action network uses to turn random noise into an action sequence in a fixed number of small steps ("flow steps"). |
| WidowX | The small robot arm used in the BridgeData V2 dataset and in the simulator tasks. |
| Bridge | BridgeData V2, the real-robot dataset used for training (`decisions.md` §2). |
| End effector (EE) | The gripper end of the arm. |
| Episode | One attempt at a task, from a starting state until the step limit. |
| Starting state, layout | One fixed arrangement of objects and robot at the start of an episode. Each has a number (its id). |
| Twins | Two fine-tunes that start from the same parent model, see the same data in the same order with the same random noise, and differ only in the idea being tested (`decisions.md` §4). |
| Parent | The stage-2 model that every later twin starts from. |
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
| **Original SimplerEnv** | SimplerEnv `main` at commit `eddb569`, on the `ManiSkill2_real2sim` physics fork at commit `ef7a4d4` | The four standard tasks, for comparison with published tables. The pipeline check (section 3). The optional Google Robot test. | Every published table for this robot uses it. Only its numbers can sit next to published numbers. [D §5], [EV §1] |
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

**How many predicted actions are executed: predict 8, execute 4.** The model predicts the next 8 actions at once (an "action chunk"). The robot executes the first 4, then the model looks at a new image and predicts again, so it re-plans every 0.8 seconds [D §3]. Executing fewer means more frequent correction but more model calls and jerkier motion; executing all 8 means acting longer on a stale view. This choice alone can change scores by many points, so it is fixed. A sweep over 1, 2, 4 and 8 executed actions is run once as a diagnostic, never to choose a setting after seeing test results [EV §2.1].

### 2.2 All fixed settings

| Setting | Fixed value | Source |
|---|---|---|
| Step limit | Standard tasks and our own single-step tasks: 60 (eggplant and sink-scene tasks: 120). Chained tasks: 100 per goal. Google Robot: 80. Practice rollouts: 60 for every task, including the sink practice task. | [D §5], [FC, S3], [EV §2.1], [TR C36] |
| Success rule | Standard tasks, own tasks and controlled changes: task condition true at the last step. Chained tasks: LADDER's own rule (stop at the first step where all goals hold; a distractor moved more than 5 cm fails the episode; ordered tasks check the order). Always log "ever succeeded", "succeeded at the last step" and the first-success step. | [D §5], [SC], [EV §2.1] |
| Actions predicted and executed | Predict 8, execute 4. No averaging of overlapping chunks. | [D §3] |
| Flow steps | 10. The starting noise for each model call comes from a random generator keyed on (task, starting state, evaluation seed, call number), identical for every model. This is called "common random numbers": it removes one source of noise from paired differences. | [D §3]; keying [EV §2.1] |
| Inference precision | fp32 (full precision), because the reference model's authors measured drift between bf16 and fp32 inference. The 2.6B model needs about 10.4 GB for its weights alone in fp32 [est: 2.6B parameters at 4 bytes each], so it does not fit on an 11 GB card next to the simulator, and testing runs on a 48 GB card. If the stage-0 pilot shows that 16-bit weights on an 11 GB card give the same scores, that can be used instead, but then for every model that is compared. | [D §5], [EV §2.1] |
| Image | Render the simulator's `3rd_view_camera` at 640×480. Resize to 256×256 the same way Bridge frames were stored (whether Bridge was squashed or centre-cropped must be checked on day 1; see section 11, job 3). Then apply the training transform: enlarge to 512 pixels, giving 64 image tokens, using the one resize function from the training code. Never render at a smaller size in the simulator. | [D §3], [FC #15], [TR §3.5, C1] |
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
| Checkpoint tested | The final training step, declared in the run configuration before training starts. No best-checkpoint picking. No weight averaging (EMA) in version 1. | [D §5], [TR §4.1] |
| Stage-specific inference | Stage 3: video tokens are dropped at test time. Stage 4: greedy text decoding, subtask text refreshed every 4 steps (at every re-plan). Stage 5: the requested quality level and the guidance strength are fixed on the practice dev split, never on test tasks. | [D §4], [TR C8], [VA] |
| Hardware and software | Every model of ours that is compared runs on the same GPU type, which is now a 48 GB card. The public reference model in the pipeline check needs 13.6 GB in fp32 and runs on the same kind of card. Driver, CUDA, PyTorch, `mani_skill`, `sapien` and every repository commit are logged. | [EV §2.1], [TR §4.1] |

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
| Standard tasks, published setting | Original SimplerEnv | 24 per task (eggplant: 8 positions × 3 turns) = 96 | 96 × 3 seeds = 288 | At milestones only: the stage-1 model, the stage-2 parent and its twin, and the stage-7 pair. The only numbers placed next to published tables. [LT §2e] |
| Standard tasks, port | ManiSkill 3 port | 24, 24, 24, and all 64 eggplant configurations = 136 | 136 | Part of the main comparison set (section 5) |
| Standard tasks, randomised | ManiSkill 3 port | 100 per task, sampled once inside each task's standard region (15 cm square for carrot and spoon, 20 cm for stack, the eggplant grid box), with turns from the standard range. Kept only if the scripted expert solves it. | 200 in the main set (the first 50 ids per task); all 400 in the optional three-seed upgrade | Main comparison set |

On the port, eggplant ids 0 to 23 would cover only 3 of the 8 positions, which is why all 64 are used [EV §3.1].

**Published reference points for the original-SimplerEnv numbers**, always labelled with their protocol: open-pi-zero 68.4 (3.3B, Bridge only, author's fork); miniVLA with SALT 71.9 (0.5B, protocol not fully stated); Octo-Small 26.7 [BR], [FC, S12]. Scores around 95% use 1,200 steps and first-time success and are not comparable [FC, S10, S11].

### 4.2 Chained tasks (LADDER SimplerEnv-Long)

LADDER is a published benchmark of chained tasks ("put everything on the plate", "everything except the eggplant", tasks in a set order) built on the ManiSkill 3 port. Its SimplerEnv-Long suite has 54 tasks [FC, S7]. Its own low-level policy scores 8.7% on the full suite, so long chains would sit at zero for us. The 14 shortest chains run at every evaluation [D §5].

| Subset | Tasks (LADDER names) | Goals | Used |
|---|---|---|---|
| **The 14 short chains** | `all1_plate`, `all1_towel`, `all2_plate`, `all2_towel`, `all3_plate`, `split2`, `split3`, `ordered_plate_2`, `ordered_plate_3`, `except_eggplant_2`, `except_eggplant_3`, `spoons2`, `move_plate_to_towel_2`, `relay2e` | 30 in total | Every evaluation |
| The 40 other chains | All remaining SimplerEnv-Long tasks | — | Optional, once, on the stage-7 pair only |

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
- A later batch (stacking on a block on the plate, eggplant into the sink, pushing, the YCB banana) is not part of the learning track.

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

(D5, swapped instructions, is covered by own tasks 12, 14 and 15.) That is 9 levels × 6 anchors × 24 = 1,296 episodes. This suite runs once, on the stage-7 pair [TR §5.1].

### 4.5 Camera test without the photo background

The background photo is aligned to one camera pose, so the camera cannot move while the photo is used [D §5], [SC]. Camera changes are therefore tested only with the photo turned off (`rgb_overlay_mode="none"`), which shows the plain simulated table.

- **Levels:** no photo at the standard camera (the baseline for this test); camera moved 2 cm; moved 4 cm; turned 5°; focal length +10%.
- **Size:** 5 levels × 6 anchors × 24 = 720 episodes, once, on the stage-7 pair.
- **Measure:** each drop is taken against the no-photo baseline, never against the photo version.
- **Label:** every figure from this test is labelled "simulated rendering, not visually matched; less realistic". The step from photo to no photo is reported on its own: it measures the rendering gap, not camera robustness [EV §3.4].

### 4.6 Optional: a robot never trained on (Google Robot)

No Google Robot data is used in training [D §2], so this tests a robot the model has never seen. It runs in the original SimplerEnv only, because these tasks were never ported [SC]. It is optional and run on the stage-7 pair only [D §4].

| Task | Starting states | Steps |
|---|---|---|
| Pick up the coke can | 25 positions × 3 orientations × 4 robot colourings = 300 | 80 |
| Move an object near another | 60 × 4 robot colourings = 240 | 80 |

The drawer tasks are left out, because they need ray tracing and support for it on our hardware is unverified [TR §4.1]. The expected success is near zero, so the grasp rate (the object was grasped at any point) is reported as well. The result is reported as a curiosity [D §4].

### 4.7 Practice tasks

Rollouts for training (stage 5) are collected only on these 8 tasks [D §5], [DP §5], [TR C12]:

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

Three tasks proposed earlier are excluded because they are near-copies of standard tasks: carrot on plate with a towel present, the standard stack with turned cubes, and carrot near the plate [TR C12].

Two further tasks, "put the sponge on the towel" and "put the spoon into the yellow basket", are **value-check tasks**: no rollouts are collected on them and they appear in no test suite. They are used only to check the stage-5 value model on tasks it never saw [DP §5], [TR §3.8].

### 4.8 Rules that keep practice and test apart

These rules are enforced by **one committed task list** (`task_registry.yaml`), read by both the rollout collector and the evaluator [D §5], [TR §4.5]. Every task in it has a class: TEST, PRACTICE or VALUE-CHECK. The collector refuses any task that is not PRACTICE, any layout id below 1100, and any test object. The training data loader refuses any rollout whose task is not in the practice list. A check script fails the job if any collection or demonstration configuration names a TEST task.

| Rule | Statement | Source |
|---|---|---|
| R1. Task identity | A task identity is (scene, objects to move, targets, instruction template, distractors). Each identity has exactly one class. | [EV O1], [TR §3.8] |
| R2. Layout numbers | TEST layouts use ids 0 to 999 (standard 0 to 23; randomised and own-task layouts 100 to 999). The practice dev split uses ids 1000 to 1099 and is used only for tuning. Rollouts are collected only from ids 1100 and up, so that settings are never tuned on episodes the models trained on. The random generators for the ranges are separate. | [D §5], [TR C14] |
| R3. Objects reserved for testing | Apple, orange, coke can, pepsi, 7up, blue bottle and the YCB banana never appear in any practice episode, as object or as distractor. Practice distractors come only from {sprite, fanta, redbull, sponge}. | [EV O3], [TR C13] |
| R4. Changes reserved for testing | Camera moves, the no-photo mode, the background swap, reworded instructions and target-object variants are never used in practice. Lighting and position range may vary in practice only at levels that do not overlap the test levels: lighting ×0.75 and ×1.5; position half-size up to 7.5 cm with turns up to ±30°. | [EV O4], [TR C13] |
| R5. Standard tasks are untouchable | The four standard tasks, in either simulator and at any layout, together with LADDER `all1_plate` and `all1_towel`: no rollouts, no scripted demonstrations, no tuning, no checkpoint choice, no decision about training length. Ever. | [EV O5], [TR C26] |
| R6. Shared sub-skills are allowed | Putting a carrot on a towel happens in practice task 1 and inside test chains. So chained-task results support "practised skills combined in new ways", not "new skills". | [EV O6] |
| R7. No Google Robot data | No Google Robot (Fractal) data enters training. | [D §2] |
| R8. Simulator-trained models are flagged | Any model that trained on simulator data (stage 5 onward) carries `sim_data=true`, and its results are reported separately from models trained on real data only. | [EV O8] |

---

## 5. How two models are compared

### 5.1 The main comparison set

Every learning-track comparison uses the same **576 fixed starting states**, all in the ManiSkill 3 port [D §5], [LT §2e]:

| Part | States |
|---|---|
| Standard tasks on the port (24 + 24 + 24 + 64 eggplant) | 136 |
| Randomised standard tasks (first 50 ids per task) | 200 |
| Own tasks 3, 6, 7, 8 and 10, 48 layouts each | 240 |
| **Total** | **576** |

The set uses only the newer simulator, so it never mixes simulators [TR §4.3]. It starts as the first two parts and grows as the own tasks are built; a comparison is always made on the set as it stood when the stage's pre-registration file was committed.

### 5.2 Pairing on identical starting states

Both twins run the identical list of starting states, with the identical evaluation seed and the identical flow-noise keys (section 2.2). The unit of comparison is the starting state: for each state, the difference between the two models' outcomes (+1, 0 or −1). Pairing removes the variation that comes from some states being easier than others, which is most of the variation. When a suite has several evaluation seeds, the seeds of one state are averaged into one value first, because they are not independent [EV §4.2].

### 5.3 The test

- **Test:** a two-sided paired sign-flip permutation test on the per-state differences, stratified by task, with 10,000 random flips. In plain words: if the two models were really equal, each state's difference would be equally likely to have either sign, so we flip signs at random many times and see how often a difference as large as the observed one appears by chance [EV §4.2], [TR §4.3].
- **Interval:** a 95% CI for the difference from a bootstrap over states (resampling states with replacement within each task), 10,000 resamples. Single success rates get Wilson intervals [EV §4.2].
- **Several comparisons in one stage:** each stage names at most 3 primary comparisons in its pre-registration file. They are corrected with the Holm–Bonferroni method at an overall error rate of 0.05. There is no correction across stages, because each stage asks a separate question [TR §4.3]. Everything else is labelled exploratory.
- **Pre-registration:** before a stage's first evaluation, a file `prereg/stage_k.yaml` is committed with the protocol version, the twins and their checkpoint steps, the primary comparisons, the test, the pass marks and the suites. Results produced before that commit are not used for decisions [EV §4.4].

### 5.4 What size of difference 576 paired states can detect

The number of independent paired states needed to detect a difference Δ is approximately

n ≈ (z₁ + z₂)² × d / Δ²

where d is the disagreement rate, z₁ = 1.96 for a 5% error rate and z₂ = 0.84 for an 80% chance of detection [EV §4.3], [TR §4.3]. Solving for Δ with n = 576 gives the smallest detectable difference [est, arithmetic]:

| Disagreement rate d | 0.10 | 0.15 | 0.20 | 0.30 | 0.50 |
|---|---|---|---|---|---|
| Smallest detectable difference (points) | 3.7 | 4.5 | 5.2 | 6.4 | 8.3 |
| Same, with Holm correction over 3 comparisons | 4.3 | 5.2 | 6.0 | 7.4 | 9.5 |

The rate matters because only states where the models disagree carry information. Two near-identical twins disagree rarely, which makes small differences easier to detect. The formula treats states as independent, which overstates precision a little, because states of one task are related.

**Measuring the disagreement rate.** It is measured between **two seeds of the baseline**, which is the "no real difference" case every later comparison resembles [TR §4.3]. In the learning track this is a second training seed of the stage-3 control twin (the parent continued without video), run on the main set next to the first. Measuring it between stage 1 and stage 2 would be useless: stage 1 scores about zero, so the disagreement rate there just equals stage 2's success rate.

### 5.5 What one seed can and cannot support

The learning track trains each twin once, with one random seed [D §1].

- **It can support:** "these two trained models differ by Δ points (CI) on 576 paired states" [D §1], [LT §2a]. Because twins share the parent, the data order and the noise, the comparison is cleaner than two runs from scratch.
- **It cannot support:** "adding this idea helps". A different seed could give a different answer. Training-seed variation is about the size of the effects we hope to see: one published model's three-seed spread was 2.1 points on the four-task average and 9.6 points on the eggplant task alone [BR], [FC, S11]. So, although the test can detect differences of about 5 points between these two particular models, **differences below about 10 points are not treated as meaningful in the learning notes** [D §1].
- It also cannot say how the idea would behave if trained in from the start, as π1 does. Every result answers "does adding this idea as a short fine-tune of one parent change it?" [D §1].

### 5.6 The optional three-seed upgrade

The "minimum credible comparison" in `decisions.md` §1 adds:
- three parent models with different seeds, each trained to the full 20,000 steps, each meeting the stricter stage-2 pass mark from the baseline recipe (at least 40% average on the original-SimplerEnv standard tasks, eggplant at least 60, spoon at least 40) [LT Part 4], [BR];
- twins for three ideas only (video, text, advantage), one pair per parent;
- one control matched for wall-clock time against the video twin;
- a larger comparison set of 880 states, still ManiSkill 3 only: all 400 randomised standard-task states plus all 10 own tasks × 48 layouts [TR §4.3].

What it adds: the claim rule becomes "the difference has the same sign across all three parents", which supports "adding this idea as a fine-tune helps" rather than "these two models differ". Effects of about 5 points become detectable if the models disagree on fewer than about 21% of states with Holm correction [TR §4.3]. The disagreement rate is then measured between parent seeds. It costs 138 to 235 large-GPU hours and 320 to 910 small-GPU hours in total, all estimates [D §1].

---

## 6. Stage by stage

All stages after stage 2 compare twins branched from the parent [D §4]. "Full suites" below means: the main comparison set (576), the 14 short chains (672) and the other five own tasks (240). Every evaluation also logs the failure labels of section 8.

### Stage 1: flow matching and a tiny policy

- **What runs:** a two-dimensional toy that shows why flow matching is used, and a tiny policy of about 36M parameters trained on Bridge for 5,000 steps at batch 256 [D §4].
- **Twins:** none. This stage tests that the whole evaluation runs end to end on our own model.
- **Suites:** the standard tasks in the original SimplerEnv once, as a smoke test of the harness [TR §2.7]; full suites on the port.
- **Diagnostics:** error on held-out Bridge data against the "always predict the average action" baseline; "ever succeeded" against "succeeded at the last step"; the failure-label histogram; 8 rollout videos per task; the failure-labeller check against hand labels (section 8.3).
- **Pass mark:** there is **no simulator pass mark**. A policy this small is expected to score near zero in the simulator. The stage passes if its error on held-out data beats the average-action baseline [D §4], [TR C20].
- **Picture for the learning note:** a grid of rollout frames, each with its failure label.

### Stage 2: the parent, with and without Knowledge Insulation

- **Twins:** the parent (brain plus hands with KI) against a plain twin without KI, both branched from one shared 1,000-step warm-up, 5,000 steps × 256 each [D §4], [LT §2f].
- **Suites:** full suites on both twins; the standard tasks in the original SimplerEnv on both twins (milestone); the main set at 1,000 and 2,500 steps to draw a learning curve (reported only, never used to choose a checkpoint).
- **Diagnostics:** the executed-actions sweep (1, 2, 4, 8) on the port's standard tasks; the "ever succeeded" against "last step" gap; failure-type mix per task; the brain's text loss on 1,000 Bridge instructions before and after training, KI against plain (does the KI brain forget less?) [LT §3a].
- **Pass mark:** the parent must score clearly above zero in the simulator, measured on the practice layouts and not on the test tasks [D §4]. The exact number is written in the stage-2 pre-registration file before the parent is tested; for reference, the learning-track note suggests 15%, the level at which twins still have room to differ by 10 points [LT §3a]. **The decision to train longer is made from validation loss and success on the practice dev split, never from test scores** [D §4], [TR C26]. If the parent needs more training by those measures, it is continued (it can continue to 20,000 steps with nothing wasted) before it is tested. If the tested parent still misses the pass mark, later twins are still run but are judged mainly on offline measures, and the notes say that simulator comparisons are floor against floor [LT §6a H4].
- **Picture:** success against training steps, and the text-loss bars, plain against KI.

### Stage 3: predicting future video

- **Twins:** a video twin (loss weight fixed at 0.1, targets 5 and 10 steps ahead, brain frozen) against a no-video control twin, both from the parent, 4,000 steps × 128 each, trained on a 300,000-frame subset with cached video targets [D §2, §4]. The weight is fixed and not tuned [TR C28]. A second seed of the control twin is trained to measure the disagreement rate (section 5.4).
- **Optional extra twin:** if a large GPU is free, a twin that lets the video training signal reach the brain, because that is the route behind the published gains on this data [D §4]. This is the cheap part of the review's two-by-two design; it is declared in the pre-registration file before any result, not added after a null result [TR change 5].
- **Suites:** full suites.
- **Diagnostics:**
  - with the video loss weight at 0, the video twin must match the control twin exactly [D §4];
  - "video off" test: action outputs identical with and without video tokens;
  - video loss by action-noise level, drawn as a curve (if video uses the actions, its loss should fall when actions are less noisy);
  - future-frame quality against a "copy the current frame" baseline, compared as a clean-latent estimate at fixed noise levels, not from full samples (a sharp sample can lose to the copy baseline while being correct) [TR §2.4];
  - decoded predicted frames against real frames on held-out Bridge data, with the copy baseline alongside;
  - a probe of future gripper position from the action network's features, video twin against control.
- **Pass mark:** the predicted future must beat the copy-the-current-frame baseline by at least 10% in latent error on held-out Bridge data. Otherwise the video branch is not learning anything about motion, and the comparison is reported as uninterpretable [EV §5].
- **Carried forward:** stage 4 branches from the video twin regardless of its test score. This is fixed in advance so that no choice depends on test results [LT §2a].
- **Picture:** a frame strip (current, predicted 1 s ahead, real 1 s ahead, predicted 2 s ahead, real 2 s ahead, copy baseline), and the paired difference with its CI per suite.

### Stage 4: subtask text

- **Twins:** a text twin (one short `Subtask:` field written before the actions, refreshed every 4 steps, randomly dropped in training with probability 0.5) against a no-text twin, both from the stage-3 video twin, 4,000 steps × 128 each [D §4], [LT §2f].
- **Comparisons:** text twin with text against the no-text twin; text twin with text against the same twin with text dropped at test time.
- **Suites:** full suites, with attention on own tasks 12, 14, 15 and 23 and the ordered and "except" chains.
- **Diagnostics:**
  - **All offline action measures use decoded text or no text, never the ground-truth text.** The training text summarises the target actions, so with ground-truth text the action network could copy instead of plan [TR change 7].
  - **Subtask-swap test:** in the task-12 and task-14 scenes (48 states), once the object is grasped, replace the subtask text with one naming the other target. The follow rate is the share of episodes that end with the object on the injected target, minus the same share without injection [EV §5].
  - Subtask agreement with simulator-state phases (reach, grasp, carry, release), as a diagnostic only, because the mapping from free text to phases is not defined [TR C25].
  - Time per control step.
- **Pass marks:** decoded subtasks on Bridge validation data match the labels exactly in at least 60% of windows (the text-quality gate) [TR C25]; text on is no more than 3 points below text dropped; follow rate at least 20 points. If the follow rate is near zero, the action network ignores the text and no gain can be credited to it [EV §5].
- **Picture:** a rollout strip with the decoded subtask under each frame, and the swap-test bar.

### Stage 5: value model and advantage conditioning

- **What runs first:** a check that episode lengths vary enough within a task to carry a signal [D §4]. Then about 2,400 rollouts on the practice tasks only (section 4.7) [D §2], a value model (version 1: a small head on stored features) [D §3], and the policy twins.
- **Twins:** a policy conditioned on action rank against a twin trained with shuffled ranks, both from the stage-4 text twin, 4,000 steps × 128 [D §4].
- **Comparisons:** requested quality 0.9 against 0 on the ranked twin (primary); the same on the shuffled twin (expected to show nothing).
- **Suites:** the main set at requested quality 0, 0.3, 0.6 and 0.9; full suites at the value fixed beforehand on the practice dev split. The value model is also scored as a success predictor on logged test episodes, which involves no training [EV §5].
- **Diagnostics:** the value checks from the value specification [VA]: V1, how well value tracks time-to-go on held-out successes (target above 0.8); V2, how well value separates success from failure halfway through an episode (area under the ROC curve, target above 0.75); V3, the same on training episodes against held-out ones, to catch memorisation (gap under 0.1); V7, whether value is just a clock (a fit from the step number alone). Value traces for 10 successes and 10 failures. A source-tag swap (simulator rollout against Bridge teleoperation). The two value-check tasks of section 4.7. The gap between dev-split and test success, as a sign of familiarity with the simulator.
- **Pass mark:** V1, V2 and V3 meet their targets; the primary comparison passes its test and success does not fall from 0.6 to 0.9; the shuffled comparison does not pass. If the primary comparison is flat, the value checks and the shuffled control are the result [VA], [EV §5]. Every stage-5 result carries `sim_data=true`.
- **Picture:** success against requested quality with a CI band and the shuffled-control line, and a panel of value traces.

### Stage 6: action training for a ready-made image encoder

- **What runs:** a ready-made image encoder is given action-prediction training, then measured with probes on Bridge scenes it never saw [D §4].
- **Twins:** the original encoder against the action-trained one, compared by frozen probes (a small head trained to predict the next actions from fixed features, with 3 probe seeds) on held-out scenes. Optionally, one small downstream pair: the stage-1 tiny policy with each encoder, frozen, on the main set. That pair is likely near zero in the simulator, so held-out action error is its main readout [LT §3b].
- **Diagnostics:** the held-out-scene action probe; one general probe as a forgetting check; simulator probes (object position and "object grasped" from frozen features of test frames, with exact labels from simulator state).
- **Pass mark:** none. The result counts as "action training helped the features" only if the action-trained encoder's probe error is lower than the original's by more than the spread across probe seeds [EV §5]. This stage says nothing about π1's from-scratch encoder [D §4].
- **Picture:** a probe bar chart across encoders.

### Stage 7: the stacked model against a control chain

- **Twins:** the final stacked model (parent → video → text → advantage) against a control chain trained for the same number of steps with nothing added [D §4].
- **Suites:** full suites; the standard tasks in the original SimplerEnv (milestone); controlled changes (section 4.4) and the camera test (section 4.5), run once here; optionally the 40 longer chains and the Google Robot test [D §4].
- **Diagnostics:** a staircase of main-set success along the chain; the shift in failure types from the parent to the final model; chained-task progress against chain length.
- **Pass mark:** none; this is the report.
- **Picture:** the staircase plot (parent, +video, +text, +advantage, against the control chain, with CIs and `sim_data` models marked).

---

## 7. Reporting

- **Per-episode release:** for every evaluated checkpoint, a JSONL file is published with `sim`, `suite`, `task`, `state_id`, `eval_seed`, `train_seed`, `ckpt_step`, `success_final`, `success_ever`, `first_success_step`, `progress`, `failure_label`, `exec_steps` and all versions [EV §4.6], [D §5].
- **Every twin is reported,** including failed ones. No best checkpoint, no dropped seeds, no extra training decided from test scores [D §5].
- **Protocol card** next to every original-SimplerEnv table: step limit, success rule, executed actions, control mode, number of episodes, checkpoint rule, and, for the parent, "25% of the standard training length" [LT Part 4].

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
- **Policy:** fp32, about 2.6B parameters, on a 48 GB card. Its speed has not been measured. The times in this section were estimated for a 0.5B model on a small GPU, and the policy's share of them will be several times larger. Text decoding from stage 4 on multiplies time by about 1.3 [EV §7.1].

### 9.2 One evaluation of one model (small-GPU hours)

| Block | Episodes | Central | Pessimistic |
|---|---|---|---|
| Main comparison set | 576 | 0.2 | 0.6 |
| 14 short chains | 672 | 0.75 | 2.3 |
| Other five own tasks | 240 | 0.1 | 0.3 |
| **Full suites (every evaluation)** | **1,488** | **about 1.05** | **about 3.2** |
| Standard tasks, original SimplerEnv (milestones) | 288 | 1.2 | 3.6 |
| Controlled changes and camera test (stage 7) | 2,016 | 0.8 | 2.4 |
| Google Robot (optional, stage 7) | 540 | 3.5 | 10.5 |

Sources: [EV §7.2], [LT §2e]; the totals are this document's arithmetic.

### 9.3 The whole learning track

| Item | Small-GPU hours | Large-GPU hours |
|---|---|---|
| First jobs (section 11) other than the pipeline check | 10 to 30 [LT §2f] | — |
| Pipeline check, both steps (2 × 960 episodes), plus the calibration run | — | 6 to 16 [est: twice the 3 to 8 of LT §2f] |
| About 20 full-suite evaluations across stages 1 to 7 | 21 to 64 | — |
| About 5 milestone runs on the original SimplerEnv | 6 to 18 | — |
| Stage 7 extras (changes and camera; Google Robot optional) | 2 to 26 | — |
| Stage 5 rollouts | 1 to 3 [LT §2f] | — |
| **Total for evaluation** | **about 40 to 140** | **about 6 to 16** |

This is more than the learning-track note's evaluation estimate (about 25 to 70 small-GPU hours [LT §6b]), because the 14 short chains now run at every evaluation [D §5] and a second control-twin seed is evaluated. Evaluation is still not the main cost: training is. If simulator rendering works only on a rented GPU, the whole learning track's evaluation costs roughly $10 to $80 [D §6].

---

## 10. Before the first evaluation: rules that apply to every stage

- The checkpoint tested is the last one, declared before training.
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
| 8 | **Policy and simulator memory test.** A dummy 2.6B model in fp32 with 24 and 48 port environments in one process on a 48 GB card, and the same test with 16-bit weights on an 11 GB card to see whether the small cards can be used for testing at all. | Fixes the batch size and confirms both fit together. |
| 9 | **Stage-1 evaluation,** then the labeller check (section 8.3). | The evaluation runs end to end on our own model. |

---

## 12. What this evaluation cannot tell us

1. **How the model would do on a real robot.** The match between this simulator and the real robot was checked on only 3 weak policies from 2024, and one well-known model worked on the real arm while scoring near zero in the simulator [EV §9]. Our numbers rank our own models in the simulator.
2. **What an idea does when trained in from the start.** Every learning-track result is about adding an idea as a short fine-tune of one parent. π1 trains everything together, which is a different question [D §1].
3. **Whether a difference would survive a different seed.** With one seed, results are "these two trained models differ", and differences under about 10 points are not treated as meaningful [D §1].
4. **The effect of each idea on its own.** The stages are chained: the stage-4 comparison sits on top of the video model, and stage 5 on top of stage 4 [LT §2b].
5. **Compute-matched effects.** Twins are matched by training steps, not by computing time; the video twin does more arithmetic per step [LT §2b].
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
