<p align="center">
  <a href="https://taruntomar122.github.io/open-pi/"><img src="docs/assets/hero.png" alt="open-π1: building an open version of π1 all by myself" width="100%"></a>
</p>

# open-π1

<a href="https://taruntomar122.github.io/open-pi/"><img src="https://img.shields.io/badge/Project-page-1f6feb" alt="Project page"></a>
<a href="https://huggingface.co/tarat122/open-pi-runs"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-live%20runs-ffcc4d" alt="Hugging Face: live runs"></a>
<a href="https://huggingface.co/tarat122"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-datasets-ffcc4d" alt="Hugging Face: datasets"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey" alt="License: Apache 2.0"></a>

**Can one person build an open version of π1? We are finding out in public: a text-only Qwen3-4B learns to see through SigLIP 2, a flow-matching action expert moves the arm, and the model looks ahead by predicting V-JEPA 2.1 features in one pass.**

π1 is the robot model Physical Intelligence released in December 2026. It looks at a table, works out the steps of a task and moves a robot arm to do them. They published a [report](https://www.pi.website/download/pi1.pdf) but no code, weights or data, so we are rebuilding it in the open with public data and donated GPUs. We never start from a ready-made vision-language model, and no video is generated. Everything we make (code, data, logs and checkpoints) goes public as we go.

"We" means Tarat and Claude, Anthropic's AI model, who build this together. This is not an official project and is not Physical Intelligence's [openpi](https://github.com/Physical-Intelligence/openpi) repository.

Go deeper: the [project page](https://taruntomar122.github.io/open-pi/index.html) has the plan and the model diagram, the [V-JEPA note](https://taruntomar122.github.io/open-pi/jepa.html) has the architecture and our 1-to-1 test, the [run page](https://taruntomar122.github.io/open-pi/run.html) has our three pilot runs, and the [dataset page](https://taruntomar122.github.io/open-pi/dataset.html) lists every dataset.

---

## Headline results

| What we tested | Result | How sure we are |
|---|---|---|
| Predicting V-JEPA 2 features, [1-to-1 against the pilot](https://taruntomar122.github.io/open-pi/jepa.html) | **42.4% against 37.2%** at the end (EMA weights), after +10.4 points at step 10,000 | The early lead is clear, the final gap is within noise. One run each |
| V-JEPA 2.1 as the target, in place of V-JEPA 2 | pixel noise moves the target by **0.9%** of what real motion does, down from 40.6% | Measured on the encoders alone. Action loss was level in a short 1.7B test |
| Fine-tuning the 1.7B v2 model on a new SO-101 arm (8 demos, 15 minutes, one GPU) | match with held-out demos **0.53 to 0.84** | 8 of 8 arms improved, on recordings. No real arm has tried it yet |
| Pilot after four rounds of practice on the test tasks | **76.4%**, up from 40.3% | It practised these tasks from other start positions, so this is not a zero-shot score |
| Pilot (2.5B), zero-shot in SimplerEnv | **37.2%** (107 of 288 tries) | 95% range 30% to 44% |

SimplerEnv is a simulator copy of the WidowX robot and its table. Scores are the share of 288 tries finished. The 4B main model is not trained yet.

## What we need

**The main run still needs about 2 to 4 days on 8 H100s.**

| Main run | Days on 8 H100s |
|---|---|
| Confirmed | 11 |
| Promised | 2 |
| **Still needed** | **2 to 4** |
| Whole run, our estimate | about 14.6 to 15.9 (about 2,800 to 3,100 H100-hours) |

- **Even 1 day on 8 H100s helps directly.** The run can stop and carry on from its last checkpoint on another machine with 8 GPUs.
- **4 H100s help too,** with our tests and smaller runs.
- **The total is timed.** We timed the 4B model with the final code and our speed-ups on 1 January. Checks and saves add a little time.

Want to help? See [Compute](#compute) below.

## Where we are

- **Now:** the design of the 4B main run (v2) is final, and its 3,000-step rehearsal passed with our older video design. A 400-step launch drill comes next. Meanwhile, a 1.7B version trains on SO-100 and Bridge data for our friends' real SO-100 arms, until around 1 January.
- **Next:** the main run, 750,000 steps on 8 kinds of robot and human video.
- **Then:** a base model and a LeRobot [kit](https://github.com/TarunTomar122/open-pi/tree/v2-preflight/tools/so100_kit) for SO-100 and SO-101 arms. A first version of the kit is written, but no real arm has tried it yet.

<details><summary><b>What the pilot taught us</b></summary>

- **Text-only works.** A text-only language model learned to see and act from about 65 hours of real demos.
- **It needs a sharper view.** 64 image pieces per frame miss grasps that need a turned wrist; v2 uses 256, a wrist camera and a short memory.
- **Silent bugs, caught early.** Fake arm motion in the padding, cut-off arm poses, reasoning markers without word vectors of their own, and an early "done" in the reasoning text. All fixed for v2.
- **Practice helps the tasks it covers.** Four rounds of practice on the four test tasks lifted their score from 40.3% to 76.4%. Earlier practice on other objects and tables did not.

</details>

---

## How it works

Most robot models start from a vision-language model someone else trained. π1 starts from a language model that has only read text, and teaches it to see using the robot's own actions. We copy that: a text-only Qwen3 model learns to see through a SigLIP 2 vision encoder, and a small action expert turns what it sees into the arm's next eight moves.

We never use a ready-made vision-language model. The language model starts text-only in both runs.

[![The open-π1 main run model: cameras go through SigLIP 2 into a text-only Qwen3-4B, an action expert reads every layer and predicts the next 8 moves, and V-JEPA 2.1 gives the future targets in training only](docs/assets/open-pi1-v2-arch.svg)](docs/assets/open-pi1-v2-arch.svg)

## What is new in v2

π1 predicts video. v2 predicts the features of V-JEPA 2.1 instead, a frozen vision model from Meta. **The 4B model has not been trained with this design yet**; the numbers come from the encoder alone or from our 1.7B model.

| Part | What it does | Evidence so far |
|---|---|---|
| **64 future rows** in the action expert<br>`--jepa-future 1 --jepa-look 1` | Predict, in one pass, how each part of the picture will change in 0.8 and 1.6 seconds. The actions read them | The 1-to-1 test above, with V-JEPA 2 |
| **V-JEPA 2.1** at 256 pixels as the target<br>`--jepa-side 256` | Replaces V-JEPA 2 | Pixel noise moves the target by 0.9% of what real motion does, down from 40.6%. Action error level |
| **Joint target**<br>`--jepa-joint 0.5` | Also predicts now and later encoded together | Runs cleanly, gain not measured |
| **64 LM future queries**, training only<br>`--jepa-lm-queries 0.1` | Train Qwen3 and SigLIP 2 on the same targets | Runs cleanly, gain not measured |
| **Reasoning loss per plan**<br>`--reason-denom 390` | Averages the loss over each plan | Gradient spikes fell from 23 to 3 in 4,000 steps |
| **SO-100 data**<br>`--so100-mirror 0.5 --so100-owner-power 0.5 --so100-cam-drop 0.2` | Mirrors half the samples, balances owners, sometimes hides the main camera | Code tested, no full run yet |

V-JEPA 2.1 never runs on the robot, and nothing is turned back into pictures. The 64 rows do run there, and add a little work.

The final code is on the [`v2-preflight`](https://github.com/TarunTomar122/open-pi/tree/v2-preflight) branch, with the fine-tune script [`tools/so100_kit/finetune.py`](https://github.com/TarunTomar122/open-pi/blob/v2-preflight/tools/so100_kit/finetune.py).

---

## Two runs

| | Run v1, the pilot | Run v2, the main run |
|---|---|---|
| Language model | Qwen3-1.7B (about 2.5B in all) | Qwen3-4B (about 5.4B in all) |
| Robots | one (WidowX, from BridgeData V2) | eight kinds, with one or two arms (Franka, Google robot, WidowX, SO-100/101, YAM, ALOHA, AgiBot G1, Galaxea R1 Lite) |
| Adds | seeing, acting, predicting video, then reasoning and a value expert | memory of the last five seconds, with future prediction (V-JEPA 2.1 features instead of video), reasoning and the value expert from the start |
| Data | about 53,000 Bridge clips | about 3,950 hours of robot and human video |
| Compute | about 150 GPU-hours | about 3,500 to 3,700 H100-hours (about 18 to 19 days on 8 H100s, our estimate) |
| Status | best score 37.2%; fixed rerun, then practice in simulation | design final, not trained yet; 750,000 steps at batch 256; a 400-step launch drill comes first |

## The data

Run v1 trains on [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) (about 53,000 clips of a small arm doing kitchen-toy tasks), about 3.5M image questions, and future video frames. We test in [SimplerEnv](https://github.com/simpler-env/SimplerEnv), so no real robot is needed.

Run v2 mixes eight kinds of robot, about 810 hours of human video and robot attempts marked right or wrong, with no robot as the main one. The cool-down is the last 12% of the steps, while the learning rate falls. Hours are what we train on, after our filters.

| Group | Hours | Main mix | Cool-down |
|---|---:|---:|---:|
| Franka | 414 | 20.09% | 24.5% |
| Google robot | 448 | 12.79% | 15.6% |
| WidowX | 70 | 6.14% | 7.5% |
| SO-100 and SO-101 | 157 | 10.96% | 13.4% |
| Two arms | 1,943 | 25.02% | 30.5% |
| Human video | 812 | 15% | 4.5% |
| Judge data, right and wrong attempts | 107 | 10% | 4% |

**BC-Z leaves the mix at launch.** In 41% of its episodes where the jaws move, the stored gripper command stays "open" while the jaws close or hold something. A model that copies it would learn the wrong command. Its 2.51% goes to the other robot demonstrations, and up to about 150 hours leave the mix. The table shows the mix before this change.

Every set keeps its own licence. The [dataset page](https://taruntomar122.github.io/open-pi/dataset.html) lists each one with its licence and says which stay private.

![Four clips from the training data](docs/assets/bridge-clips.gif)

Everything we prepare is on [Hugging Face](https://huggingface.co/tarat122):

- [open-pi-runs](https://huggingface.co/tarat122/open-pi-runs): every checkpoint and training log
- [open-pi-bridge-reasoning](https://huggingface.co/datasets/tarat122/open-pi-bridge-reasoning): 14,264 reasoning chains in π1's format
- [open-pi-bridge-grounding](https://huggingface.co/datasets/tarat122/open-pi-bridge-grounding): 2M box, point and path questions on Bridge frames
- [open-pi-robot-scenes](https://huggingface.co/datasets/tarat122/open-pi-robot-scenes): the same questions on other robots and rooms
- [open-pi-bridge-latents](https://huggingface.co/datasets/tarat122/open-pi-bridge-latents): all 1.19M Bridge frames as Wan 2.1 video latents
- [open-pi-bridge-sessions](https://huggingface.co/datasets/tarat122/open-pi-bridge-sessions): Bridge clips joined back into about 3,100 long sessions
- [open-pi-bridge-frames](https://huggingface.co/datasets/tarat122/open-pi-bridge-frames) and [open-pi-fast](https://huggingface.co/datasets/tarat122/open-pi-fast): Bridge packed for training, and our action tokenizer
- [open-pi-raw-bridge-data](https://huggingface.co/datasets/tarat122/open-pi-raw-bridge-data): the Bridge copy we started from

---

## How we keep it honest

- Every model gets the same fixed test, and test scores never pick a checkpoint.
- Every guess about what the report leaves out is written down with where it came from.
- Failures get reported, and every episode's result is published, not just the averages.
- This will not match π1. Theirs is bigger and trained on far more robots, and it was tested on real hardware. We test in a simulator.

## Read more

- [notes/](notes/): plain-words notes, starting with [the big picture](notes/00-the-big-picture.md)
- [PLAN.md](PLAN.md): the stage plan, budget and risks
- [docs/decisions.md](docs/decisions.md): every choice we made and why (this file wins when others disagree)
- [docs/architecture.md](docs/architecture.md), [docs/data.md](docs/data.md), [docs/evaluation.md](docs/evaluation.md): the model, the data and the test in detail
- [stages/](stages/): the code, one folder per stage

## Compute

Every GPU-hour and tool here was given to us. Thank you to everyone who backs this.

- **[Barras Industries](https://barrasindustries.com/)** lent us a dedicated 80 GB A100 for two weeks. It trained stage 2b to step 18,800, about twice as fast per example as the university card we had, and it gave us our first real grasps.
- **[Nidus](https://nidus.tech/)** gave us about 500 H100-hours on Modal. It keeps the pilot running while our university cluster is down and helps power the main run.
- **[Momentum](https://www.momentumbots.io/)** gives us 8 H100s on GCP for the main run: full multi-robot Qwen3-4B training with memory, future prediction, reasoning and learning from failures.
- **[Luce Robotics](https://luce-robotics.com/)** gives us 8 H100 compute credits, about 4 days on 8 H100s for the main run.
- **[Interlatent](https://interlatent.com/)** gives us Ivy, which watches our multi-robot video clips with an open-weights vision model, so we can audit, filter and verify them before the main run learns from them.

The pilot is covered. The main run still needs about 2 to 4 days on 8 H100s, as [What we need](#what-we-need) shows. A machine with 4 H100s helps too.

Want to help? Email tomartarun2001@gmail.com.

<details>
<summary><b>Built on (credits and datasets)</b></summary>

This project depends on open work by others. Thank you to everyone who released it.

- [BridgeData V2](https://rail-berkeley.github.io/bridgedata/): the real robot recordings we train on, used through a copy prepared for LeRobot.
- [SimplerEnv](https://github.com/simpler-env/SimplerEnv): the simulator that rebuilds the BridgeData robot and table, used for the four standard test tasks.
- [ManiSkill](https://github.com/haosulab/ManiSkill): the faster simulator copy of the same robot (version 3.0.1), used for every other test and for practice runs.
- [LADDER SimplerEnv-Long](https://huggingface.co/INSAIT-Institute/LADDER-SimplerEnv-Long): the chained tasks in our test.
- [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) and [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base): the text-only language models at the centre of run v1 and run v2.
- [SigLIP 2](https://huggingface.co/google/siglip2-large-patch16-256): the pretrained vision encoder.
- [SimVLA 2.0](https://github.com/LUOyk1999/SimVLA2): a public Bridge recipe whose vision-encoder learning rate and frozen start we copy.
- [The Cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron): the VQAv2, Localized Narratives, A-OKVQA, Visual7W, VSR and CLEVR examples in our image-text mix.
- [Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/) and [SAT](https://huggingface.co/datasets/array/SAT): boxes and points on photos, and spatial questions, in our image-text mix.
- [starVLA](https://github.com/starVLA/starVLA): a public recipe that trains a flow-matching action head on this data, whose data loader and simulator client our code follows.
- [arXiv 2610.19825](https://arxiv.org/abs/2610.19825): the published model whose action-expert layout we copy.
- [LeRobot](https://github.com/huggingface/lerobot): the dataset format, and a reference implementation of knowledge insulation that we check ours against.
- [The Wan video compressor](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers): the frozen model that squeezes future frames into the small form the video part predicts, in run v1.
- [V-JEPA 2 and 2.1](https://github.com/facebookresearch/vjepa2): the frozen vision models from Meta whose features run v2 learns to predict.
- [Embodied Chain-of-Thought labels](https://huggingface.co/Embodied-CoT): the subtask labels, object boxes and gripper positions for BridgeData. They are not copied into this repository.
- [open-pi-zero](https://github.com/allenzren/open-pi-zero): a public model trained on BridgeData, whose published score we must reproduce before we trust our own testing.
- For run v2: DROID, RT-1 (Fractal), BC-Z, the LeRobot community sets, MolmoAct, FMB, Stanford Hydra, ArmnetBench, RoboArena, ABC-130k, FineART, AgiBot World, Human-1M, EgoDex, EPIC-KITCHENS, HoloAssist, SOAR, RoboColosseum, Galaxea, HABIT, TRI Raiden, EO-Data, RoboPoint, Robo2VLM, RefSpatial and GQA. The [dataset page](https://taruntomar122.github.io/open-pi/dataset.html) credits each one with its licence.
- [FAST](https://www.pi.website/research/fast): the action tokenizer whose method we follow.
- The [π1 report](https://www.pi.website/download/pi1.pdf) by Physical Intelligence, which this whole project studies.

</details>

## Licence

The code and the notes are released under the [Apache-2.0 licence](LICENSE). The licence of the main run's weights is to be decided, because the model is trained partly on non-commercial data. Each dataset keeps its own licence, listed on the [dataset page](https://taruntomar122.github.io/open-pi/dataset.html). The sample frames in `docs/assets/` come from BridgeData V2 and belong to their authors.
