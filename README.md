<p align="center">
  <a href="https://taruntomar122.github.io/open-pi/"><img src="docs/assets/hero.png" alt="open-π1: building an open version of π1 all by myself" width="100%"></a>
</p>

# open-π1

<a href="https://taruntomar122.github.io/open-pi/"><img src="https://img.shields.io/badge/Project-page-1f6feb" alt="Project page"></a>
<a href="https://huggingface.co/tarat122/open-pi-runs"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-live%20runs-ffcc4d" alt="Hugging Face: live runs"></a>
<a href="https://huggingface.co/tarat122"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-datasets-ffcc4d" alt="Hugging Face: datasets"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey" alt="License: Apache 2.0"></a>

Can one person build an open version of π1? π1 is the robot model Physical Intelligence released in December 2026. It looks at a table, works out the steps of a task and moves a robot arm to do them. They published a [report](https://www.pi.website/download/pi1.pdf) but no code, weights or data, so we are rebuilding it in the open with public data and donated GPUs. Everything we make (code, data, logs and checkpoints) goes public as we go.

"We" means Tarat and Claude, Anthropic's AI model, who build this together. This is not an official project and is not Physical Intelligence's [openpi](https://github.com/Physical-Intelligence/openpi) repository.

**Follow along:** the [project page](https://taruntomar122.github.io/open-pi/) has the plan, and the [run page](https://taruntomar122.github.io/open-pi/run.html) shows the live run, the best score and what comes next.

## Now, next, then

- **Now, getting v2 ready.** Our best pilot (v1) model finishes 37.2% of tries in SimplerEnv, a simulator copy of the robot and its table, with no training in the simulator. After four rounds of practice on the test tasks themselves, at new start positions, it finishes 76.4%, up from 40.3%; that is not a zero-shot score. In the last two rounds we steered the wrist during practice, never at test time. For v2, the 3,000-step dress rehearsal of the 4B model is finished and passed its main checks. The shortcut probe, the last data check, passed on the launch mix with no flags. The main run waits for our final go. While the 4B run waits for its machine, we train a 1.7B version of v2 for our friends' real SO-100 arms. On 29 December we stopped its first run, which used only WidowX data, and started a new one: about 60% SO-100 and SO-101 data and 40% Bridge, with the wrist camera on. It should end around 3 January. The policy is learning, and the new part that predicts the future has just begun to learn, after a fix on 29 December. Next come tests in our new [SO-101 simulator](https://github.com/TarunTomar122/open-pi/tree/v2-preflight/tools/so100_eval), on the same 288 WidowX tries as v1, and on the real arms.
- **Next, the 5.4B generalist (v2).** 750,000 steps on about 3,950 hours of robot and human video from 8 kinds of robot, some with two arms.
- **Then, a release for SO-100 and SO-101 arms.** v2 learns from about 220 hours of their community demos from the start; then we release a base model and a LeRobot kit on Hugging Face for these low-cost arms. A first version of the [kit](https://github.com/TarunTomar122/open-pi/tree/v2-preflight/tools/so100_kit) is written, with speed limits and a slow start, but it has not been tried on a real arm yet.

<details><summary><b>What the pilot taught us</b></summary>

- **Text-only works.** A text-only language model learned to see and act from about 65 hours of real demos.
- **It needs a sharper view.** 64 image pieces per frame miss grasps that need a turned wrist; v2 uses 256, a wrist camera and a short memory.
- **Silent bugs, caught early.** Fake arm motion in the padding, cut-off arm poses, reasoning markers without word vectors of their own, and an early "done" in the reasoning text. All fixed for v2.
- **Practice helps the tasks it covers.** Four rounds of practice on the four test tasks lifted their score from 40.3% to 76.4%. Earlier practice on other objects and tables did not.

</details>

## The idea

Most robot models start from a vision-language model someone else trained. π1 starts from a language model that has only read text, and teaches it to see using the robot's own actions. We copy that: a text-only Qwen3 model learns to see through a SigLIP 2 vision encoder, and a small action expert turns what it sees into the arm's next eight moves.

![The open-π1 main run model](docs/assets/architecture-v2.png)

## Two runs

| | Run v1, the pilot | Run v2, the main run |
|---|---|---|
| Language model | Qwen3-1.7B (about 2.5B in all) | Qwen3-4B (about 5.4B in all) |
| Robots | one (WidowX, from BridgeData V2) | eight kinds, with one or two arms (Franka, Google robot, WidowX, SO-100/101, YAM, ALOHA, AgiBot G1, Galaxea R1 Lite) |
| Adds | seeing, acting, predicting video, then reasoning and a value expert | memory of the last five seconds, with video, reasoning and the value expert from the start |
| Data | about 53,000 Bridge clips | about 3,950 hours of robot and human video |
| Compute | about 150 GPU-hours | about 4,800 to 5,000 H100-hours (about 25 days on 8 H100s, or about 13 on 16) |
| Status | best score 37.2%; fixed rerun, then practice in simulation | code and data checked; 750,000 steps at batch 256; starting soon |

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
- **[Momentum](https://www.momentumbots.io/)** gives us 8 H100s on GCP for the main run: full multi-robot Qwen3-4B training with memory, video prediction, reasoning and learning from failures.
- **[Interlatent](https://interlatent.com/)** gives us Ivy, which watches our multi-robot video clips with an open-weights vision model, so we can audit, filter and verify them before the main run learns from them.

The pilot is covered. The main run is about half covered: Momentum's 8 H100s give about 1,920 H100-hours, Nidus about 350 more, and a sponsor we will name soon has promised about 400. We still need about 2,300 to 2,700 H100-hours (about 12 to 14 days on 8 H100s) to train all 750,000 steps without cutting them short.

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
- [The Wan video compressor](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers): the frozen model that squeezes future frames into the small form the video part predicts.
- [Embodied Chain-of-Thought labels](https://huggingface.co/Embodied-CoT): the subtask labels, object boxes and gripper positions for BridgeData. They are not copied into this repository.
- [open-pi-zero](https://github.com/allenzren/open-pi-zero): a public model trained on BridgeData, whose published score we must reproduce before we trust our own testing.
- For run v2: DROID, RT-1 (Fractal), BC-Z, the LeRobot community sets, MolmoAct, FMB, Stanford Hydra, ArmnetBench, RoboArena, ABC-130k, FineART, AgiBot World, Human-1M, EgoDex, EPIC-KITCHENS, HoloAssist, SOAR, RoboColosseum, Galaxea, HABIT, TRI Raiden, EO-Data, RoboPoint, Robo2VLM, RefSpatial and GQA. The [dataset page](https://taruntomar122.github.io/open-pi/dataset.html) credits each one with its licence.
- [FAST](https://www.pi.website/research/fast): the action tokenizer whose method we follow.
- The [π1 report](https://www.pi.website/download/pi1.pdf) by Physical Intelligence, which this whole project studies.

</details>

## Licence

The code and the notes are released under the [Apache-2.0 licence](LICENSE). The licence of the main run's weights is to be decided, because the model is trained partly on non-commercial data. Each dataset keeps its own licence, listed on the [dataset page](https://taruntomar122.github.io/open-pi/dataset.html). The sample frames in `docs/assets/` come from BridgeData V2 and belong to their authors.
