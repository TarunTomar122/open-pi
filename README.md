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

**Follow along:** the [project page](https://taruntomar122.github.io/open-pi/) has the plan and progress, and the [run page](https://taruntomar122.github.io/open-pi/run.html) shows live training curves.

## The idea

Most robot models start from a vision-language model someone else trained. π1 starts from a language model that has only read text, and teaches it to see using the robot's own actions. We copy that: a text-only Qwen3 model learns to see through a SigLIP 2 vision encoder, and a small action expert turns what it sees into the arm's next eight moves.

![The open-π1 model](docs/assets/architecture.png)

## Two runs

| | Run v1, the pilot | Run v2, the main run |
|---|---|---|
| Language model | Qwen3-1.7B (about 2.5B in all) | Qwen3-4B (about 5.4B in all) |
| Robots | one (WidowX, from BridgeData V2) | seven kinds, with one or two arms (Franka, Google robot, WidowX, SO-100/101, YAM, ALOHA, AgiBot G1) |
| Adds | seeing, acting, predicting video, then reasoning and a value expert (stage 4) | memory of the last five seconds, with video, reasoning and the value expert from the start |
| Data | about 53,000 Bridge clips | about 3,400 hours of robot and human video |
| Compute | about 150 GPU-hours | about 2,500 H100-hours on 8 H100s |
| Status | stage 4 training now | final checks; starts around 27 to 28 December |

**Where v1 is now.** Stage 2a, which teaches the language model to see, is done: it boxes 69% of objects well (2% before) and answers 59% of held-out picture questions (43% before). Stage 2b, which teaches it to move the arm, is training towards 30,000 steps. Stage 3, which adds video prediction, stopped at step 21,200 on 24 December. At 15,000 steps, on the standard SimplerEnv WidowX test (96 episodes), stage 3 succeeded 32% of the time and stage 2b 27%, a gap inside the noise. Stage 3's last test, at 20,000 steps, gave 31.2%, and 37.5% with adaptive decoding.

Stage 4 started on 24 December at 23:43 UTC from stage 3's full checkpoint at step 20,800. It adds reasoning text on Bridge, a value expert, and best-of-N action choice, which we use only if the value expert passes its checks. It runs on 2 H100s and ends at step 30,000, likely around midday on 25 December (about 750 steps an hour). We test it at 22,000, 24,000, 26,000, 28,000 and 30,000 steps. Results will be posted; weights stay private for now. The live numbers for stage 2b are on the [run page](https://taruntomar122.github.io/open-pi/run.html).

## The data

Run v1 trains on [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) (about 53,000 clips of a small arm doing kitchen-toy tasks), about 3.5M image questions, and future video frames. We test in [SimplerEnv](https://github.com/simpler-env/SimplerEnv), a simulator copy of the same robot and table, so no real robot is needed.

Run v2 trains on about 3,400 hours of recordings from seven kinds of robot, among them DROID, Fractal (RT-1), BC-Z, the LeRobot SO-100/101 community sets, MolmoAct, FMB, Stanford Hydra, Taco Play and the two-armed YAM sets (ABC-130k and MolmoAct2), plus human video, robot attempts marked right or wrong for the value expert, 5 to 6 million grounding and spatial questions, our reasoning chains and practice runs from the simulator. Automatic filters drop wrong labels, frozen clips, jumps and dead pauses, and Interlatent's Ivy checks samples of the clips with an open-weights vision model. The [dataset page](https://taruntomar122.github.io/open-pi/dataset.html) lists every set with its licence.

We publish our copy of every set whose licence allows it. Four stay private and are never passed on: SOAR (no data licence stated), EgoDex, EPIC-KITCHENS and AgiBot World (non-commercial only).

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

## Compute

Every GPU-hour and tool here was given to us. Thank you to everyone who backs this.

- **[Barras Industries](https://barrasindustries.com/)** lent us a dedicated 80 GB A100 for two weeks. It trained stage 2b to step 18,800, about twice as fast per example as the university card we had, and it gave us our first real grasps.
- **[Nidus](https://nidus.tech/)** gave us about 500 H100-hours on Modal. It keeps the pilot running while our university cluster is down and helps power the main run.
- **[Momentum](https://www.momentumbots.io/)** gives us 8 H100s on GCP for the main run: full multi-robot Qwen3-4B training with memory, video prediction, reasoning and learning from failures.
- **[Interlatent](https://interlatent.com/)** gives us Ivy, which watches our multi-robot video clips with an open-weights vision model, so we can audit, filter and verify them before the main run learns from them.

Both runs are covered now. Extra H100s would go toward longer training, more ablations or a future 8B run.

Want to help? Email tomartarun2001@gmail.com.

## Built on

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
- For run v2: DROID, RT-1 (Fractal), BC-Z, the LeRobot community sets, MolmoAct, FMB, Stanford Hydra, Taco Play, ArmnetBench, RoboArena, ABC-130k, RoboPoint, Robo2VLM, RefSpatial and GQA. The [dataset page](https://taruntomar122.github.io/open-pi/dataset.html) credits each one with its licence.
- [FAST](https://www.pi.website/research/fast): the action tokenizer whose method we follow.
- The [π1 report](https://www.pi.website/download/pi1.pdf) by Physical Intelligence, which this whole project studies.

## Licence

The code and the notes are released under the [Apache-2.0 licence](LICENSE). The licence of the main run's weights is to be decided, because the model is trained partly on non-commercial data. Each dataset keeps its own licence, listed on the [dataset page](https://taruntomar122.github.io/open-pi/dataset.html). The sample frames in `docs/assets/` come from BridgeData V2 and belong to their authors.
