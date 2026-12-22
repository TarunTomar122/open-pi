<p align="center">
  <a href="https://taruntomar122.github.io/open-pi/"><img src="docs/assets/hero.png" alt="open-π1: can I build a small version of π1 all by myself?" width="100%"></a>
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

| | Run v1, the pilot | Run v2, full π1 |
|---|---|---|
| Language model | Qwen3-1.7B (about 2.5B in all) | Qwen3-4B |
| Robots | one (WidowX, from BridgeData V2) | four (WidowX, Google robot, Franka, SO-100) |
| Adds | seeing, acting, predicting video | memory, a reasoning chain, a value expert |
| Status | training now | data being prepared |
| Compute | covered | covered once promised GPUs arrive |

**Where v1 is now.** Stage 2a, which teaches the language model to see, is done: it boxes 69% of objects well (2% before) and answers 59% of held-out picture questions (43% before). Stage 2b, which teaches it to move the arm, and stage 3, which adds video prediction, are training side by side. No simulator scores yet. The day-by-day list is on the [progress page](https://taruntomar122.github.io/open-pi/progress.html).

## The data

Run v1 trains on [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) (about 53,000 clips of a small arm doing kitchen-toy tasks), about 3.5M image questions, and future video frames. Run v2 keeps all of that and adds SOAR, Fractal, DROID, LeRobot SO-100 clips, our own reasoning chains and practice runs from the simulator. We test in [SimplerEnv](https://github.com/simpler-env/SimplerEnv), a simulator copy of the same robot and table, so no real robot is needed.

![Four clips from the training data](docs/assets/bridge-clips.gif)

Everything we prepare is on [Hugging Face](https://huggingface.co/tarat122):

- [open-pi-runs](https://huggingface.co/tarat122/open-pi-runs): every checkpoint and training log
- [open-pi-bridge-reasoning](https://huggingface.co/datasets/tarat122/open-pi-bridge-reasoning): 14,264 reasoning chains in π1's format
- [open-pi-bridge-grounding](https://huggingface.co/datasets/tarat122/open-pi-bridge-grounding): 2M box, point and path questions on Bridge frames
- [open-pi-robot-scenes](https://huggingface.co/datasets/tarat122/open-pi-robot-scenes): the same questions on other robots and rooms
- [open-pi-bridge-latents](https://huggingface.co/datasets/tarat122/open-pi-bridge-latents): all 1.19M Bridge frames as Wan 2.1 video latents
- [open-pi-bridge-sessions](https://huggingface.co/datasets/tarat122/open-pi-bridge-sessions): Bridge clips joined back into long sessions
- [open-pi-bridge-frames](https://huggingface.co/datasets/tarat122/open-pi-bridge-frames) and [open-pi-fast](https://huggingface.co/datasets/tarat122/open-pi-fast): Bridge packed for training, and our action tokenizer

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

Thank you to the people who lend us GPUs.

- **[Barras Industries](https://barrasindustries.com/)** lent us a dedicated 80 GB A100 for two weeks. It trains stage 2b about twice as fast per example as the university card we had, and it gave us our first real grasps.
- **[Nidus](https://nidus.tech/)** gave us $2,000 in Modal H100 credits, about 500 H100-hours. It keeps stage 3 running through our cluster's downtime and helps power v2.
- **[Momentum](https://www.momentumbots.io/)** is backing our upcoming 8x H100 Run v2 on GCP, unlocking full multi-robot Qwen3-4B training with visual memory, video prediction, reasoning, and real-failure RL. Thank you!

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

## Licence

The code and the notes are released under the [Apache-2.0 licence](LICENSE). The sample frames in `docs/assets/` come from BridgeData V2 and belong to its authors.
