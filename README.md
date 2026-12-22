<p align="center">
  <a href="https://taruntomar122.github.io/open-pi/"><img src="docs/assets/hero.png" alt="open-π1: can I build a small version of π1 all by myself?" width="100%"></a>
</p>

# open-π1

<a href="https://taruntomar122.github.io/open-pi/"><img src="https://img.shields.io/badge/Project-page-1f6feb" alt="Project page"></a>
<a href="https://huggingface.co/tarat122/open-pi-runs"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-live%20runs-ffcc4d" alt="Hugging Face: live runs"></a>
<a href="https://huggingface.co/tarat122"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-datasets-ffcc4d" alt="Hugging Face: datasets"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey" alt="License: Apache 2.0"></a>

Can I build a small version of π1 all by myself? π1 is the robot model that Physical Intelligence released in December 2026, and we want to find out how much of its recipe one person can rebuild with public data and a shared cluster. This project runs as a one-person open robotics lab and builds in public. The aim is high: the base model should score as well as we can make it, and each later stage builds one idea from the recipe on top of it, tests it, and explains it in a plain-words note.

In this repository, “we” means Tarat and Claude, Anthropic's AI model, who build this project together.

**Changed on 20 December 2026:** the base model is now a text-only language model (Qwen3-1.7B-Base) that learns to see through a pretrained SigLIP 2 vision encoder and to act through an action expert, about 2.5 billion parameters in all. The stages are renumbered, and each stage now trains one model, with control runs left for later.

This is an unofficial project. It is not affiliated with Physical Intelligence, and it is not their own [openpi](https://github.com/Physical-Intelligence/openpi) repository, which holds the models they have released. They have not released weights, code or data for π1, so everything here is built from their public [technical report](https://www.pi.website/download/pi1.pdf) and [blog post](https://www.pi.website/blog/pi1). Where the report does not say how something was done, we make a choice and write it down, saying whether it came from a source, was copied from a different model, or is our own.

**Where we are:** the data for run v1 is ready and backed up on Hugging Face, the stage-1 toy is done, and the stage-2 training code is tested. Run v1 (stage 2a, then 2b, then 2b with video) runs on a dedicated 80 GB GPU that [Barras Industries](https://barrasindustries.com/) is lending us for two weeks, and every run is published live on [Hugging Face](https://huggingface.co/tarat122/open-pi-runs). Meanwhile we write our own reasoning dataset and prepare the multi-robot data for run v2. The [project page](https://taruntomar122.github.io/open-pi/) shows progress and the current training run.

## The model in one picture

![Diagram of the full open-π1 model: the camera image goes through the SigLIP 2 vision encoder and a projector into the Qwen3-1.7B-Base language model with the instruction and arm state. The language model reasons before it acts (a plan, the next subtask and the next motion) and, in training, writes FAST action tokens; a training-only action head on the vision encoder also predicts the moves. Behind a stop-gradient wall, the action expert reads every layer of the language model and outputs the next eight moves; in training it also predicts future frames as video latents. A training-only value expert reads the language model through the same wall and learns how good each moment and each action is, so the action expert can act at a requested quality level.](docs/assets/architecture.png)

There are four main parts. The **vision encoder** turns the camera image into numbers, and a small **projector** turns those into 64 tokens that the **language model** can read next to the instruction and the robot's hand position. Later, the language model also writes a short note to itself about the next subtask. The **action expert** reads the language model's internal state and turns it into the next few small moves of the arm. During training it can also be asked to predict what the camera will see one and two seconds ahead, which is meant to teach it how the world responds to its actions. Finally, a **value model** estimates how good each recorded action was, and that score is given to the action expert as a rank during training. When the robot runs, we ask for a highly ranked action.

The language model is Qwen3-1.7B-Base, which has only ever read text. It learns to read images during our training, as π1's language model did. The vision encoder is SigLIP 2, already trained to match pictures with captions, and we fine-tune it together with the robot actions. The whole model is about 2.5 billion parameters. The reasons for these choices are in [docs/decisions.md](docs/decisions.md).

The action expert and the value model can read the language model's internal state but are not allowed to change it. This rule is called knowledge insulation. The language model still learns about motion, through a small extra output that predicts rough versions of the actions written as text-like symbols.

Our version differs from π1 in a few places, mostly because of size. π1 trained its vision encoder from scratch with robot actions as one of its goals; ours starts from a pretrained encoder and is fine-tuned with the actions. π1 sees several cameras and the last five seconds; ours sees one camera and the current frame. π1 feeds the rank into the language model; ours adds it to the action expert, because under knowledge insulation the language model would barely learn from it. π1 writes thoughts at two speeds; ours writes only the next subtask.

A longer walk through the π1 design is in [notes/00-the-big-picture.md](notes/00-the-big-picture.md).

## What it learns from

The model learns from real recordings, not simulated ones. [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) is a public set of about 53,000 short clips of a small robot arm doing kitchen-toy tasks. Each clip has the camera video, the arm's movements and, for most clips, an instruction a person wrote. In stage 2 the language model also learns to read images from about 1 million image-and-text examples: first on their own, then mixed into robot training. About half of them ask where something is in the picture, many on our own robot frames.

![Four clips from the training data playing side by side](docs/assets/bridge-clips.gif)

![Eight sample frames from the training data, each with its written instruction](docs/assets/bridge-samples.jpg)

The model is then tested in a simulator that rebuilds the same robot and the same kind of table, so no real robot is needed. None of the data is stored in this repository apart from the few sample frames above. The details are in [docs/data.md](docs/data.md).

Everything we prepare is on Hugging Face, so anyone can reuse it:

| On Hugging Face | What it holds |
|---|---|
| [open-pi-runs](https://huggingface.co/tarat122/open-pi-runs) | every training run as it trains: checkpoints, logs, gate and simulator results |
| [open-pi-bridge-frames](https://huggingface.co/datasets/tarat122/open-pi-bridge-frames) | BridgeData V2 packed for training: 256 × 256 frames, actions and instructions |
| [open-pi-bridge-grounding](https://huggingface.co/datasets/tarat122/open-pi-bridge-grounding) | questions and answers on Bridge frames: boxes, points, traces and objects |
| [open-pi-robot-scenes](https://huggingface.co/datasets/tarat122/open-pi-robot-scenes) | spatial questions on other robots' scenes |
| [open-pi-bridge-latents](https://huggingface.co/datasets/tarat122/open-pi-bridge-latents) | Wan 2.1 video latents of every Bridge training frame, the video-prediction targets |
| [open-pi-fast](https://huggingface.co/datasets/tarat122/open-pi-fast) · [open-pi-fast-codes](https://huggingface.co/datasets/tarat122/open-pi-fast-codes) | the FAST action tokenizer fit on Bridge, and the codes of every action chunk |
| [open-pi-bridge-sessions](https://huggingface.co/datasets/tarat122/open-pi-bridge-sessions) | Bridge clips joined back into the longer sessions they were recorded in |
| [open-pi-join](https://huggingface.co/datasets/tarat122/open-pi-join) · [raw data](https://huggingface.co/datasets/tarat122/open-pi-raw-bridge-data) · [raw videos](https://huggingface.co/datasets/tarat122/open-pi-raw-bridge-videos) | how Bridge episodes match their ECoT labels, and the raw downloads |

## The stages

![The stages of open-π1](docs/assets/stages.png)

Stage 2 trains one **base model**, for as long as it keeps improving. Every later idea is added to it as a fine-tune, which is a shorter extra round of training, and the new checkpoint is compared with the previous one. Each stage ends with a note, code that runs, a picture and a number.

| Stage | What gets built | The idea it teaches | Note | Status |
|---|---|---|---|---|
| 0 | Set the table: the data, both simulators, a demonstration replayed in the simulator, a check that a public model's published score can be reproduced, and a memory and speed pilot | What robot data looks like, and how a policy is tested without a robot | not written yet | under way |
| 1 | Turning noise into motion: a two-dimensional toy, then a tiny policy trained on real robot data | Flow matching, the way these models turn noise into motion | not written yet | toy done, tiny policy next |
| 2 | The base model: a text-only language model learns to see and act | How a vision-language-action model is put together, and how a language model learns to see | not written yet | not started |
| 3 | Imagining the future: predicting future video, added as a fine-tune | World models, and whether imagining the future changes the actions | not written yet | not started |
| 4 | Saying what you are about to do: the model writes its next subtask before acting | Reasoning before acting | not written yet | not started |
| 5 | Learning from good and bad attempts: practice runs, a value model, and a policy told how good each action was | Learning from experience | not written yet | not started |
| 6 | The honest scorecard: every checkpoint of the chain on the full test | How to evaluate honestly and write it up | not written yet | not started |

The details of each stage, the budget and the risks are in [PLAN.md](PLAN.md).

## Results

Nothing yet. Every model is measured on the same fixed test, which is described in [PLAN.md](PLAN.md) and [docs/evaluation.md](docs/evaluation.md). The four standard tasks are run in the original simulator, so they can be placed next to published numbers. Everything else is run in a newer copy of the same simulator, and the two are never mixed in one column.

| Model | What was added | Standard tasks, original simulator | Standard tasks, newer simulator | Chained tasks (finished, and share of goals done) | Extra tasks |
|---|---|---|---|---|---|
| | | | | | |

## How to read this repository

- [notes/](notes/) holds the learning material. Start with [00-the-big-picture.md](notes/00-the-big-picture.md). The notes are meant to be read without the code.
- [PLAN.md](PLAN.md) holds the stage plan, the budget, the risks, the list of things the report does not say with our choices, and the open choices.
- [docs/decisions.md](docs/decisions.md) records the choices made after the research. Where another file disagrees with it, the decisions file is right.
- [docs/architecture.md](docs/architecture.md) describes the model in detail: its parts, their sizes and how they connect.
- [docs/data.md](docs/data.md) describes the data: what is downloaded, how it is stored and split, and how the thinking labels are joined to the recordings.
- [docs/evaluation.md](docs/evaluation.md) describes the fixed test: the tasks, the settings, the practice and test split, and the statistics.
- [docs/assets/](docs/assets/) holds the pictures. The pages they are drawn from are in [docs/assets/src/](docs/assets/src/), with two scripts that turn them into images and looping clips.
- [stages/](stages/) holds the code, one folder per stage, added as each stage starts.

## Rules we follow

1. **One idea per stage.** Each stage adds one idea and is compared with the previous stage's checkpoint. A before-and-after comparison like this cannot show what caused a change, so the notes do not claim it. Matched control runs (ablations) come later, once the models work.
2. **The same fixed test for every model.** The settings are fixed before testing, and no training decision, including which checkpoint to keep, is made from test scores.
3. **Every guess is written down,** with where it came from, in [PLAN.md](PLAN.md) and [docs/decisions.md](docs/decisions.md).
4. **Failures are reported.** An idea that makes no difference in a small model is still a finding, and every note says what its result cannot show.
5. **Practice tasks and test tasks are kept apart.** Settings are tuned and practice runs are collected only on separate practice tasks, layouts and objects, so the model cannot learn the test.
6. **Every episode's result is published,** not just the averages, so anyone can check our numbers.

## What this is not

This will not match π1. Their model has 8 billion parameters and was trained on a very large mix of internet data, human video and real robot data from many robots, and it was tested on real robots. Ours has about 2.5 billion parameters, is trained on one public dataset from one small robot arm and a small image-text mix, and is tested in a simulator.

It is also not a test of π1's recipe as π1 ran it. π1 trained all its ideas together from the start. We add each idea after the base model is trained, and for now each result is a single training run compared with the checkpoint before it. So our results can say "this checkpoint scores this much and the previous one scored that much". They cannot say "this idea helps" until the ablations are run.

## Compute

Thank you to the people who lend us GPUs.

- **[Barras Industries](https://barrasindustries.com/)** (22 Dec 2026): lent us a dedicated 80 GB A100 for two weeks. It trains stage 2b about twice as fast per example as the university card we had, and it gave us our first real grasps. Thank you!
- **[Nidus](https://nidus.tech/)** (22 Dec 2026): gave us $2,000 in Modal H100 credits, about 500 H100-hours, for one H100 or several at once. It keeps stage 3 running through our cluster's downtime and helps power the v2 scale-up. Thank you!

## Built on

This project depends on open work by others. Thank you to everyone who released it.

- [BridgeData V2](https://rail-berkeley.github.io/bridgedata/): the real robot recordings we train on, used through a copy prepared for LeRobot.
- [SimplerEnv](https://github.com/simpler-env/SimplerEnv): the simulator that rebuilds the BridgeData robot and table, used for the four standard test tasks.
- [ManiSkill](https://github.com/haosulab/ManiSkill): the faster simulator copy of the same robot (version 3.0.1), used for every other test and for practice runs.
- [LADDER SimplerEnv-Long](https://huggingface.co/INSAIT-Institute/LADDER-SimplerEnv-Long): the chained tasks in our test.
- [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base): the text-only language model at the centre of the model.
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
