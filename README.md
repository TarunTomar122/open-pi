<p align="center">
  <a href="https://taruntomar122.github.io/open-pi/"><img src="docs/assets/hero.png" alt="open-π: rebuilding the π1 robot recipe, small and in the open" width="100%"></a>
</p>

# open-π

This is a small, unofficial rebuild of the recipe behind π1, the robot model that Physical Intelligence released in December 2026. It is a learning project, built in public. Each idea in the recipe is built in a small version, tested, and explained in a plain-words note.

It is not affiliated with Physical Intelligence, and it is not their own [openpi](https://github.com/Physical-Intelligence/openpi) repository, which holds the models they have released. They have not released weights, code or data for π1, so everything here is built from their public [technical report](https://www.pi.website/download/pi1.pdf) and [blog post](https://www.pi.website/blog/pi1). Where the report does not say how something was done, we make a choice and write it down, saying whether it came from a source, was copied from a different model, or is our own.

**Where we are:** day 0. Planning finished on 20 December 2026. Nothing has been trained yet, so every number in this repository is an estimate. The next job is stage 0, getting the data and the simulator working. The [project page](https://taruntomar122.github.io/open-pi/) is kept up to date with progress.

## The model in one picture

![How open-π is put together: camera image, instruction and hand position go into the eyes and the brain; the hands and the judge read the brain through a one-way wall](docs/assets/architecture.png)

There are three networks. The language model, the "brain", looks at the camera image, reads the instruction and the robot's hand position, and writes a short note to itself about the next subtask. The action and video network, the "hands", reads the brain's internal state and turns it into the next eight small moves of the arm. During training it also has to predict what the camera will see one and two seconds ahead, which is meant to teach it how the world responds to its actions. The scoring network, the "judge", estimates how good each recorded action was, and that score is given to the hands as a rank during training. When the robot runs, we ask for a highly ranked action.

The brain is Qwen3-VL-2B, a ready-made model from the same family π1 started from, and the whole model is about 2.6 billion parameters. The first plan used a brain a fifth of that size. It was changed on 20 December 2026 because nothing published shows a model that small doing well on our test. The reasons and the cost are in [docs/decisions.md](docs/decisions.md).

The two side networks can read the brain's internal state but are not allowed to change it. This rule is called knowledge insulation. The brain still learns about motion, through a small extra output that predicts rough versions of the actions written as text-like symbols.

Our version differs from π1 in a few places, mostly because of size. π1 trained its image encoder from scratch with robot actions as one of its goals; ours is ready-made, and stage 6 only tests the idea on a copy. π1 sees several cameras and the last five seconds; ours sees one camera and the current frame. π1 feeds the rank into the brain; ours adds it to the hands, because under knowledge insulation the brain would barely learn from it. π1 writes thoughts at two speeds; ours writes only the next subtask.

A longer walk through the π1 design is in [notes/00-the-big-picture.md](notes/00-the-big-picture.md).

## What it learns from

The model learns from real recordings, not simulated ones. [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) is a public set of about 53,000 short clips of a small robot arm doing kitchen-toy tasks. Each clip has the camera video, the arm's movements and, for most clips, an instruction a person wrote.

![Four clips from the training data playing side by side](docs/assets/bridge-clips.gif)

![Eight sample frames from the training data, each with its written instruction](docs/assets/bridge-samples.jpg)

The model is then tested in a simulator that rebuilds the same robot and the same kind of table, so no real robot is needed. None of the data is stored in this repository apart from the few sample frames above. The details are in [docs/data.md](docs/data.md).

## The stages

![The eight stages of open-π](docs/assets/stages.png)

Stage 2 trains one **parent** model. Every later idea is added to it as a short fine-tune, which is a short extra round of training, next to a **twin** fine-tune that is identical except that it leaves the idea out. Each stage ends with a note, code that runs, a picture and a number.

| Stage | What gets built | The idea it teaches | Note | Status |
|---|---|---|---|---|
| 0 | The data, both simulators, a demonstration replayed in the simulator, and a check that a public model's published score can be reproduced | What robot data looks like, and how a policy is tested without a robot | not written yet | not started |
| 1 | A two-dimensional toy, then a tiny policy trained on real robot data | Flow matching, the way these models turn noise into motion | not written yet | not started |
| 2 | The parent: a small language model with an action network attached, against a twin without knowledge insulation | How a vision-language-action model is put together, and why you might protect its brain | not written yet | not started |
| 3 | Predicting future video, added to the parent, against a twin without it | World models, and whether imagining the future changes the actions | not written yet | not started |
| 4 | The model writes its next subtask before acting, against a twin that does not | Reasoning before acting | not written yet | not started |
| 5 | Practice runs, a scoring network, and a policy that is told how good each action was, against a twin given shuffled scores | Learning from good and bad attempts | not written yet | not started |
| 6 | A ready-made image encoder given extra training on robot actions, measured on scenes it never saw | "Action-native" eyes, the central idea of π1 | not written yet | not started |
| 7 | The final model against a control chain trained for the same number of steps with nothing added | How to evaluate honestly and write it up | not written yet | not started |

The details of each stage, the budgets and the risks are in [PLAN.md](PLAN.md).

## Results

Nothing yet. Every model is measured on the same fixed test, which is described in [PLAN.md](PLAN.md) and [docs/evaluation.md](docs/evaluation.md). The four standard tasks are run in the original simulator, so they can be placed next to published numbers. Everything else is run in a newer copy of the same simulator, and the two are never mixed in one column. The difference between each pair of twins, with its confidence interval, is reported in the stage's note.

| Model | What was added | Standard tasks, original simulator | Standard tasks, newer simulator | Chained tasks (finished, and share of goals done) | Extra tasks |
|---|---|---|---|---|---|
| | | | | | |

## How to read this repository

- [notes/](notes/) holds the learning material. Start with [00-the-big-picture.md](notes/00-the-big-picture.md). The notes are meant to be read without the code.
- [PLAN.md](PLAN.md) holds the stage plan, the three budgets, the risks, the list of things the report does not say with our choices, and the open choices.
- [docs/decisions.md](docs/decisions.md) records the choices made after the research. Where another file disagrees with it, the decisions file is right.
- [docs/architecture.md](docs/architecture.md) describes the model in detail: its parts, their sizes and how they connect.
- [docs/data.md](docs/data.md) describes the data: what is downloaded, how it is stored and split, and how the thinking labels are joined to the recordings.
- [docs/evaluation.md](docs/evaluation.md) describes the fixed test: the tasks, the settings, the practice and test split, and the statistics.
- [docs/assets/](docs/assets/) holds the pictures. The pages they are drawn from are in [docs/assets/src/](docs/assets/src/), with two scripts that turn them into images and looping clips.
- The code will live in one folder per stage, added as each stage starts.

## Rules we follow

1. **One idea at a time.** The π1 team said they were worried their pieces would interfere with each other, so each idea is tested against a twin that differs only in that idea.
2. **The same fixed test for every model.** The settings are fixed before training, only the final checkpoint is tested, and no training decision is made from test scores.
3. **Every guess is written down,** with where it came from, in [PLAN.md](PLAN.md) and [docs/decisions.md](docs/decisions.md).
4. **Failures are reported.** An idea that makes no difference in a small model is still a finding, and every note says what its result cannot show.
5. **Practice tasks and test tasks are kept apart.** The robot practises in the simulator only on separate practice tasks, layouts and objects, so it cannot learn the test.
6. **Every episode's result is published,** not just the averages, so anyone can check our numbers.

## What this is not

This will not match π1. Their model has 8 billion parameters and was trained on a very large mix of internet data, human video and real robot data from many robots, and it was tested on real robots. Ours has about 2.6 billion parameters, is trained on one public dataset from one small robot arm, and is tested in a simulator.

It is also not a test of π1's recipe as π1 ran it. π1 trained all its ideas together from the start. We add each idea as a short fine-tune to a model that has already learned, which answers a different question, and each result comes from a single training run. So our results can say "these two trained models differ by this much". They cannot say "this idea helps". The point is to see each idea built and working or failing, and to learn how the recipe fits together.

## Built on

This project depends on open work by others. Thank you to everyone who released it.

- [BridgeData V2](https://rail-berkeley.github.io/bridgedata/): the real robot recordings we train on, used through a copy prepared for LeRobot.
- [SimplerEnv](https://github.com/simpler-env/SimplerEnv): the simulator that rebuilds the BridgeData robot and table, used for the four standard test tasks.
- [ManiSkill](https://github.com/haosulab/ManiSkill): the faster simulator copy of the same robot (version 3.0.1), used for every other test and for practice runs.
- [LADDER SimplerEnv-Long](https://huggingface.co/INSAIT-Institute/LADDER-SimplerEnv-Long): the chained tasks in our test.
- [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct): the ready-made vision-language model that serves as the brain.
- [starVLA](https://github.com/starVLA/starVLA): a public recipe that already trains this brain on this data, which our training code follows.
- [arXiv 2610.19825](https://arxiv.org/abs/2610.19825): the published model whose action-network layout and timings we copy.
- [LeRobot](https://github.com/huggingface/lerobot): the dataset format, and a reference implementation of knowledge insulation that we check ours against.
- [The Wan video compressor](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers): the frozen model that squeezes future frames into the small form the video part predicts.
- [Embodied Chain-of-Thought labels](https://huggingface.co/Embodied-CoT): the subtask and motion labels for BridgeData that stage 4 learns from. They are not copied into this repository.
- [open-pi-zero](https://github.com/allenzren/open-pi-zero): a public model trained on BridgeData, whose published score we must reproduce before we trust our own testing.

## Licence

The code and the notes are released under the [Apache-2.0 licence](LICENSE). The sample frames in `docs/assets/` come from BridgeData V2 and belong to its authors.
