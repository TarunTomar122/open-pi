# Stage 1: the tiny policy

This folder trains the first model of the project on real robot data: a small flow-matching policy that looks at one camera frame, reads the instruction and the arm's state, and predicts the next 8 actions. It follows [docs/architecture.md](../../../docs/architecture.md), section 5. It is small on purpose. Its job is to test the whole training path (the data loader, normalisation, flow matching, action chunks, validation, checkpoints and the run page) before the stage-2 model, and to beat one simple baseline: always predicting the average action.

## The model

The model has **37,627,975 parameters**, counted by `model.count_parameters`:

| Part | What it does | Parameters |
|---|---|---|
| Image network | A ResNet-18 with ImageNet weights, without its pooling and classifier. A 256 × 256 frame gives an 8 × 8 grid of features, so 64 image tokens of width 512, each with a learned position. | 11,176,512 |
| Transformer | 8 layers, width 512, 8 heads, MLP 2,048, a LayerNorm before each part, and a final LayerNorm | 25,220,096 |
| Inputs and output | The text input (LayerNorm, then Linear 768 → 512), the state input (Linear 7 → 512), the action input (Linear 7 → 512), the time network that joins each action token with a sine embedding of the flow time (MLP 1,024 → 512 → 512), 72 learned positions, and the output Linear 512 → 7 | 1,231,367 |

The instruction enters as one token: its SigLIP 2 base text embedding (768 numbers), which stage 0 computes once per distinct instruction and caches. The text encoder itself is not part of the model and does not train. The state enters as one token. The 66 conditioning tokens (64 image, 1 text, 1 state) see each other but never the 8 action tokens; the action tokens see everything. The output on the 8 action tokens is the flow-matching velocity.

## Flow matching

This stage follows the convention of docs/architecture.md, section 0.3. Time τ = 1 is pure noise and τ = 0 is data. The noisy chunk is x_τ = τ·ε + (1 − τ)·x, and the network learns to output ε − x. Training times are τ = 0.999 · Beta(1.5, 1) + 0.001, which favours the noisy end; this helped slightly in the toy's checks. At run time the policy starts from noise at τ = 1 and takes 10 Euler steps of size −0.1 down to τ = 0.

The toy in the folder above writes time the other way round (t = 0 is noise), so its t is 1 − τ here. Its Beta(1.5, 1) times map to the same distribution, and it is the same process.

The loss is the mean squared error between the predicted velocity and ε − x, over the valid steps of the chunk only. When an episode ends less than 8 steps after the frame, the loader repeats the last action and marks those steps as padding, and they are left out of the loss and of every error below.

## Data and normalisation

The training script reads the stage-0 data through `stages/00-set-the-table/data/loader.py`: the JPEG frame store, the splits, `stats.json` and the cached text embeddings. It trains on the `train` split and validates on `val`, both restricted to teleoperated episodes with an instruction. The first 6 numbers of every action and of the state (x, y, z, roll, pitch, yaw) are mapped from their 1st–99th percentile range on the training split to −1 … 1 and clipped. The gripper action stays as it is in the data, 1 for open and 0 for closed. Frames are used at their own 256 × 256 pixels, with no augmentation in this stage.

We added one method to the loader's `Normaliser`: `action_inverse`, which maps the model's output back to metres and radians, clipping the first 6 numbers to −1 … 1 and the gripper to 0 … 1. The training script checks at start-up that it undoes the forward mapping to within 1e-5.

## Training

| Setting | Value | Source |
|---|---|---|
| Steps × batch | 5,000 × 256 | docs/decisions.md, section 4 |
| Optimiser | AdamW, β = (0.9, 0.95), weight decay 0, gradient clipping at 1.0 | architecture.md, section 5 |
| Learning rate | 1e-4, and 1e-5 for the ResNet-18; linear warm-up over 500 steps, then constant | architecture.md, section 5 |
| Precision | bf16 autocast on a 48 GB card; fp16 autocast with loss scaling on an 11 GB card, which has no bf16; fp32 on a laptop | our choice |
| Sampling | 10 Euler steps | docs/decisions.md, section 3 |

Run it from the repo root with [uv](https://docs.astral.sh/uv/). The data root is the folder named by `OPI_DATA`, as in stage 0.

```
uv run stages/01-noise-into-motion/policy/train.py --run-id s1-tiny-1
uv run stages/01-noise-into-motion/policy/train.py --overfit 32 --steps 600 --warmup 20 --no-publish
```

The second command is check 1 of architecture.md, section 5: train on 32 fixed frames and watch the loss fall.

**Saving and resuming.** The script writes `outputs/stage1/<run id>/ckpt/latest.pt` every 30 minutes, at the end, and when it is told to stop (the signals SIGTERM or SIGUSR1, or the time budget `--max-hours`). The checkpoint holds the weights, the optimiser, the learning-rate schedule, the random state for the flow noise, and the step. The data order is a fixed random order per pass through the data, so the step alone says where to continue. Running the same command again resumes from the checkpoint, and metric lines written after the checkpoint are dropped so the curve has no repeats.

**Validation.** Every 500 steps the script measures, on a fixed set of 4,096 validation frames:

- the held-out flow loss, with the same noise and times at every checkpoint;
- the error of the sampled chunk (10 Euler steps, fixed noise) against the recorded chunk: the mean squared and mean absolute error per action dimension in the model's units, the mean absolute error in metres and radians, and the gripper accuracy (predicted and recorded command on the same side of 0.5);
- the same errors for the baseline that always predicts the average training action.

At the end it measures the same on every validation frame, and on the held-out scenes of `test_env` if that split exists, and writes `outputs/stage1/<run id>/results.json`. The pass mark of this stage is that the sampled chunk beats the average-action baseline on held-out data. A sampled chunk pays a price the baseline does not: even a perfect sampler draws one plausible future, not the average of all of them, so its squared error is twice the spread of the futures, while the average pays that spread once plus its own bias. The results report both the squared and the absolute error.

**The run page.** The script writes the run in the format of [tools/RUN_FORMAT.md](../../../tools/RUN_FORMAT.md) through `tools/run_logger.py`: losses, the learning rate and speed every 50 steps, the validation numbers, three validation frames per checkpoint with the predicted and recorded chunks, and the status with the step and an estimated finish time. Each frame gets a small panel in its corner with the x-y path of the 8 recorded actions (dark) and the 8 predicted ones (brown), seen from above and not to the image's scale, and the gripper command per step (a filled square means closed). The page plots every number of both chunks. `run_logger.py` publishes the run every 30 minutes (`--publish-every-min`); `--no-publish` turns that off.

## What we measured on a laptop

A small slice of the data, rebuilt with the stage-0 scripts, served as the test set: 96 episodes, of which the stage-1 set holds 62 training episodes (2,119 frames) and 3 validation episodes (135 frames). All runs used the laptop's built-in GPU in 32-bit floats, except the precision checks.

| Check | Result |
|---|---|
| Overfit 32 fixed frames (check 1 of architecture.md, section 5), batch 32, 600 steps | The loss fell from 1.49 at the first step to 0.058 (mean of the last 50 steps), a 96% fall. The check asks for 95%. |
| Train on the 62 episodes, batch 32, 400 steps, warm-up 50 | The training loss fell from 1.29 (steps 1 to 10) to 0.34 (steps 391 to 400). The held-out flow loss fell from 1.43 at step 0 to 0.62 at step 100 and 0.47 at step 200, then stayed at about 0.48: with 62 episodes the model starts to memorise them. |
| Sampled chunk against the average action, 3 validation episodes, step 400 | Mean squared error 0.195 against 0.134 for the baseline, mean absolute error 0.344 against 0.267: it does not beat the baseline yet. This run saw 12,800 examples, 1% of the planned 1.28 million, from 62 episodes. |
| Stop at step 200, then resume to 400 | The losses and gradient norms at steps 210 to 260 equal those of a run that never stopped, to every printed digit. The same holds with 2 loader worker processes. |
| Stop on a signal, as the job scheduler sends before its time limit | The run saved a checkpoint at the next step, marked itself paused on the run page, and exited without an error. |
| bf16, and fp16 with loss scaling, with a batch split into two micro-batches | Both run (on the CPU, only to test the code path). |
| Run page | We wrote the run into `docs/runs-local/`, served `docs/` locally, and fetched `run.html` and every file it loads: `run.json`, `status.json`, all 45 lines of `metrics.jsonl` and the sample index parse, and all 9 example frames load. |
| Cost of one training example | 25.1 GFLOP for the forward and backward pass, of which the ResNet-18 forward pass is 4.7 GFLOP. |
| Speed on the laptop | About 57 examples a second for the model alone and about 50 with data loading in the same process; the loader alone gives about 2,100 examples a second in one process. |

From the measured cost, our guess was that a 48 GB card in bf16 trains 1,000 to 2,000 examples a second, so the 5,000 steps at a batch of 256 take roughly 15 to 30 minutes, plus a few minutes of validation. This is a guess until the first run measures it; the data loading on the cluster's shared filesystem has not been measured yet.

## The simulator test

`sim_eval.py` puts the trained policy in the original SimplerEnv and runs the four standard WidowX tasks from Bridge: put the spoon on the towel, put the carrot on the plate, stack the green block on the yellow block, and put the eggplant in the basket. Each task gets 24 episodes by default, one per fixed object layout. We copy the robot-side conventions of open-pi-zero's Bridge evaluation, because that model learns from the same Bridge actions: the camera frame squashed to 256 × 256, the gripper pose turned into Bridge's top-down frame, the model's roll, pitch and yaw changes turned into an axis-angle vector, the gripper command cut at 0.5 into open or closed, 5 actions a second, and 4 of every 8 predicted actions executed before the next call. An episode counts as a success when the task's condition holds at its last step.

The simulator needs Python 3.10, and our training code uses 3.12. The policy has no trouble with the older torch, so the client runs it inside the simulator's own environment, with torchvision and pyarrow added from a separate folder. Only the text encoder needs the newer environment: `sim_text.py` embeds the four instructions once, exactly as stage 0 embedded Bridge's, and the client reads the file.

The script writes every episode's result to `results.json`, and for each task it films the first episode, success or failure, as a GIF and an MP4 to share. The same clips, smaller, and the success rates go onto the run page. `--dry-run` swaps the simulator for a drawn stand-in, so a laptop can test everything around it: the conversions, one policy call, the episode loop, the clips and the files.

## What this cannot show yet

- The local runs train on 62 episodes and validate on 3, so their numbers show that the code works, not how well the policy does.
- Checks 4 to 6 of architecture.md, section 5 (zeroing the image or swapping the text should raise the validation loss; the simulator client must give the same actions as offline inference; one run of the four standard tasks) need the trained model and the simulator client, which come next.
