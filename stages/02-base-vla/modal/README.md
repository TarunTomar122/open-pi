# Stage 3 on Modal

Our cluster is down for maintenance from 23 Dec 2026 12:00 to 24 Dec 12:00 (UK time). Over that window we keep the stage-3 run (`s3-qwen3-1`, stage 2b with video prediction) training on one Modal H100, paid for by [Nidus](https://nidus.tech/)'s credits. The run moves through Hugging Face in both directions: Modal pulls the cluster's last checkpoint from the run repository `tarat122/open-pi-runs`, trains, and pushes back to the same run folder. On 24 Dec the cluster pulls that folder and carries on.

`app.py` holds everything:

| Command | Runs on | What it does |
|---|---|---|
| `app.py::prepare` | CPU | restores the stage-3 data sets from our Hugging Face datasets into the `opi-data` volume (about 98 GB), checks them, fetches the pinned weights, and brings the stage-2a `final.pt` the run started from. A second call downloads only what is missing |
| `app.py::run` | 1 H100 | pulls the run folder, resumes, trains until the deadline, pushes, stops |
| `app.py::stop` | laptop | asks the trainer to save a checkpoint, push it and stop |
| `app.py::hf_status` | CPU | the run folder on Hugging Face: file sizes and the run page status (step) |
| `app.py::push_volume` | CPU | pushes the `opi-runs` volume copy of a run to the Hub, for when a final push failed; `--check-pull` also pulls it back and compares sizes |
| `app.py::smoke` | 1 H100 | a short scratch run that starts, pushes, then resumes from the Hub in a second container |

## Rules for the GPU

The credits are a gift, so the GPU never waits on anything:

- Downloads, restores and Hub checks run in CPU-only functions (`prepare`, `hf_status`, `push_volume`). Only `train` has a GPU.
- No H100 training before the cluster shuts down on 23 Dec (about 11:45 UK time), apart from the short smoke test.
- `train` has a hard 24-hour timeout. It has no idle or sleep loops, and it exits as soon as the trainer ends or fails. A second call for a run that is already training exits at once.
- It pushes each new checkpoint to the Hub as soon as it appears, every 30 minutes.
- After any test, `modal app list` must show no running app.

Run ids and file names must not contain the word `modal`. That is the container's host name, and `hf_runs.py` removes host names from everything it uploads. It skips any file whose path would need that.

## What the run does

The training command is the cluster's stage-3 job (`cluster/opi-s3-slice.sbatch`) with the same arguments: `--stage 2b --lm qwen3 --video --fast-scale 10 --micro-batch 64 --ckpt-every-min 30 --keep-weights-at 1000 2000` from the same stage-2a weights. The batch stays 256, so each step is still 4 micro-batches of 64, as on the cluster. The container has 8 CPUs and 48 GiB of memory, as the cluster job asks for. Only the folders differ, and `--max-hours` comes from the deadline.

At the start the job pulls the run folder with `box/hf_runs.py pull`, the same tool the rented box uses. It refuses to start the run from scratch when neither the Hub nor the `opi-runs` volume holds a checkpoint; a new run needs `--fresh`. A second trainer for the same run id exits at once, so one run never has two writers.

While it trains, the job checks every 2 minutes for a new `ckpt/latest.pt`, which the trainer writes every 30 minutes. Each new one goes up at once with `box/hf_runs.py push`, cleaned of anything private as on the box, together with the run page and the job log (`logs/cloud-train.log`). A copy also goes to the `opi-runs` volume. Small files go up at least every 30 minutes.

The trainer stops 35 minutes before the deadline. It then saves a checkpoint, and the job pushes it, trying twice. Only if both pushes fail does it copy the checkpoint to the volume, and `push_volume` then sends that copy up from a CPU. If the run reaches its last step, `final.pt` goes up too. The job never publishes to the GitHub run page itself; like the box, it only feeds Hugging Face.

## Before the launch (once, done on 22 Dec)

The Modal profile is the sponsor's workspace and its environment:

```bash
modal profile activate nidus
export MODAL_ENVIRONMENT=<our environment>      # modal environment list
```

The secrets came from the laptop with the Modal Python SDK, so no value was ever printed or put on a command line. `opi-hf` holds `HF_TOKEN`, our token for the open-pi repositories. `opi-private` holds `OPI_PRIVATE_PATTERNS_TEXT`, the private leak patterns. Without the patterns, `hf_runs.py` uploads checkpoints but no text files. The volumes are `opi-data` (data, weights, the stage-2a init) and `opi-runs` (run copies). `prepare` has filled `opi-data`.

## Launch on 23 Dec

Launch only after the cluster has shut down, at about 11:45. The cluster's last push of `s3-qwen3-1` lands about 11:40. Check that it is there and that the step in the run page's `status.json` is the cluster's last step. Commit times do not help here: each squash of the repository's history resets them all.

```bash
modal run stages/02-base-vla/modal/app.py::hf_status --run-id s3-qwen3-1
```

Then launch, from the repository root:

```bash
modal run --detach stages/02-base-vla/modal/app.py::run --run-id s3-qwen3-1 --stop-by 2026-12-24T11:00:00+00:00
```

`--detach` keeps the run going after the terminal closes. With `--stop-by` at 11:00 UTC on 24 Dec, the trainer stops at 10:25, saves, and the final push is done by about 11:00. That leaves an hour before the cluster returns. Without `--stop-by` the job runs for at most 24 hours, Modal's limit. In December, UK time is UTC.

## Logs

```bash
modal app list                       # the app is open-pi-s3; note its id
modal app logs open-pi-s3            # follow the live log (step lines, pushes)
```

The step lines show the losses, samples per second and the peak GPU memory. The Modal dashboard shows the same log and the spend. The pushed log is on the Hub under `s3-qwen3-1/logs/cloud-train.log`.

## Stopping

The clean way saves a checkpoint and pushes it first:

```bash
modal run stages/02-base-vla/modal/app.py::stop --run-id s3-qwen3-1
```

The job sees the request within 2 minutes. The trainer finishes its step, saves the checkpoint, and the push follows. The whole stop takes about 10 to 15 minutes. Watch the logs for `trainer exit`. `modal app stop open-pi-s3` stops the container at once instead, and the run loses whatever came after the last push, at most about 30 minutes of steps.

## Handing back to the cluster on 24 Dec

1. Wait for the Modal job to end. The log ends with `trainer exit 0` and the final push, and `modal app list` shows the app stopped. `hf_status` shows the step Modal reached.
2. On the cluster, replace the run folder's checkpoint with the one on the Hub before any training job starts. The folder on the node's local disk still holds the older checkpoint from 23 Dec, and the training job resumes from whatever it finds there. Pull on the same node that the stage-3 jobs use:

   ```bash
   uv run -q --script stages/02-base-vla/box/hf_runs.py pull --run-id s3-qwen3-1 \
       --out outputs/stage2/s3-qwen3-1 --page outputs/run-page/runs/s3-qwen3-1
   ```

   The pull overwrites `ckpt/latest.pt`, the run page metrics and the other files with the Hub's copies. Check that the step in the run page status moved forward. The background mirror on the cluster then copies the newer checkpoint to the home folder by itself. If the maintenance wiped the node's local disk, pull into the mirror folder `outputs/stage2-mirror/s3-qwen3-1` instead. The first job restores the local folder from it.
3. Submit the stage-3 chain again as before (`LM=qwen3 sbatch cluster/opi-s3-slice.sbatch`, chained with `--dependency=afterany`). The first job prints `resumed from step N` with N the step Modal reached.
4. Keep the cluster's Hugging Face sync off until the first cluster job has resumed. An older copy must never be pushed over the newer one.

If the run reaches its 5,000 steps on Modal, `final.pt` and `results.json` are on the Hub, and a cluster job exits at once unless it gets a larger `--steps`.

## Stage 4

```bash
modal run stages/02-base-vla/modal/app.py::data4          # once: SOAR and the reasoning labels, on CPUs
OPI_APP=open-pi-s4 modal run --detach stages/02-base-vla/modal/app.py::run --run-id s4-qwen3-1 --gpus 2 --private \
    --branch-from s3-qwen3-1/keep/latest-step-0NNNNN.pt --extra "<training arguments>"
```

`--branch-from` is a path on the runs volume and is only read. Leave it out to resume. `--private` keeps the run in the private repository, with the checkpoints on the runs volume. The job copies the frames, the latents and SOAR to the local disk first, because random reads from the volume are too slow for two GPUs. To score a checkpoint from the volume, add `--from-volume` to `sim_app.py::evaluate`.

## Cost

One H100 with 8 CPUs and 48 GiB costs about $5 an hour at Modal's rates ($4.29 for the GPU). The 23-hour window is therefore about $115. Staging the data on CPUs cost under $0.25.

## The smoke test (22 Dec)

We ran a scratch run from the stage-2a weights with the stage-3 arguments, in two containers on one H100, for about 14 GPU minutes in all:

- The first container started fresh, ran the step-0 validation, and stopped on its time budget at step 39. It saved a 24.7 GB checkpoint.
- The second resumed from that checkpoint (`resumed from step 39`), trained to step 64, and saved again.
- Speed was 61.6 robot samples per second at step 25 and 81.5 at step 50, with a peak of 26.8 GiB on the GPU. The language model and the vision encoder stay frozen until step 200, so a resumed run past step 500 is slower and needs more memory. The cluster ran that phase in 71 GB at the same micro-batch, and the H100 has 80 GB.

The first scratch id contained `modal`, so its push was skipped (see the rules above). We then tested the Hub path from a CPU with `push_volume --check-pull`. The 24.7 GB checkpoint went up in 103 s and came back in 40 s at the same size, and the copy on the Hub loads in torch at step 64. Afterwards we removed the scratch folder from the Hub and the volume.

`modal run stages/02-base-vla/modal/app.py::smoke` repeats the test with the id `s3-cloud-smoke`. Keep it short: each part counts about 3 minutes of start-up in its budget.

# The SimplerEnv eval on Modal (`sim_app.py`)

The cluster's stage-3 node cannot run the simulator: its split GPU slices have no Vulkan. `sim_app.py` runs the official stage-2 test, `sim_eval.sh --ema CKPT` with the client's default arguments (4 tasks × 24 layouts × seed 0), on one Modal L40S. The L40S is the Modal card closest to the 48 GB card our first stage-2b numbers came from (the box), and the policy server runs in bf16 on it, as it did there.

| Command | Runs on | What it does |
|---|---|---|
| `sim_app.py::smoke` | 1 L40S, about 2 min | random weights, 2 carrot episodes: preflight, server and client |
| `sim_app.py::get --ckpt RUN/out/FILE` | CPU | fetches a checkpoint from the run repository into the `opi-sim` volume |
| `sim_app.py::evaluate --ckpt RUN/out/FILE --ema [--publish]` | CPU, 1 L40S, CPU | fetch, the eval, then with `--publish` the push of the results to the run folder on the Hub |
| `sim_app.py::gates --ckpt RUN/out/FILE` | one L40S, about 3 minutes | the value expert's four checks (`value_gates.py`) on a checkpoint of the `opi-runs` volume, with its EMA weights; the report stays in the `opi-sim` volume |
| `sim_app.py::publish --label L --run-id RUN` | CPU | the push alone, for an eval already in the volume |
| `sim_app.py::first_frame` | CPU | preflight's first frame of a task through the CPU renderer, for a side-by-side |
| `sim_app.py::vulkan_check --icd nvidia\|lavapipe` | 1 L40S, 1 min | what the Vulkan loader and SAPIEN see |

```bash
export MODAL_ENVIRONMENT=tarun
modal run stages/02-base-vla/modal/sim_app.py::smoke
modal run --detach stages/02-base-vla/modal/sim_app.py::evaluate --ckpt s3-qwen3-1/out/ckpt/latest.pt \
    --ema --step 5000 --force --publish
```

`--force` downloads `ckpt/latest.pt` again even if the volume holds an older copy. `--step 5000` reads the step from the checkpoint before any GPU starts and stops if it is not 5000. `--ema` serves the `eval_ema` weights a resumable checkpoint holds (`final.pt` holds them as `ema`). The s3 5k checkpoint did not reach the Hub on 23 Dec (its node drained before the upload), so run this once the cluster has pushed it, after 24 Dec 12:00.

## Rendering on the CPU

Modal's GPU containers in our workspace have no graphics: Modal says "GPU capability 'graphics' isn't enabled for this workspace" (it is an Enterprise option). The containers get the NVIDIA Vulkan ICD file, and the driver's graphics libraries can be added at the host's exact version (`prep` unpacks them from NVIDIA's driver package), but the driver still refuses to create a Vulkan instance. So SAPIEN draws with Mesa's Vulkan on the CPU (lavapipe), and the policy still runs on the L40S:

- The image is Ubuntu 24.04, for Mesa 25. Debian 12's Mesa 22 lacks features SAPIEN requires, and its device shows as not supported.
- SAPIEN 2.2.2's renderer, built with CUDA interop, always asks for `VK_KHR_external_semaphore_fd`, which lavapipe does not offer. `vk_strip_layer.c` is a small Vulkan layer that drops device extensions the driver lacks before `vkCreateDevice`. It prints the one it drops. The simulator copies pictures to the CPU and never uses that extension.
- Every results.json and sim-eval JSON from here carries `"renderer"`, so these numbers are never mistaken for the NVIDIA ones.

A software renderer can draw slightly different pixels than the NVIDIA driver, and that can move success rates. So the same 2b checkpoint was run both ways (below). When Modal enables graphics, `--renderer nvidia` uses the driver instead.

## Where the outputs go

The `opi-sim` volume holds `ckpt/<run>/` (fetched checkpoints), `page/<run>/` (the run page before an eval), and `evals/<label>/`: the client's output folder (`out/<run>/sim/<tag>/`: results.json, the clips, an .npz per episode), the run page after the client's update, the job log, the server log and the preflight frame. `modal volume get opi-sim evals/<label>/out` copies one to the laptop.

`--publish` (or `publish`) puts the eval into the run folder on the Hub, as the box does after an eval. It pulls the run page again, merges this eval into it (the clips under `samples/stepNNNNNN/`, `sim-eval-<tag>.json`, the eval line in `metrics.jsonl`), and leak-scans the cleaned copies with `tools/leak_patterns.txt` and the private patterns. Only then does `box/hf_runs.py push` upload `out/sim/<tag>/` and the changed run page files. The GitHub run page (the run-data branch) shows the eval after the cluster's next `publish_run.sh` from a run folder pulled from the Hub. That push needs the deploy key, which lives only on the cluster.

A trainer that pulled the run page before this push and pushes its own copy later would replace `metrics.jsonl` and `samples/index.json` without the eval line and clips. The files under `out/sim/` and `sim-eval-<tag>.json` stay. Running `publish` again afterwards puts them back.

## The CPU renderer against the box (23 Dec)

`s2b-qwen3-1/out/final.pt` (step 5000, EMA), with the official test both ways. On the box the policy ran in bf16 and SAPIEN drew with the NVIDIA driver. On Modal the policy ran in bf16 on the L40S and SAPIEN drew with lavapipe:

| task | box | Modal L40S + lavapipe |
|---|---|---|
| spoon on towel | 0.250 (6/24) | 0.250 (6/24) |
| carrot on plate | 0.083 (2/24) | 0.042 (1/24) |
| stack cube | 0.000 | 0.000 |
| eggplant in basket | 0.000 | 0.042 (1/24) |
| mean | 0.083 | 0.083 |
| simulator time | 39.1 min | 14.6 min |

Each task is within one episode. The simulator's progress flags (share of the 24 episodes, at any step), box against Modal:

| task | object grasped | right object moved |
|---|---|---|
| spoon | 0.375 / 0.333 | 0.750 / 0.750 |
| carrot | 0.167 / 0.250 | 0.750 / 0.667 |
| stack | 0.250 / 0.208 | 0.625 / 0.542 |
| eggplant | 0.167 / 0.042 | 0.458 / 0.333 |

Eggplant moved the most (3 fewer grasps out of 24). The first frames of the layout-0 clips differ by 1.5 to 2.2 grey levels on average (out of 255), on about 2% of the pixels, mostly palette noise and object edges. The difference grows only as the two runs' arms drift apart. A run's own variance between layouts is far larger than this, but a single task's rate should not be compared across the two renderers to better than one episode.

## Two client settings in one container, and the ensemble runs (23 Dec)

`evaluate --variants "A;B"` runs two client settings side by side in one L40S container. Each gets its own `sim_eval.sh`, so its own policy server, port and simulator. Each takes `--extra` plus its own arguments. A server holds 13.4 GiB of the card's 44.4, so two fit but three would not. With two servers the card served each at 0.19 s per call, the same as one server alone, so two settings cost about the time of the longer one. `--minutes N` caps the GPU container's time. Each variant needs its own output tag, and `--variants` cannot `--publish`.

```bash
export MODAL_ENVIRONMENT=tarun
# practice dev set, adaptive and vote side by side (53 min), and the chunked baseline alone (35 min)
modal run --detach stages/02-base-vla/modal/sim_app.py::evaluate --ckpt s2b-qwen3-1/out/final.pt --ema --step 5000 \
    --label s2b-5k-practice-adaptive-vote --extra "--suite practice --layouts 24 --seed 0" \
    --variants "--ensemble adaptive;--ensemble vote" --minutes 110
modal run --detach stages/02-base-vla/modal/sim_app.py::evaluate --ckpt s2b-qwen3-1/out/final.pt --ema --step 5000 \
    --label s2b-5k-practice-none --extra "--suite practice --layouts 24 --seed 0" --minutes 45
# the official test with adaptive, and the chunked run again in the same container (29 min)
modal run --detach stages/02-base-vla/modal/sim_app.py::evaluate --ckpt s2b-qwen3-1/out/final.pt --ema --step 5000 \
    --label s2b-5k-test-adaptive-none --variants "--ensemble adaptive;--ensemble none" --minutes 60
```

The results are in `../README.md` (Test-time action ensembling). In short, adaptive scored 22/192 on practice against 8/192 for none and 11/192 for vote, and 0.146 against 0.083 on the official test. The chunked rerun matched the 23 Dec baseline layout for layout. That shows a second server on the card changes no result, and that this setup repeats exactly. The four containers (smoke, two practice runs, official test) ran 119 minutes in all. At $3.26 an hour for the L40S, 16 cores and 64 GiB, that is about $6.5. The results stay in the volume under `evals/<label>/`. To put the adaptive test on the run page, run it alone with `--extra "--ensemble adaptive" --publish`.

### The other inference options, two per container

The options of `../README.md` (Other inference-only options) go into `--variants` like any other client argument. `sim_eval.sh` gives each variant's `--center-crop` to that variant's own server. Give every app its own `--label`: the default label depends only on the checkpoint, and a run replaces the folder of its label.

```bash
E="--ensemble adaptive --ensemble-gripper newest"
test_pair() {   # LABEL VARIANTS MINUTES
  modal run --detach stages/02-base-vla/modal/sim_app.py::evaluate --ckpt "$CKPT" --ema --step 15000 --label "$1" --variants "$2" --minutes "$3"
}
test_pair s2b-15k-test-nepisode-nzero "$E --noise episode;$E --noise zero" 60
test_pair s2b-15k-test-gh-crop "$E --gripper-hysteresis 0.4 0.6;$E --center-crop 0.9" 60
test_pair s2b-15k-test-plain-nepisode-combo "--noise episode;$E --noise episode --gripper-hysteresis 0.4 0.6" 60
test_pair s2b-15k-test-steps120 "$E --max-steps 120;$E --noise episode --gripper-hysteresis 0.4 0.6 --max-steps 120" 90
```

With adaptive, the official test took 28 minutes at 60 and 120 steps. With 120 steps on every task it has 1.6 times the steps, so about 45 minutes. To choose between settings, use the practice layouts (`--extra "--suite practice --layouts 24 --seed 0"`, about 53 minutes a pair), as for the ensemble; the 24 test layouts are for the final score.
