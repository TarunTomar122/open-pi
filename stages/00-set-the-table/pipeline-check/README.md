# Pipeline check, step 1

Before we test our own models in the simulator, this check makes sure our testing setup can reproduce a published result. It runs the public open-pi-zero Bridge checkpoint with its authors' own evaluation script, unmodified, on the authors' SimplerEnv fork, and compares our scores with theirs. Step 2, which runs the same checkpoint through our own simulator adapter, comes later and is not in this folder. Both steps are described in [docs/evaluation.md](../../../docs/evaluation.md), section 3.

**Pass mark.** The mean of the four task scores must be within 6 points of 68.4. A gap of more than 15 points on one task is a warning that we look into, not a failure, because with 24 starting states per task two correct runs can differ by 10 to 14 points.

| Task (SimplerEnv name) | Published fp32 score |
|---|---|
| Put the carrot on the plate (`widowx_carrot_on_plate`) | 55.8 |
| Put the eggplant in the basket (`widowx_put_eggplant_in_basket`) | 85.4 |
| Put the spoon on the towel (`widowx_spoon_on_towel`) | 84.6 |
| Stack the green block on the yellow block (`widowx_stack_cube`) | 47.9 |
| Mean (our arithmetic; the authors do not state it) | 68.4 |

The scores are from the open-pi-zero README for the Bridge-Beta checkpoint in float32, in SimplerEnv's visual-matching setting.

## What runs

The simulator is the **original SimplerEnv** (ManiSkill2_real2sim on SAPIEN 2.2.2), in the authors' fork, not the ManiSkill 3 port. The fork adds the gripper pose to the observation, which the model needs as its robot-state input. These numbers can only be compared with other original-SimplerEnv numbers.

The settings are those of the authors' published Bridge script (`slurm/eval_simpler_bridge.sh` in open-pi-zero):

| Setting | Value |
|---|---|
| Episodes per task | 240: the 24 standard starting states × 10 trials. Episode *i* uses starting state *i* mod 24. |
| Seed | 42, set once per task. The 10 trials of a starting state differ only in the random noise the model starts its action sampling from. |
| Step limit | 60 steps (120 for the eggplant task), the simulator's registered limits |
| Success rule | The task condition at the last step |
| Actions | 4 predicted, 4 executed, no blending |
| Flow steps | 10 |
| Precision | fp32, with `torch.compile` on |
| Image | The 640×480 camera frame resized to 224×224 with Lanczos interpolation |
| Model settings | `time_max_period` and `action_expert_rope_theta` both 10000, as the README requires for the released checkpoints |
| Videos | One per episode; the eval marks successful ones with `_success` in the file name |

## Pinned versions

| Item | Pin |
|---|---|
| open-pi-zero | commit `c3df7fb` (28 January 2025) |
| SimplerEnv, authors' fork | commit `59ad9e1` (upstream `d55e191` with the submodule pointed at the fork below) |
| ManiSkill2_real2sim, authors' fork | commit `91d154b` (upstream `ef7a4d4` plus 5 commits that add the gripper pose to the observation) |
| Checkpoint | `allenzren/open-pi-zero`, file `bridge_beta_step19296_2024-12-26_22-30_42.pt`, revision `8518347`, 11,773,024,888 bytes, sha256 in `pins.env` |
| Tokenizer | `google/paligemma-3b-pt-224`, revision `35e4f46`, tokenizer files only |
| Python | 3.10 |
| Main packages | torch 2.5.0 (CUDA 12.4 build), transformers 4.47.1, numpy 1.26.4, tensorflow 2.15.0, sapien 2.2.2, gymnasium 0.29.1 |

`pins.env` holds every pin. `requirements.txt` is the full locked package list for Linux x86_64; its header says how we generated it.

## Files

| File | What it does |
|---|---|
| `pins.env` | Commits, checkpoint revision, size and hash, tokenizer revision, Python version |
| `env.sh` | Shared paths and settings, sourced by the scripts. Every path can be overridden. |
| `setup.sh` | Clones both repositories at the pinned commits, builds a separate Python environment from `requirements.txt`, downloads the tokenizer files and the checkpoint, checks the checkpoint's hash, and checks imports and the tokenizer. Needs no GPU. Not part of the check: `--steps overlay` (stage 1's client packages) and `--steps ycb` (the YCB object pack of the stage-2 practice tasks, 26 MB, pinned by sha256 in `env.sh`). |
| `preflight.py` | Run on the GPU machine before each task. Checks the GPU, the Vulkan driver files, that `torch.compile` works, and that the simulator draws one frame of the task with the gripper pose in the observation. Fails with a message that says what is missing. |
| `run_eval.sh` | Runs open-pi-zero's own `scripts/run.py` for one task with the published settings, then writes `meta.json` (settings, commits, any deviation) and the installed package list. |
| `collect.py` | Reads the four tasks' results, cross-checks the log's success rate against the per-episode video names, and writes one JSON with per-task rates, per-state counts, gaps to the published numbers, and the verdict. |

## How to run it

It needs Linux, an NVIDIA GPU with at least 16 GB (we use a 48 GB card), the NVIDIA Vulkan driver (SAPIEN draws images through Vulkan), [uv](https://docs.astral.sh/uv/), and about 20 GB of disk plus about 6 GB of uv cache. The PaliGemma repository on Hugging Face is gated, so we accept its licence once on the website and give the machine a read token (`HF_TOKEN` or `huggingface-cli login`).

```bash
# Once: clones, environment and downloads, all under $OPI_PC_HOME (see env.sh for the default)
bash stages/00-set-the-table/pipeline-check/setup.sh

# Smoke test: 2 episodes of one task (the result is marked as not valid)
bash stages/00-set-the-table/pipeline-check/run_eval.sh widowx_carrot_on_plate --run-id smoke --episodes 2

# The check: the four tasks, one GPU job each
for t in widowx_carrot_on_plate widowx_put_eggplant_in_basket widowx_spoon_on_towel widowx_stack_cube; do
  bash stages/00-set-the-table/pipeline-check/run_eval.sh "$t" --run-id check1
done

# Collect and compare
python3 stages/00-set-the-table/pipeline-check/collect.py outputs/pipeline-check/check1
```

`OPI_PC_HOME` moves the clones and the environment, `OPI_PC_CACHE` moves the downloads, and `OPI_PC_OUT` moves the results. `run_eval.sh TASK --print-config` prints the full resolved configuration without a GPU, which is how we checked the arguments.

Results go to `outputs/pipeline-check/<run id>/`: one folder per task with open-pi-zero's log, `.hydra/` config, videos, `meta.json` and the preflight frame, and `pipeline_check.json` for the whole run. The saved files name no host and no GPU model.

**Expected time (estimate).** One model call takes about 0.1 to 0.25 seconds on a 48 GB card with `torch.compile`, and the simulator takes most of the rest. We expect about 0.5 to 1.5 hours each for the carrot, spoon and stack tasks, and 1 to 3 hours for the eggplant task, whose episodes are twice as long. The four tasks together take about 3 to 6 card-hours, or 1 to 3 hours if they run at the same time. These figures will be replaced by the measured times in `meta.json`.

## Where we depart from the authors' instructions

None of these changes touch the model, the simulator, or the evaluation loop.

1. We install from a locked package list instead of running `uv sync`, because open-pi-zero does not commit its lock file. Its own version pins are kept; the packages it leaves unpinned are resolved as of 29 January 2025, the day after the pinned commit.
2. The setup downloads only the PaliGemma tokenizer files, not its weights. The evaluation reads only the tokenizer from that folder; the weights come from the checkpoint.
3. We put open-pi-zero on `PYTHONPATH` instead of installing it, and we do not force `CUDA_VISIBLE_DEVICES=0`, because the job scheduler sets it.
4. Our run script fills in the checkpoint path, which the authors' script leaves as a placeholder.

## Where this check differs from docs/evaluation.md

When the two disagree, this check follows open-pi-zero, because the point is to reproduce its number with its script.

1. Section 1 pins the original SimplerEnv at upstream `eddb569` with ManiSkill2_real2sim `ef7a4d4`. This check runs on the authors' fork instead (`59ad9e1` and `91d154b`), as section 3 asks. The fork's base, upstream `d55e191`, is an older commit of the same branch.
2. Section 1 says the original SimplerEnv needs `numpy==1.24.4`. open-pi-zero pins `numpy==1.26.4`, and that resolves with SAPIEN 2.2.2.
3. Section 2.2 sets starting states with `--obj-variation-mode episode --obj-episode-range 0 24` and the robot pose of `octo_bridge.sh`. open-pi-zero does not use that script; it creates each task with `simpler_env.make(task)` and its prepackaged settings, and passes episode ids 0 to 239, which the simulator takes modulo 24.
4. Section 2.2 asks every run to log "ever succeeded" and the step of first success. open-pi-zero's script records only the last-step result, so step 1 cannot report the other two without changing the authors' code.
5. Section 2.2 says the action-scaling statistics are saved inside the checkpoint. For this model they are in open-pi-zero's `config/bridge_statistics.json`, which its eval config reads.
6. Section 3 lists the reference settings but not `torch.compile` or the seed. The published script uses `torch.compile` and seed 42.
