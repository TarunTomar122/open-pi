# v2 stability run: three hours on 8 x H100 (24 to 25 December)

The whole v2 recipe on the merged code (tracked hands, text embeddings, clean actions for the video tokens, `--pack`, `--fuse`) for 3,800 steps, start to finish: Qwen3-4B, batch 256, the full mix, FAST `v2-scale10-v1024-hands`. It ran through the unfreeze (step 200), the quality token (step 3,000), the cool-down (step 3,344), two hourly saves and `final.pt`. Weights were random (`--init none`), since there is no 4B stage 2a yet: the losses show that every source trains, not how good the model is.

| What | Result |
|---|---|
| Finished | all 3,800 steps, 2.98 hours of training, 26.5 H100-hours in all |
| NaN or infinite numbers | none, in any step |
| Stalls | none. Longest gap 45.6 s, an hourly save (the other took 39 s) |
| Seconds a step | **2.69** on average after the unfreeze, median 2.27 (3.37 median with image-text, 2.25 without, steps 500 to 1,640) |
| Peak memory per GPU | **47.9 GiB** allocated, 57.9 GiB in use by `nvidia-smi`; it grew 0.5 GiB between steps 1,000 and 3,000, then stayed |
| Waiting for data | 0.05 s a step |
| GPU utilisation | 84% on average |
| `final.pt` | 43.1 GB, written in 90 s. **Pass**: all 1,793 weight and 1,788 EMA tensors are finite and equal the 8 GPUs' shards bit for bit; the copy on the volume, read on another machine, has the same digests and loads into a new model |
| 14 days at 97% training time | about 436,000 steps (V2_PREFLIGHT.md said 462,000, from 20 steps after the unfreeze) |

## Losses

| Steps | flow | FAST | reasoning | value | video | image-text | FAST accuracy |
|---|---|---|---|---|---|---|---|
| 1 to 50 | 1.532 | 6.16 | 9.34 | 11.56 | 2.000 | 10.43 | 4.7% |
| 500 to 750 | 0.282 | 5.15 | 2.40 | 10.82 | 0.773 | 3.39 | 9.1% |
| 1,500 to 2,000 | 0.233 | 4.71 | 1.48 | 10.49 | 0.382 | 2.22 | 12.1% |
| 3,000 to 3,344 | 0.219 | 4.44 | 1.14 | 10.32 | 0.296 | 1.98 | 14.1% |
| 3,600 to 3,800 | 0.208 | 4.28 | 0.99 | 10.31 | 0.266 | 1.89 | 15.8% |

By source, steps 1 to 200 → 1,001 to 2,000 → 3,351 to 3,800 (training samples, `--source-losses 50`; reasoning views counted with their source; value without the outcome weights). "None" is as designed: hands and human video have no value loss, value-only sets nothing else.

| Source | Samples | flow | FAST | video | value |
|---|---|---|---|---|---|
| agibot | 50,672 | 0.94 → 0.15 → 0.12 | 5.76 → 4.14 → 3.64 | 1.81 → 0.49 → 0.29 | 10.46 → 9.91 → 9.76 |
| armnetbench | 5,158 | 0.83 → 0.22 → 0.17 | 5.76 → 4.52 → 3.87 | 1.86 → 0.48 → 0.27 | 10.50 → 11.43 → 11.14 |
| armnetbench_fail | 8,416 | 0.85 → 0.15 → 0.11 | 5.77 → 4.19 → 3.64 | 1.86 → 0.45 → 0.23 | 9.97 → 8.33 → 8.46 |
| bc_z | 27,747 | 0.92 → 0.30 → 0.27 | 5.71 → 4.73 → 4.33 | 1.80 → 0.48 → 0.27 | 10.47 → 10.03 → 9.79 |
| bridge | 84,617 | 0.89 → 0.31 → 0.28 | 5.86 → 4.94 → 4.48 | 1.82 → 0.51 → 0.30 | 10.44 → 9.46 → 8.71 |
| bridge_ivy | 14,930 | 0.94 → 0.35 → 0.33 | 5.85 → 4.94 → 4.48 | 1.85 → 0.55 → 0.34 | 10.43 → 9.57 → 8.61 |
| droid | 161,916 | 0.84 → 0.25 → 0.22 | 5.79 → 4.82 → 4.49 | 1.78 → 0.43 → 0.23 | 10.43 → 10.10 → 9.83 |
| droid_fail | 32,001 | 0.80 → 0.26 → 0.23 | 5.79 → 4.81 → 4.47 | 1.80 → 0.45 → 0.25 | 9.72 → 8.07 → 7.93 |
| egodex | 10,800 | 1.00 → 0.23 → 0.21 | 6.01 → 5.02 → 4.66 | 1.80 → 0.53 → 0.38 | none |
| epic_kitchens | 10,718 | none | none | 1.82 → 0.74 → 0.62 | none |
| fineart | 58,108 | 0.94 → 0.17 → 0.15 | 5.92 → 4.84 → 4.40 | 1.84 → 0.43 → 0.20 | 10.40 → 10.26 → 10.16 |
| fmb | 20,476 | 0.83 → 0.26 → 0.21 | 5.83 → 4.75 → 4.22 | 1.87 → 0.42 → 0.21 | 10.43 → 10.10 → 9.88 |
| fractal | 112,548 | 0.83 → 0.26 → 0.22 | 5.76 → 4.60 → 3.97 | 1.83 → 0.51 → 0.30 | 10.48 → 9.43 → 8.88 |
| holoassist | 5,430 | none | none | 1.76 → 0.64 → 0.48 | none |
| human1m_real | 34,588 | 0.99 → 0.25 → 0.23 | 5.96 → 5.13 → 4.87 | 1.79 → 0.57 → 0.42 | none |
| human1m_studio | 18,713 | 0.86 → 0.12 → 0.10 | 5.92 → 4.90 → 4.46 | 1.86 → 0.50 → 0.29 | none |
| hydra | 5,003 | 0.78 → 0.31 → 0.29 | 5.81 → 4.90 → 4.53 | 1.79 → 0.47 → 0.27 | 10.44 → 10.28 → 10.04 |
| molmoact_household | 24,932 | 0.76 → 0.24 → 0.20 | 5.83 → 4.77 → 4.22 | 1.84 → 0.52 → 0.29 | 10.49 → 9.87 → 9.28 |
| molmoact_tabletop | 7,600 | 0.75 → 0.27 → 0.24 | 5.82 → 4.88 → 4.40 | 1.83 → 0.55 → 0.37 | 10.46 → 9.77 → 9.13 |
| roboarena_paired | 12,139 | none | none | none | 10.39 → 10.14 → 10.09 |
| robocolosseum_franka | 8,380 | none | none | none | 10.44 → 10.27 → 10.12 |
| robocolosseum_yam | 8,254 | none | none | none | 10.46 → 10.09 → 9.88 |
| so100_v1 | 30,787 | 1.00 → 0.27 → 0.23 | 5.77 → 4.50 → 4.04 | 1.81 → 0.42 → 0.25 | 10.43 → 9.87 → 9.37 |
| so100_v2 | 30,562 | 1.00 → 0.26 → 0.22 | 5.77 → 4.46 → 4.02 | 1.77 → 0.40 → 0.23 | 10.48 → 9.85 → 9.47 |
| so100_v3 | 56,150 | 0.98 → 0.24 → 0.21 | 5.76 → 4.42 → 3.95 | 1.78 → 0.43 → 0.24 | 10.43 → 9.86 → 9.45 |
| soar | 28,453 | none | none | none | 10.42 → 9.94 → 9.71 |
| taco_play | 4,777 | 0.79 → 0.33 → 0.31 | 5.83 → 4.93 → 4.53 | 1.87 → 0.56 → 0.30 | 10.46 → 9.97 → 9.52 |
| yam_abc | 78,517 | 0.94 → 0.20 → 0.18 | 5.93 → 4.98 → 4.64 | 1.79 → 0.47 → 0.30 | 10.39 → 10.28 → 10.17 |
| yam_molmoact | 20,408 | 0.95 → 0.18 → 0.15 | 5.95 → 4.67 → 4.15 | 1.88 → 0.62 → 0.41 | 10.41 → 10.27 → 10.07 |

Flow, FAST and video fall on every source that has them. The value loss falls on every source but one, below.

## To look at before the launch

1. **ArmnetBench's successes get a worse value loss** (10.5 to 11.4, then 11.1) while its failures fall from 10.0 to 8.5. It is the only source that rises. Its failures have twice its share of the draws, and the outcome weights add to that, so the judge may be learning "ArmnetBench means failure". **Cause found on 25 December, after this run:** the outcome weights put 94% of ArmnetBench's value weight on its failures. Both sources now share the balance domain `armnetbench_paired` (about 53%, on simulated draws); no training run has tested it yet.
2. **A slow patch every 180 seconds**: 2 to 5 steps lose about 6 s together, about 4% of the time. The container's CPU use drops then, no process of ours takes over, and our code has no such timer, so the Modal machine is the likely cause; that is not proven. Check for it on the training machine.
3. **Not covered here** (the check before the launch covers the first two, [V2_VERIFY.md](V2_VERIFY.md)): validation (`--val-every 0`), a resume on the 8 GPUs with this code (it passed on 2 small GPUs with the tiny model), pretrained weights, and anything past 3,800 steps.

## Fixed on the way

- **Step texts had no text embedding.** Half of the tracked-hands draws with a step text show it as the instruction, and the ViT head would have had its null vector there without a warning. `text_embed.py` and the loader's check now cover them; `human1m_real` (74,666 texts) and `human1m_studio` (83,841) have their files.
- Losses by source (`--source-losses`), `check_final.py`, and a read pack made on 24 machines in 10 minutes. Putting those 118 GB in place took 15 minutes with the GPUs idle (2 H100-hours). A machine with the stores on local disk does not need it.

The mix cache for this code is on the runs volume (`v2-preflight/long/mix-cache`), with the logs and `final.pt`. Changing the loader's code makes it again.
