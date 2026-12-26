# The paired check of five v2 flags (V2.md, section 5k): results, 26 December

Three flags could be judged in a short run; `--decay-to` and `--eval-ema` were not tested. Eight arms of 2,000 steps, batch 64, on one 71 GB GPU slice, code 5212d96 plus this folder. The model is the 1.7B with the v2 recipe, from v1's stage 2a. The data is Bridge only, with cached latents, image-text mix `2b`. So the numbers give the direction of an effect, not its size at launch.

A = the defaults before 26 December (`--text-weight 0.3 --reason-split 0.5 0.25 0.25`; the v2 recipe has 0.6 and 0.65 0.30 0.05 since, from this check). B = `--video-motion-weight 1.5 --reason-split 0.65 0.30 0.05 --text-weight 0.6`. Motion, split and text = one of them alone. Each entry is the arm minus A of the same seed.

**Validation at step 2,000**

| Term | A, seed 0 | A again | B | B, seed 1 | Motion | Split | Text |
|---|---|---|---|---|---|---|---|
| Action flow | 0.2837 | +0.0006 | -0.0006 | -0.0003 | -0.0006 | +0.0013 | -0.0006 |
| Chunk MSE | 0.1575 | +0.0032 | +0.0026 | -0.0010 | +0.0007 | +0.0034 | +0.0026 |
| FAST | 4.0884 | +0.0077 | +0.0130 | +0.0024 | -0.0163 | -0.0122 | +0.0040 |
| Reasoning text | 0.5449 | +0.0019 | -0.0090 | -0.0105 | +0.0016 | -0.0114 | -0.0004 |
| Image-text | 0.8460 | -0.0039 | -0.0131 | -0.0084 | +0.0006 | -0.0042 | -0.0102 |
| Value | 7.1745 | +0.0294 | -0.0048 | -0.0148 | -0.0182 | +0.0093 | +0.0057 |
| Video, moving patches | 0.8041 | +0.0118 | +0.0107 | -0.0142 | +0.0274 | +0.0050 | +0.0204 |

**Training, the mean over steps 660 to 2,000**

| Term | A, seed 0 | A again | B | B, seed 1 | Motion | Split | Text |
|---|---|---|---|---|---|---|---|
| Action flow | 0.3303 | +0.0002 | -0.0012 | -0.0018 | +0.0006 | -0.0018 | +0.0016 |
| FAST | 4.4204 | +0.0148 | +0.0205 | +0.0006 | -0.0210 | -0.0124 | +0.0042 |
| Image-text | 0.9557 | +0.0005 | -0.0184 | -0.0186 | +0.0014 | -0.0012 | -0.0166 |
| Value | 8.9064 | -0.0016 | -0.0773 | -0.0765 | -0.0222 | -0.0545 | -0.0058 |
| Video, all patches, unweighted | 0.6122 | -0.0008 | +0.0554 | +0.0522 | +0.0661 | -0.0000 | +0.0161 |

How much worse the moving patches are predicted with another sample's actions (`moving_swapped` - `moving_true`): 0.023, 0.027 and 0.028 in the three runs with the motion weight; 0.001, 0.007, 0.009, 0.014 and 0.017 in the five without. We chose this comparison after seeing the data.

- One repeat understates the noise. The motion weight cannot reach the language model, yet FAST moved by 0.02 in that arm.
- Validation always writes the full reasoning text. How well the model acts without text was not measured, and the new split trains that case less.
- Held-out image-text loss rises from 0.79 at the start in every arm; with the higher weight it rises less.

Run again: `sbatch run.sbatch`, then `compare.py`.
