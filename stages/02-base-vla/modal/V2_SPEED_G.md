# v2 speed options: the GPU check-list (26 December)

The options of [V2.md](../V2.md), section 6c, are tested on the CPU only. This is what to run when a GPU is free, and what each number has to be before the launch uses an option. Nothing here has been measured yet.

## 1. One 80 GB GPU, about 15 minutes

```
uv run stages/02-base-vla/speed_bench.py --data-root $OPI_DATA
```

Random 4B weights, made-up samples. It needs the Wan VAE's weights and the tokenizer, and writes only its made-up smoke data (`outputs/smoke/data`, and only if that folder is not there). An H100 gives numbers to compare with V2_PREFLIGHT.md, part 2c. An A100 is slower, so compare its arms with each other only.

| Part | Read | Pass |
|---|---|---|
| `encoder` | `ms` and `work_gib` of the four arms | `fuse` with chunks of 32 is the fastest. `max_diff` at most 0.004 (chunks of 32 alone: 0.002; the latents' spread is 0.38), `fallbacks` 0 |
| `steps` | `ms` and `peak_gib`, each option on top of the last | each one saves time; the peaks of the last arms may run out of memory here, because one card holds the whole model and its gradients. That says nothing about 8 GPUs |
| `equality` | losses and gradients against the first arm; the first line is that arm's own second run | "today": like that second run. The arms with `--no-expert-checkpointing` and `--lm-checkpoint-skip`: no further off than the arm before them. `--fuse-vision`: about 0.85% in the gradients, as in part 2c |
| `attention` | `padded` against `packed`, ms a layer | times 36, the most that the variable-length form can save. Under 30 ms in all: forget it |

## 2. 8 x H100, about 1 hour

All arms start from one checkpoint, so they train on the same draws from the same weights. The new flags may change at a resume.

**The base.** The launch command (V2.md, section 6b) with `--steps 750000`, `--init none`, `--run-id speed-base`, and `--log-every 1 --val-every 0 --ckpt-every-min 100000 --no-publish --stop-at 210`. Step 200 unfreezes the LM and the vision encoder, so the save at step 210 holds every Adam moment. Copy the run's folder once per arm (94 GB each), or run the arms one after another from the same copy.

**The arms**, each a resume from step 210 to 260 (`--stop-at 260`) with `--profile-from 240 --profile-steps 10`:

| Arm | Adds |
|---|---|
| A | nothing |
| B | `--balance-ranks 1` |
| C | B, `--no-expert-checkpointing --lm-checkpoint-skip 8` |
| D | C, `--fuse-encoder 1 --video-encode-chunk 32 --fuse-vision 1` |
| E, if C peaks under 70 GiB | D with `--lm-checkpoint-skip 10` |

**What to time**

- `step_s` in the log, steps 221 to 239 (the first steps compile; the profiled ones are slower). Compare the same step numbers, and steps with and without image-text apart (1 in 8). Give the median and the mean.
- The profile's rows (`<out>/profile.json`): "LM backward" and the action expert's rows (C), the video encoder and SigLIP (D), "data wait" (all: pinning must not raise it).
- The profile's list of waits: the line that read the advantages (`v2.py`, `robot_loss`) must be gone from all arms.
- The log line "ranks balanced by estimated cost" (B): about 1.10x before and under 1.03x after. If "before" is under 1.05x on the real mix, B saves half of the estimate or less. Its CPU time should be under 10 ms a step.
- `nvidia-smi` utilisation of the 8 GPUs: closer together in B than in A.

**Memory to watch**

- The highest peak of the 8 GPUs (in the log). Expected [est]: A about 41 GiB, C about 67, E about 70.
- `nvidia-smi` as well: the allocator has held 5 to 10 GiB more than the peak. **Stop at 76 GiB in use**, and take `--lm-checkpoint-skip 4` instead.
- The peak follows the longest batch, and 50 steps do not meet the longest one. Before the launch, run the chosen arm for 1,000 steps and check that the peak stays under 74 GiB. A validation (`--val-every`) should run once as well: GPU 0 then holds every gathered unit.

**The same losses over 50 steps**

1. A, then A again: how far two runs of the same code are apart (within 1% over 30 steps in V2_VERIFY.md). This is the yardstick for everything below.
2. With `--deterministic`, 5 steps are enough: C without `--balance-ranks` against A. Step 211's losses must agree to every digit (the forward pass is the same function), and later steps to about 1e-3. Not bit for bit: the compiler fuses a kept layer in another way than a recomputed one.
3. B against A, step 211: `fast`, `reason`, `vit` and `text` agree to about 1e-3, since they draw no noise and the samples are the same. `value` agrees up to the few negatives that borrow another row. `flow`, `video` and `selfflow` differ by their noise: compare their means over the 50 steps, which must be within the spread of A against a run with another `--seed`.
4. D against C: every loss within the yardstick of 1.
5. No arm logs a step left out (`steps_left_out`) or a float32 fallback of the encoder (`video_fallbacks`).
6. B, stopped at step 230 with a SIGTERM and resumed: step 231 logs the losses of the run that was not stopped.

## 3. Then

Put the measured numbers in V2.md, section 6c, and the options that passed in the launch command of section 6b. Build the mix cache again first: `v2_frames.py` changed, and the cache's name covers it.
