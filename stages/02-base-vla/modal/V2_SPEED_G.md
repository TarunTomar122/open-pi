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
| C | B, `--lm-checkpoint-skip 4` |
| D, the launch | C, `--fuse-encoder 1 --video-encode-chunk 32` |

**D is the one flag list for the launch:** `--balance-ranks 1 --lm-checkpoint-skip 4 --fuse-encoder 1 --video-encode-chunk 32`. No `--no-expert-checkpointing`: since two-arm samples have two wrist views (26 December) it does not fit with skip 4, 77.1 GiB on the average micro-batch of one H100 and out of memory on the heaviest ([V2.md](../V2.md), section 5e). `--fuse-vision` stays 0: it saves 22 ms for the largest numerical change (measured below).

**What to time**

- `step_s` in the log, steps 221 to 239 (the first steps compile; the profiled ones are slower). Compare the same step numbers, and steps with and without image-text apart (1 in 4 since 28 December, 1 in 8 before). Give the median and the mean.
- The profile's rows (`<out>/profile.json`): "LM backward" (C), the video encoder (D), "data wait" (all: pinning must not raise it).
- The profile's list of waits: the line that read the advantages (`v2.py`, `robot_loss`) must be gone from all arms.
- The log line "ranks balanced by estimated cost" (B): about 1.10x before and under 1.03x after. If "before" is under 1.05x on the real mix, B saves half of the estimate or less. Its CPU time should be under 10 ms a step.
- `nvidia-smi` utilisation of the 8 GPUs: closer together in B than in A.

**Memory to watch**

- The highest peak of the 8 GPUs (in the log). Expected [est]: A about 56 GiB, C and D 64 to 67.
- `nvidia-smi` as well: the allocator has held 5 to 10 GiB more than the peak. **Stop at 76 GiB in use.**
- The peak follows the longest batch, and 50 steps do not meet the longest one. So check the first 1,000 steps and one validation (`--val-every`; GPU 0 then holds every gathered unit) on the 8 GPUs. If the peak is over 74 GiB, go on with `--lm-checkpoint-skip 0`.

**The same losses over 50 steps**

1. A, then A again: how far two runs of the same code are apart (within 1% over 30 steps in V2_VERIFY.md). This is the yardstick for everything below.
2. With `--deterministic`, 5 steps are enough: C without `--balance-ranks` against A. Step 211's losses must agree to every digit (the forward pass is the same function), and later steps to about 1e-3. Not bit for bit: the compiler fuses a kept layer in another way than a recomputed one.
3. B against A, step 211: `fast`, `reason`, `vit` and `text` agree to about 1e-3, since they draw no noise and the samples are the same. `value` agrees up to the few negatives that borrow another row. `flow`, `video` and `selfflow` differ by their noise: compare their means over the 50 steps, which must be within the spread of A against a run with another `--seed`.
4. D against C: every loss within the yardstick of 1.
5. No arm logs a step left out (`steps_left_out`) or a float32 fallback of the encoder (`video_fallbacks`).
6. B, stopped at step 230 with a SIGTERM and resumed: step 231 logs the losses of the run that was not stopped.

## 3. Then

Put the measured numbers in V2.md, section 6c, and the options that passed in the launch command of section 6b. Build the mix cache again first: `v2_frames.py` changed, and the cache's name covers it.

## Measured, part 1 (26 December)

One 141 GB card on the university cluster, code f6950bc, about 7 minutes of GPU time. Not like for like with the H100 numbers of V2_PREFLIGHT.md, part 2c; compare the arms with each other.

**Encoder** (96 frames): fused with chunks of 32 is fastest, 39.5 ms against 145.5 ms unfused with chunks of 8; `max_diff` 0.0039, 0 fallbacks. Pass. The first fused call compiles for about 24 s. The equality part uses stored latents, so it does not test the fused encoder: arm D of part 2 has to.

**Steps** (32 rows, 14,557 real tokens), each option on top of the last:

| Arm | ms | peak GiB |
|---|---|---|
| today | 1,400.2 | 46.85 |
| `--fuse-encoder 1 --video-encode-chunk 32` | 1,301.8 | 46.85 |
| `--fuse-vision 1` | 1,279.3 | 46.41 |
| `--no-expert-checkpointing` | 1,243.5 | 62.21 |
| `--lm-checkpoint-skip 4` | 1,225.8 | 69.62 |
| skip 8 instead | 1,205.7 | 77.04 |
| skip 10 instead | 1,195.8 | 80.74 |

Reading the advantages later saves nothing measurable on one GPU (1.6 ms).

**Equality** against the first arm: today's arm is as close as the first arm's own second run (losses identical; gradients LM 0.36%, vision 0.39%, expert 0.15%). `--fuse-vision` moves the gradients to about 1.0% (largest: fast_embed 2.2%, state_lm 1.9%, vit_head 1.8%), a little over the expected 0.85%. The arms after it add nothing (within 0.1 points), losses within 1.3e-4.

**Attention:** padded 7.6 ms a layer, packed 3.8 ms; at most about 137 ms a step over 36 layers, over the 30 ms bar. The variable-length form is not built.

**Balance** (simulated, no GPU): slowest rank 1.101x the mean before, 1.010x after, about 115 ms a step.

**For part 2 and the launch:** `--balance-ranks 1 --lm-checkpoint-skip 4 --fuse-encoder 1 --video-encode-chunk 32`, arm D above. These measurements were made with stitched wrist pictures. With two wrist views `--no-expert-checkpointing` no longer fits beside skip 4, and skip 8 alone reaches 76.3 GiB on the heaviest micro-batch, so neither is in the list. `--fuse-vision` saves 22 ms for the largest numerical change: off.

## 4. The flags of section 6d (26 December, not run yet)

**One GPU, a minute:** `speed_bench.py --part experts`. `flash_attention_takes_it` must be true, and "no mask tensor" faster than "boolean mask" for both experts. The relative differences are bf16 rounding, about 0.01. `--part balance` needs no GPU and shows what `--sort-buckets` should do to the padding.

**8 GPUs:** the arms of part 2, each a resume from the same checkpoint, one flag on top of the last: `--fused-adamw`, `--prefetch-fsdp 1`, `--device-prefetch 1`, `--fast-experts 1`, `--sort-buckets 1`.

| Read | Pass |
|---|---|
| Losses of the first steps with `--deterministic` and `--prefetch-fsdp 1 --device-prefetch 1` against the same run without | the same digits. This is the one check of the CUDA streams, which the CPU tests cannot make. If a digit differs, leave the flag off |
| The start-up line "fast experts" | "FlashAttention takes it", and a difference of 0.05 at most |
| The start-up line "shares sorted by length" | tokens fill 75% or more, the slowest GPU at most 1.05x the mean, under 15 ms of CPU |
| `fast`, `reason`, `vit`, `value` of the first step with `--sort-buckets 1` against `--balance-ranks 1` | within 1e-3: none of them draws noise, and the negatives are the same |
| `flow`, `video`, `selfflow` | other noise: the means over 50 steps within the spread of two seeds |
| `peak_gib` over 1,000 steps with `--sort-buckets 1` | under 74 GiB; the GPU with the most rows and the one with the longest take turns at the peak |
| `data_wait_s` with `--device-prefetch 1` | lower than without |

**The memory cap.** `--sort-buckets-cap` is 1.5 by default: at most 48 rows on a GPU at 32 a GPU. Before the run, force the worst case: 20 steps with `OPI_TEST_FULL_BUCKET=1`, which gives one GPU 48 of the longest rows in every step. If `peak_gib` stays under 74, the run should stay under it too, though 20 steps may miss the very longest rows, and linked pairs can push a GPU past the cap (the log then says so once). If not, lower the cap (1.25) or `--lm-checkpoint-skip`.

## 5. The flags of section 6e (26 December, not run yet)

**One GPU, any card:** `speed_bench.py --part c1 --data-root $OPI_DATA`. The arms go on top of one another from the launch's flags. Read:

- `varlen_works`: true. If false, `varlen` says why, and the arm is left out.
- "equality" of every arm against the first: losses within 1e-3 and gradients within about 0.01, which is bf16 rounding. The two-backward arm at the same skip should show 0 or the first arm's own yardstick.
- `peak_gib`: `--two-backward 1` lowers it at the same skip. The bench holds no optimiser state and no FSDP shards, so leave 10 GiB free on the card for them and for the allocator.
- `ms`: what each flag saves. The encoder's arm says little here: it fills the gaps that waiting for other GPUs leaves, and one GPU has none.

**8 GPUs:** part 4 first. Then each arm a resume from the same checkpoint, one flag on top of the last, with `--quality-start` past `--steps` as in the launch:

`--two-backward 1`, `--sparse-last-lm 1`, `--varlen-lm 1`, `--wan-prefetch 1`, `--lm-checkpoint-skip auto`, then `--parallel-val 1 --async-save 1` with one validation and two saves.

| Read | Pass |
|---|---|
| `--deterministic`, 5 steps: `--two-backward 1` against without | the same digits. If a digit differs, look at the order of FSDP's messages first |
| The same for `--sparse-last-lm 1` | within 1e-5 at the first step (the last layer is compiled apart from the others) |
| The start-up line of `--varlen-lm 1` | "varlen LM: attention on the list of tokens, without padding", with a difference under 0.05. A WARNING there means that the run keeps the padded call: leave the flag off |
| `fast`, `reason`, `vit`, `value` of the first step with `--varlen-lm 1` | within 1e-3 of the run without it |
| `--deterministic`, 5 steps: `--wan-prefetch 1` against `--device-prefetch 1` alone | the same digits. This is the one check of the encoder on the second CUDA stream. If a digit differs, leave the flag off |
| `peak_gib` with `--wan-prefetch 1` | the encoder's working memory now comes on top of the step's peak: about 3 GB at `--video-encode-chunk 8`, up to 13 GB at 32. On an 80 GB card start with 8 |
| `video_fallbacks` | 0, as without the flag |
| The line "--lm-checkpoint-skip auto" | on 80 GB: 4, or 10 with `--two-backward 1`. On 141 GB: 28, 32 with `--sort-buckets 1`, 36 with `--two-backward 1`. On 180 GB: 36. The table is an estimate and does not count `--wan-prefetch`: read `peak_gib` over 1,000 steps, and give a number instead if less than 6 GiB is left |
| The profile (`--profile-from`) with `--two-backward 1` | "backward, rest" twice a step; the first ends before "action expert forward" begins |
| `val_detail` at one step with `--parallel-val 1` and without | the same digits up to the GPU's own rounding, `robot_seconds` and `gate_seconds` about an eighth |
| `compare_ckpts.py` on two runs with `--deterministic`, with and without `--async-save 1` | the same numbers. Then `step_s` of the steps after a save: at most a few percent slower while the thread writes |
| A SIGTERM right after a save has begun, then a resume | the log says "stopping at step N", and the resume starts from N |

**The job's card.** (Since 28 December the launch asks for `"H100!"`, the rehearsal's card, and pins `--lm-checkpoint-skip 4`, what `auto` chose there. What follows is the earlier advice.) Ask Modal for `"H100"` and not `"H100!"`: it may then run the job on the next card up, with 141 GB, which its GPU page says does not change the price, and `--lm-checkpoint-skip auto` takes the count from the memory it finds at each start. The apps here still ask for `"H100!"`, since a check-list needs to know its card.
