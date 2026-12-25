# v2 pre-flight on 8 x H100 (24 December)

The real v2 recipe (Qwen3-4B, `--recipe v2`, the full mix with reasoning text and wrist views, FSDP2, batch 256 = 8 x 32) ran for 220 steps on 8 x H100 80 GB on Modal, to measure start-up, memory, speed and the loader before the 14-day run. Weights were random (`--init none`), so the losses mean nothing. `v2_preflight.py` is the app; the helpers are `v2_stage_reads.py` (copies the bytes a run will read to the local disk), `v2_loader_bench.py` and `v2_serve_bench.py`. The data volume was mounted read-only.

Order of the runs: the loader on CPU, then 2 x L4 with the tiny model on the full stores (stop and resume), then 1 x H100 with the 4B model (6 steps and the serving benchmark), then 8 x H100. One 8-GPU attempt landed on a newer GPU type (Modal may move an `"H100"` job to one unless it asks for `"H100!"`), one crashed on a bug (below), and the measured run is the third.

## Results

| What | Measured on 8 x H100 |
|---|---|
| Start-up, container to first step | about 3.3 minutes: mix cache copied 13 s, the run's reads copied to local disk 19 s, then 161 s in train.py to the end of step 1 (the mix from its cache 18 s, the 64-frame latent check, the model, FSDP2, the first step 25 s) |
| Start-up without the mix cache | the mix alone takes 7 to 10 minutes to build (430 to 575 s for train, 25 to 48 s for validation) on a 32-CPU machine |
| Peak memory per GPU (`max_memory_allocated`) | **49.3 GiB** before step 200, **52.1 GiB** after the LM and vision encoder unfreeze (steps 201 to 210, Adam moments present); `nvidia-smi` showed at most 57 GiB in use. The 70.3 GiB of the 1-GPU run was the whole model on one card, nothing sharded; this is the number that matters |
| Time per step, evaluation EMA on the GPUs | **7.23 s** (steps 2 to 199), **7.30 s** after the unfreeze (steps 202 to 210). Step 201 took 13 s once |
| Time per step, evaluation EMA on the CPU (the default) | 7.25 s on nine of ten steps and **39.9 s on every tenth**: the update took 32.4 s, so **about 10.5 s** a step on average |
| EMA update | 0.02 s on the GPUs, 32.4 s on the CPU |
| Samples a second | **35 robot + 35 image-text** a second (256 + 256 per 7.3 s); the log's "71 samples/s" counts both |
| Launch guard | every source at 1.00x its target, in the main mix and the cool-down mix; "no share is too high" |
| GPU utilisation (`nvidia-smi`, 1 Hz, steps 2 to 199) | **92.7%** on average, median 100%, 5.5% of samples under 50%; all 8 GPUs within 92 to 94%; 561 W on average |
| Does the loader keep up? | yes: the slowest GPU waited **0.13 s a step** for data on average, 0.4 s at most, with 4 workers per stream per GPU and the reads on local disk. From the Modal volume directly it does not: 38 to 44 robot samples a second with 24 to 48 workers (local disk: 169 / 416 / 582 with 8 / 16 / 32 workers) |
| Sharded save at step 210 | about 42 s; 93.5 GB on the local disk (14.4 GB on rank 0, 11.3 GB on each other rank) |
| Resume from it | resumed on 8 GPUs, 123 s from start to the first step; steps 211 to 220 ran at the same 7.25 s; the cool-down mix switched on at step 220 |

On the newer GPUs (side note, the first attempt, steps 2 to 75, EMA on the CPU): 6.47 s a step on the nine of ten steps without the EMA update, about 12% faster than H100, and 46.8 GiB peak (no EMA copy on the GPU).

The real recipe is about 3.4 times slower per sample than the 2-GPU smoke test (V2_SMOKE.md: about 2 s per micro-batch of 32, projected 117 to 124 robot samples a second on 8), and uses more memory (49 against a projected 31 GiB). That test had no reasoning text, no wrist views and the loader's default options. The 1-GPU run here took 5.3 to 6.8 s for one micro-batch with nothing sharded, so most of the time is compute, not FSDP. The likely causes are the longer sequences (a second camera on 57% of draws, reasoning text on 25%) and padding each micro-batch to its longest sample; Part 2b below profiles it.

## 14 days on 8 x H100

At 7.3 s a step with the EMA on the GPUs, and 97% of the time training (restarts and saves): **about 161,000 steps** (494 an hour), 41 M robot rows drawn. With the EMA on the CPU it would be about 112,000 steps. Each step draws 128 rows and their 128 TD partners (the row 0.8 s later in the same episode), so a source is seen half as many times as fresh draws as the table says. The cool-down's mix is used for the last 12%.

| Source | Share (main mix) | Rows | Passes in 14 days |
|---|---|---|---|
| droid_fail | 4.00% | 273,460 | 5.5 |
| bridge_ivy | 1.50% | 121,783 | 5.2 |
| armnetbench | 0.50% | 59,334 | 3.6 |
| molmoact_household | 2.50% | 317,786 | 3.3 |
| robocolosseum_yam | 1.00% | 116,110 | 3.3 |
| bridge | 8.50% | 1,150,027 | 3.1 |
| taco_play | 0.50% | 67,597 | 3.1 |
| so100_v1, so100_v2 | 3.00% each | 466k, 476k | 2.7 |
| molmoact_tabletop | 0.75% | 121,094 | 2.6 |
| roboarena_paired | 1.50% | 244,445 | 2.3 |
| armnetbench_fail | 1.00% | 194,508 | 1.9 |
| fmb | 2.00% | 451,904 | 1.9 |
| so100_v3 | 5.50% | 1,488,195 | 1.6 |
| epic_kitchens | 3.00% | 816,525 | 1.4 |
| fractal | 11.25% | 3,545,586 | 1.3 |
| hydra | 0.50% | 161,483 | 1.3 |
| soar | 3.50% | 1,076,302 | 1.2 |
| droid | 15.75% | 6,132,776 | 1.1 |
| yam_molmoact, robocolosseum_franka, holoassist | 1 to 2% | 0.4 to 0.9 M | 0.9 to 1.0 |
| egodex | 5.00% | 2,232,198 | 0.8 |
| bc_z | 2.75% | 2,356,009 | 0.5 |
| agibot | 5.00% | 5,778,529 | 0.4 |
| fineart | 5.50% | 7,602,773 | 0.3 |
| yam_abc | 7.50% | 14,836,742 | 0.2 |

The image-text stream was 256 examples on every step, at weight 0.1. The recipe now takes an image-text batch on every 4th step (`--text-ratio 0.25`) and draws it with the `2b-v2` mix, whose spatial bucket adds RefSpatial's 2D part to VSR and CLEVR. Passes over 161,000 steps (`v2_imagetext_pool.py::passes`, counted on the full data):

| Bucket | Share | Records before | Passes before | Records now | Passes now |
|---|---|---|---|---|---|
| bridge_grounding | 40% | 2,219,701 | 7.4 | 2,219,701 | 1.9 |
| robot_grounding | 20% | 196,349 | 42.0 | 196,349 | 10.5 |
| spatial (small before, large now) | 15% | 28,397 | **217.7** | 483,790 | **3.2** |
| vqa | 13% | 112,426 | 47.7 | 112,426 | 11.9 |
| captions | 12% | 199,829 | 24.7 | 199,829 | 6.2 |

With the ratio alone, the small spatial bucket would still be seen 54 times. The speeds and the memory above were measured with image-text on every step; steps without it are shorter, so 161,000 steps is now a low estimate. The loss weight on the steps that have image-text is now 0.3 (it was 0.1), so its pull over the run is about three quarters of what it was, not a quarter.

## Part 2b: a faster step (24 December, later)

The step above was 3.4 times slower per sample than the smoke test, so we profiled it and removed what was wasted. On the same 8 x H100 the recipe went from **5.46 s to 2.47 s a step** (steps 17 to 199, evaluation EMA on the GPUs), and to **2.54 s** after the LM and the vision encoder unfreeze at step 200. Both numbers have image-text on every 4th step; the 7.3 s above had it on every step.

| 8 x H100, seconds a step | Before | Now |
|---|---|---|
| Steps without image-text | 4.87 | 2.25 |
| Steps with image-text (1 in 4) | 7.21 | 3.14, 3.43 after the unfreeze |
| Mean | 5.46 | 2.47, **2.54** after the unfreeze |
| Peak memory per GPU | 48.5 GiB (25 steps) | 42 GiB, 47 GiB after the unfreeze |
| 14 days at 97% training time | about 215,000 steps | **about 462,000 steps** |

At 462,000 steps every number of passes in the tables above is about 2.9 times higher (Bridge 9, the small VQA bucket 34), so the length of the run and the mix need another look before the launch.

### Where the time went

GPU milliseconds a step on 2 x H100, one micro-batch of 32 robot samples per GPU, measured with CUDA events (`train.py --profile-from N`, `step_profile.py`). The image-text rows are averages over all steps. The "before" column has the vision encoder still frozen; "now" trains it. The last column is 8 x H100 after the unfreeze, steps 222 to 241.

| Part | Before (2 GPUs) | Now (2 GPUs) | Now (8 GPUs) |
|---|---|---|---|
| LM backward | 1,904 | 656 | 713 |
| LM forward, policy | 585 | 221 | 218 |
| LM forward, value prefix (no gradient) | 555 | 226 | 243 |
| Action expert, forward and backward | 513 | 222 | 228 |
| Image-text: LM, forward and backward | 450 | 164 | 165 |
| Value expert, forward and backward, and its slow copy | 226 | 95 | 111 |
| Wan video encoder | 127 | 124 | 128 |
| Self-flow teacher | 98 | 31 | 32 |
| SigLIP, main, wrist and past frames, forward | 80 | 96 | 104 |
| SigLIP backward | 0 (frozen) | 74 | 86 |
| Optimizer, clip, EMAs | 62 | 94 | 154 (with the evaluation EMA) |
| Flow and video terms, everything else | 136 | 140 | 298 |
| Waiting for data | 17 | 34 | 52 |
| **Whole step** | **4,753** | **about 2,180** | **2,532** |

The "now" run on 2 GPUs held one step that compiled a new version of a layer (4.6 s); that is left out of the table. FSDP's transfers took 218 ms before and 528 ms now on 2 GPUs (the vision encoder's gradients are new), of which 48 and 106 ms ran with no computation beside them.

### What was wrong, and the fixes

1. **Padding.** Only 69% of the tokens in a robot micro-batch were real (487 of 703 per row), 72% in the value prefix and 66% in the image-text batches (480 micro-batches counted). The LM now runs the real tokens end to end as one list and goes back to the padded layout only inside the attention (`fast_lm.py`, `--pack`, on with `--recipe v2`). Without a padding mask the attention also uses the faster FlashAttention kernel. We did not bucket by length or split reasoning and wrist batches: that would change which samples share a batch, and there is no padding left to save.
2. **Hundreds of small operations per layer** (norms, rotations, gates, dtype casts) took as long as the matrix products. `torch.compile` now fuses them in the LM's and the experts' layers (`--fuse`, on with `--pack` on a GPU). The first step takes about 110 s, and a few of the first 30 steps compile again for a new shape (7 to 19 s each).
3. **212 waits of the CPU for the GPU in every step**, now 20. 78 came from one line that copied the same row numbers to the GPU once per layer (`v2._rows`), the others from counts read one by one, masks used as indices, the perturbed-action edits done from GPU tensors, and objects gathered over the GPUs. The counts and places now come from the batch while it is still on the CPU (`vla.host_parts`), the logs' sums are read once per micro-batch, and the GPUs exchange small numbers over the CPU. The waits that remain: 9 or 10 in the video encoder's chunks, one for the advantages (the quality token needs them), and the gradient norms.
4. **The two experts were 36 tiny FSDP units each**, so the CPU spent its time gathering them one layer at a time while the GPU stood idle. Each expert is now one unit. The checkpoint format is the same.

Python loops over samples are left in the perturbed-action negatives (2 to 3 ms) and the image token layout (under 10 ms); neither is worth changing.

### What stays the same

The losses, the draws and the gradients do not change beyond rounding. `test_v2.py::test_packed_lm` compares every loss, count and gradient of a mixed batch between the old path, the new one, the new one with recomputation and the compiled one. `test_v2_old_behaviour` still matches the old code bit for bit with `--pack 0`. `test_multigpu.py` passes with the experts as one unit.

### Merged since the measurements

`v2-preflight` now also holds two changes that the runs above did not have:

- **Text embeddings for every source** (`stages/06-v2-data/text_embed.py`), and the image-text loss weight of 0.3.
- **Clean actions for the video tokens** (`--video-clean-actions 0.5`, `--video-blind-text 0.5`; [V2.md](../V2.md), section 5h), with video targets 0.8 and 1.6 s ahead.

Both work with `--pack` and `--fuse`: `test_v2.py::test_packed_video` gets the same losses, counts and gradients with and without them. The action expert now has 208 tokens per sample instead of 200, so the speeds and the memory above should change little, but they were not measured again.

### Tried and not used

- **No recomputation in the action expert**: 14 GiB more, and the 2-GPU run came to the edge of its 80 GB. Keeping the activations of 10 LM layers as well ran out of memory.
- **Compiling with the checkpoint outside the compiled function**: the backward pass can pick another compiled version than the forward pass did, and torch stops with a `CheckpointError`. The checkpoint is inside now.

A crash on one GPU used to hang the whole job, because closing the process group waits for the others. The error is now printed and the job ends. The app also ends a crashed run's leftover helper processes, which had kept a container waiting.

### For the launch

- `--recipe v2` turns all of this on. `--pack 0` is the old path.
- The loader has to give about 101 robot samples a second now (256 per 2.54 s). It gave 640 with 24 workers from local disk, and the slowest GPU waited 0.05 s a step.
- The stored mix cache and read pack were made for the code before the merge above. The loader has changed since (text embeddings, other target frames), so both must be made again before the next run.
- Done on the merged code: [V2_STABILITY.md](V2_STABILITY.md), three hours of the whole recipe (2.69 s a step, 47.9 GiB).
- Not measured: the speed over hours, and compiled versions for rare batch shapes that 300 steps did not meet.

## Part 2c: the second LM pass (25 December)

Measured on one H100 with the real 4B shapes and random weights (`v2_step_bench.py`): a micro-batch of 32 made-up samples (15,643 real tokens), Wan encoder, forward and backward pass. FSDP, the optimiser, the loader and image-text are not in it, so the shares of a whole step on 8 GPUs are smaller.

| Change, one on top of the other | ms a step | Peak GiB |
|---|---|---|
| Before | 1,713 | 54.3 |
| One LM pass while the quality token is off (`v2.Trainer.one_lm_pass`) | 1,521 | 47.0 |
| Word logits written in place | 1,520 | 47.0 |
| Encoder: one finite check for all chunks, no device sync | 1,515 | 47.0 |
| `--video-encode-chunk 32` (default 8) | 1,503 | 47.0 |
| `--fuse-vision 1` (default 0) | 1,484 | 46.5 |

The gradient norms of the clip, on an eighth of the model's 1,786 gradients: 31.1 ms before, 4.1 ms with `torch._foreach_norm`. One 2,048-token piece of the word loss: 18.8 ms before, 16.8 ms now.

Up to the encoder's default chunk, every loss was the old path's bit for bit, and the gradients differed from the old path's as much as two runs of the old path do (0.3% of the LM's gradient norm; the backward pass is not deterministic on the GPU). Chunks of 32 move a latent by 0.002 at most (their standard deviation is 0.38). With those and the compiled SigLIP the gradients differ by about 0.85%, which is bf16 rounding.

With `--quality-start` at or past `--steps`, the advantage buffer stays empty: it held up to 171 MB per process, 48 MB of it in each rank's save.

## Serving on 1 x H100

`sim_server.Policy.act_v2`, one action chunk (8 steps) per call, batch 1, 30 timed calls after warm-up, float32 weights unless noted. The 8-GPU run left no `final.pt` (below), so these are on the random weights of the 1-GPU run. The time does not depend on the weight values, except for the subtask text, whose length the weights decide.

| Setting | ms per chunk (p95) |
|---|---|
| As the server runs it (value expert scores the chunk, clean video latent of the current frame) | **448** (451) |
| No value expert | 393 (406) |
| No clean video latent | 373 (383) |
| Neither | **313** (316) |
| Best of 8, picked by the value expert | 464 (466) |
| bfloat16 weights, as served / neither | 470 / 333 |
| Without the wrist view | about 10 ms more in each setting (457, 401, 381, 323) |
| Adaptive ensembling (CPU, per call) | 0.13 ms |
| The model writes the subtask first | 11,714 (400 tokens, the cap: random weights never stop) |

Adaptive ensembling (horizon 7) wants a new chunk at every control step. At 5 frames a second that is 200 ms, and even the fastest setting takes 313 ms, so a robot would run at about 2.2 steps a second as served (3.2 with neither expert), or would have to ask for a new chunk only every second or third step.

The subtask cost about 28 ms a token (11.7 s for 400 tokens, minus the chunk). It should be written once per subtask, not once per chunk, as in pi0.5: a subtask such as "pick up the red cup" is about 10 to 20 tokens, 0.3 to 0.6 s, and lasts several seconds of control. If it is written every 5 s, it costs about 0.06 to 0.12 s per second of control (6 to 12% of the time) when it blocks, and nearly nothing if it is written alongside the action calls. Writing it before every chunk is not usable on a robot.

## Bugs found and fixed (with tests)

1. **`--eval-ema-device model` crashed on the first update** ("found at least two devices, cuda:0 and cpu"). The device came in as `cuda` while the parameters sit on `cuda:0`; those compare unequal, so the update took the CPU staging path. It now compares the copy's own device. Test: `test_stage2.py::test_eval_ema_device_name` (`cpu:0` against `cpu`; fails before the fix). Checked on 2 x L4 with two processes through a stop and resume, and on 8 x H100.
2. **`test_split_clip` failed after the new timing fields** (`step_s`, `data_wait_s`) were added to the log: it compares two runs' logs and now leaves those out, as it did `time`.
3. **The mix cache's fingerprint missed stores reached through links**: Python 3.12's `glob("**")` does not follow linked folders. Test: `test_v2.py::test_mix_cache`.

## Changes for the long run

- **Start-up cache** (`stages/06-v2-data/mix_cache.py`): set `OPI_V2_MIX_CACHE=<folder>` and the mix is built once (7 to 10 minutes) and loaded in about 16 s afterwards, by every process from one mapped file. The fingerprint covers the split, the arguments, the `OPI_V2_*` settings, the loader code and the stores' file names, sizes and times; any change rebuilds it.
- **Faster mix build** (`v2_frames.py`): shard tables read 8 at a time, the still-chunk test vectorised.
- **Log**: `step_s`, `data_wait_s` (the slowest GPU's wait) and `peak_gib` as the highest over all GPUs (it was GPU 0's).
- **Launch with `--eval-ema-device model`**: 0.02 s instead of 32 s per update, about 30% more steps in 14 days, and about 2.5 GB more per GPU on 8.
- **The stores must be on local disk** on the training machine; read from a network volume the loader gives a third of what 8 GPUs need.

## Not tested

- More than 20 steps after the unfreeze, so the learning rate was still near zero; memory after step 500 at full rate and with long reasoning texts in one batch.
- Serving on trained weights. (Part 2b's run went through the cool-down from step 264 to 300 and wrote `final.pt`; that file was not kept.)
- The quality path (q stays 0 before step 3,000), validation (`--val-every 0`), and checkpoint saves on a schedule.
- Run-to-run speed over hours: only 220 steps (300 in Part 2b).

## For the A/B runs

- On 8 x H100: 7.3 s a step, about **490 steps an hour** after about 3.5 minutes of start-up (with the cache and local reads); with the EMA on the CPU, about 340. With fewer GPUs each GPU runs 8 / N micro-batches a step: about 245 steps an hour on 4 and 120 on 2 (estimates from the 1-GPU micro-batch time, not measured). On 1 GPU the whole model and a GPU EMA copy do not fit in 80 GB; use the CPU EMA there.
- The runs here were measured before the value-only sets lost the spike rule (merged afterwards). That change alters the loader code and the filter lists, so the stored mix cache and read pack on the runs volume (`v2-preflight/mix-cache`, `v2-preflight/reads`) no longer matched and were made again for Part 2b.
- `--action-latent` and a chunk of 16 change the loader's arguments, so the mix cache is rebuilt once (7 to 10 minutes on CPU), and the staged reads must be made again with the A/B's own flags and `--steps`.
- No quality path below step 3,000.
- **Bridge's samples had the null vector in the ViT head during these runs, and that is fixed.** The cached instruction embeddings were on the volume all along (`datasets/bridge_jpeg/meta/text_siglip2_base.npy` and `.parquet`: 19,460 rows, every Bridge episode with an instruction covered). `train.py` read them only for `--v2-data bridge`, and the v2 loader never passed them on. It does now, and `train.py` stops when they are missing. Since then every other store has the same two files beside its `meta` (`stages/06-v2-data/text_embed.py`, run by `v2_text_embed.py::build` in 5 minutes on one L4), with one row for every phrasing and paraphrase the loader can show, and `train.py` stops when a store with instructions lacks them or a row. The encoder gives Bridge's stored rows again to within 0.0003%. Rows: droid 120,241, epic_kitchens 14,054, fractal 6,342, holoassist 4,819, so100_v3 4,124, agibot 3,209, bridge_ivy 3,093, egodex 2,803, molmoact_household 2,187, yam_molmoact 1,438, so100_v1 1,309, bc_z 1,137, so100_v2 1,104, roboarena_paired 860, robocolosseum_franka 713, molmoact_tabletop 605, droid_fail 531, robocolosseum_yam 512, taco_play 403, yam_abc 196, soar 155, fineart 143, fmb 15, armnetbench and armnetbench_fail 8 each, hydra 3. Every packed store has instructions, so none is left on the null vector. The human video sets and the value-only ones (soar, roboarena_paired, both robocolosseum sets) have the rows too, but no action loss, so they train nothing in this head. The start-up mix cache must be built again.
- The image-text change needs `derived/grounding` (RefSpatial's 2D part, 12.9 GB) in the data root. It is on the data volume (`v2_imagetext_pool.py::pull`). The reads must be packed again, as the image-text draws are others.
- The v2 branch's sim_client has no `--ensemble` option yet (ensemble.py is now on the branch).
- The value expert scores every chunk even with best-of-1 (55 ms of the 448).
