# Run v2 smoke test on 2 × H100 (23 December 2026)

A short real-GPU test of the v2 training stack before the 8 × H100 run on about 27 December: FSDP2, Qwen3-4B-Base shapes, a 256-token current frame plus 16 tokens per past frame, online Wan VAE video targets on every robot source, `--pad-mask`, `--recipe v2`, micro-batch 32 per GPU. It ran on Modal (`v2_smoke.py`, app `open-pi-v2-smoke`), separate from the stage-3 app. The weights were random (`--init none`, as in V2.md's pilot command), so the losses mean nothing. Speed, memory, the encoder and the distributed code are what this tests.

## Results

| # | Measurement | Result |
|---|---|---|
| 1 | Online Wan VAE overhead (H100, float16, chunks of 8) | **0.38 s a step** on GPU 0 (0.29 to 0.44 over steps 2 to 16) for about 212 frames: **560 frames/s**, **4.8% of the step**. On 8 GPUs each GPU encodes a quarter of that (about 53 frames, about 0.1 s), so still about 5%. No float32 fallbacks. 72% of robot samples had a video target (Bridge from the cache, the rest encoded) |
| 2 | Per-source latent statistics against Bridge's (the start-up check, 256 frames per source; and `latent_compare.py`, 512) | Every non-Bridge source warns. Std / Bridge std per channel, min to max: DROID 0.80–1.27, Fractal 0.63–1.20, BC-Z 0.53–1.39, Taco Play 0.56–1.09, SO-100 v1 0.56–1.40, v2 0.56–1.44. Largest mean shift: 0.65, 0.94, 1.20, 0.79, 0.93, 0.78 Bridge std. Bridge's own noise floor at 512 frames: 0.99–1.02 and 0.04. The online encoder gives the cache's latents (largest difference 0.002 at a latent std of 0.48). **Recommendation: per-source statistics** (below) |
| 3 | Peak GPU memory per GPU at micro-batch 32 (`max_memory_allocated`) | **46.9 GiB** on each of 2 GPUs, steps 1 to 16. That is before step 200: the frozen LM and vision weights have no Adam moments yet. From step 200 on, 2 GPUs need about 14.7 GiB more (**about 62 GiB**). Projected for 8 GPUs: **about 30.5 GiB before step 200 and 34 GiB after**, plus whatever the reasoning text adds (none in this test) |
| 4a | NCCL FSDP2 gradients, 2 GPUs against 1 on the same batch (test_multigpu's check, float32, TF32 off) | **Pass**: largest relative difference 1.3 × 10⁻⁶ over all 132 tensors (gloo on the laptop: 1.5 × 10⁻⁶). Two tensors are left out as rounding noise: SigLIP's layer-0 and layer-1 `k_proj.bias`. Their gradient is zero in exact arithmetic, because a softmax ignores a constant added to every key. Its largest entry is 2–4 × 10⁻⁹ against 0.22 for the part, and the absolute differences are 3–5 × 10⁻¹⁰ |
| 4b | Sharded save, then resume | **Continues within GPU noise, not bit for bit.** The sharded checkpoint at step 10 (2 files, 27.2 and 24.1 GB, plus meta.pt) resumed (`resumed from step 10 (2 GPUs)`), and steps 11 to 16 match the straight run at the same level as two straight runs differ before any stop. Largest relative difference per term over steps 11–16 after the resume / over steps 1–10 with no resume: flow 4.5e-3 / 4.7e-3, self-flow 2.4e-3 / 2.3e-3, ViT 4.0e-4 / 4.0e-4, text 1.0e-4 / 2.3e-4, FAST 7e-5 / 1.3e-4, video 7e-5 / 9e-6, value 1.6e-5 / 5e-6. The run itself is not bit-reproducible on GPUs: the stopped run and the straight run already differ from step 2, with the same data and seeds, because of non-deterministic CUDA kernels. `final.pt` was gathered and written after both full runs |
| 5 | Step time and samples/s, 2 × H100 | **7.85 s a step** (256 robot + 256 image-text samples), **32.6 robot samples/s**. Step 10 took 9.85 s: it is the step with the evaluation EMA update, every 10 steps on the CPU, so the average over steps 2–16 is 7.96 s and 32.2 samples/s. That is about 53% of the H100's bf16 peak on our FLOP count without reasoning |
| 5b | Projection to 8 × H100 | Linear would be 4 × 32.6 = 130. With 5–10% for scaling losses, **about 117–124 robot samples/s**, against the 76–98 estimate (98 was the estimate without reasoning, which is the case measured here). On 8 GPUs each GPU runs one micro-batch a step instead of four, so the FSDP gathers and reduce-scatters per step drop to a quarter. Reasoning text on the Bridge samples, if the run has P13 labels, lowers this by the estimate's ratio (about 10%) |

Start-up of the 4B run on 2 GPUs: about 5 minutes. That covers random weights on rank 0, the shard broadcast, 4,096 Bridge latents for the statistics and the 256-frame latent check. The straight 16-step run took 10.8 minutes with `final.pt`. The stop at step 10 took 4.5 minutes; the resume took 3.2.

### Latent statistics: why per-source

Every source misses the check by 10 to 30 times Bridge's own sampling noise. The root mean square of log(std ratio) is 0.12 to 0.26 against 0.009 for Bridge, and the root mean square of the mean shift is 0.36 to 0.71 against 0.02. The online encoder matches the cache, so this is not a frame or encoder mismatch. The scenes and cameras differ, and Wan's latents show it. With Bridge's statistics, BC-Z's channel 0 has 0.53 of Bridge's scale (0.28 of its variance) and sits 1.2 std off centre. So the video loss weighs channels and robots unevenly, and the video noise schedule sees each robot at a different signal level.

Per-source statistics would give every source unit-scale, centred targets. They keep Bridge's exactly as in stage 3: Bridge keeps its own numbers, so stage 3's video behaviour on Bridge is unchanged. They are cheap. A 4,096-frame pass per source takes about 7 s at 560 frames/s, plus the JPEG reads. They go in the checkpoint next to `lat_mean` and `lat_std`, keyed by source, and the encoder output and the context latents of each sample are normalised with its source's numbers.

Pooled Bridge statistics would also train: the clean current-frame latents that the video tokens read are normalised the same way, so the offset can be learned. But nothing here shows the mismatch is harmless, and the check that V2.md names as the trigger fails on every source.

## Setup

- **Data**: no Hub copy of the v2 stores exists (`hf_backup.py` has no v2 set). We copied shard 0 of each source from the box (read-only, nice 19, ionice idle; its GPU job untouched): droid, fractal, bc_z, taco_play, so100_v1, so100_v2. That is `frames/shard-0000.tar`, `data/shard-0000.parquet`, `meta/{info,stats}.json` and `meta/episodes.parquet` cut to the shard's episodes, 4.6 GB in all, about 40,000 rows per source with train and val episodes. It went into the `opi-data` volume under `open-pi-data/datasets/v2/` from the laptop with `modal volume put` (10 minutes). Bridge, its latent cache, the image-text sets and v1's FAST came from the stage-3 data already in the volume. The statistics files are the full stores', and the episodes not in shard 0 are simply absent.
- **FAST**: there was no `fast_refit.py` output anywhere (no `tokenizers.json` on the box), so we built a tiny one on the slice. That is `fast_refit.py --chunks v2_frames:chunks --fit-chunks 50000 --check-chunks 5000`, with Bridge from the volume, in `open-pi-data/derived/fast/v2-smoke-slice`. All four robots (franka, google_robot, so100, widowx) pass with the shared tokenizer (largest error 0.106–0.113, 0% over 32 codes), and every source got codes on all sampled chunks. This is not the run's tokenizer: refit it on the full stores with the run's `OPI_V2_*` options.
- **Weights**: the pinned Qwen3-4B-Base files (`train.py --stage 2b --lm qwen3-4b --fetch`) and the Wan VAE (`p8_latents.py --fetch`) are now in the volume.
- **Options**: the loader's defaults (no `OPI_V2_*` variables), so no filter lists, the shared robot tags, all 8 FAST steps for Fractal, and no failure stores. There is no reasoning text: the box has no Bridge `reasoning.parquet` (only DROID and Fractal label pilots under `derived/reason-v2`, which the loader does not read), so every robot sample ran without reasoning tokens.

## Commands

From the repository root, with the Modal profile and environment of the stage-3 app (`modal profile activate <profile>`, `export MODAL_ENVIRONMENT=<our environment>`):

```bash
modal run stages/02-base-vla/modal/v2_smoke.py::prepare     # CPU: 4B files, Wan VAE, the FAST refit on the slice
modal run stages/02-base-vla/modal/v2_smoke.py::debug       # CPU, 2 gloo processes: tiny model, real slice and VAE, stop and resume
modal run stages/02-base-vla/modal/v2_smoke.py::gpu_debug   # 2 x L4: the NCCL gradient check; tiny model on CUDA, stop and resume
modal run stages/02-base-vla/modal/v2_smoke.py::h100        # 2 x H100: gradient check, straight run, stopped run, resumed run
modal run stages/02-base-vla/modal/v2_smoke.py::latents     # 1 x L4: per-source latent statistics, Bridge noise floor
```

The H100 runs use V2.md's pilot command on 2 GPUs:

```bash
train.py --stage 2b --recipe v2 --lm qwen3-4b --gpus 2 --micro-batch 32 --init none --data-root $OPI_DATA \
    --v2-data v2_frames:source --allow-mix-drift --fast-dir $OPI_DATA/derived/fast/v2-smoke-slice --steps 16 --log-every 1 \
    --val-every 0 --ckpt-every-min 100000 --no-publish [--stop-at 10]
```

`h100` has a 33-minute function timeout and a 31-minute internal budget, and it skips a part rather than start one it cannot finish. It used 18.8 minutes. The data volume is mounted read-only everywhere but `prepare`. The logs and the summary are in the `opi-runs` volume under `v2-smoke/`.

## What broke and how it was fixed

1. **The value loss stopped at step 2 on GPUs** (`Index put requires the source and destination dtypes match, got Float ... BFloat16`). `v2.project`, the TD target's C51 projection, ran its einsum in bfloat16 under CUDA autocast, and `value_loss` could not write the result into its float32 targets. CPU runs are float32, so the laptop tests never saw it. The 2 × L4 debug run did, before any H100 time was spent. Fixed: `project` now runs in float32 with autocast off. `test_value_math` checks `project` and `value_loss` under CPU bfloat16 autocast; the test fails without the fix.
2. **`train.py --smoke` writes into its data root.** `smoke_data.make_root(--data-root)` would have written made-up Bridge data over the real store in the volume. The tiny-model debug runs therefore use a local root of links with the smoke stamp in place, and the volume is mounted read-only outside `prepare`.
3. **The gradient check flagged SigLIP's key biases** (relative difference 0.23). Those gradients are zero in exact arithmetic (about 10⁻⁹), so the relative measure was meaningless there. `nccl_grad.py` now lists tensors whose reference gradient is under 10⁻⁶ of their part's largest as noise, with their sizes, and checks every other tensor to 10⁻⁵ as the gloo test does.

## For the 8 × H100 run

- Memory has plenty of room at micro-batch 32: about 34 GiB after step 200 projected, against 47.6 in the estimate. At a batch of 256 on 8 GPUs each GPU has exactly one micro-batch of 32, so the room cannot buy a larger micro-batch. It does cover reasoning text on every robot sample.
- `final.pt` on 8 GPUs gathers 5.1B float32 weights plus the evaluation EMA on rank 0: about 41 GB of CPU memory on top of the run, and a few minutes.
- The evaluation EMA on the CPU seems to cost about 2 s every 10 steps on 2 GPUs, where each GPU updates its half. On 8 GPUs each holds an eighth, so it should cost less.
- Build the real FAST refit on the full stores before the run (none exists).
- Decide on the latent statistics (above) before the run: changing them later changes the video targets.
