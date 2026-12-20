"""P8: the Wan 2.1 latent cache for stage 3 (docs/data.md, step P8). NOT WRITTEN YET.

TODO, in this order (docs/data.md, P8):
  1. Download R4, the Wan 2.1 VAE (Wan-AI/Wan2.1-T2V-1.3B-Diffusers, subfolder vae/), in p1_download.py.
  2. Benchmark 1,000 frames on an 11 GB card (question Q7): seconds per frame, peak memory, and the
     PSNR between 16-bit and 32-bit encodes (pass: under 0.1 dB, no infinite or missing values).
  3. Decide between the full 16 x 32 x 32 latent and a 2x pooled 16 x 16 x 16 one.
  4. Choose the frames: about 9,000 training episodes of the stage-2 set, by whole episode and
     stratified by task, plus about 300 validation episodes. Read them from the JPEG store
     (loader.FrameStore), so the policy and the targets see the same pixels.
  5. Encode each frame as a one-frame video: pixels 0 ... 1 mapped to -1 ... 1, take the mode of
     the VAE's output, normalise each channel with the Wan 2.1 constants from the VAE config.
  6. Write memory-mappable [frames, 16, 32, 32] float16 arrays plus an index (episode, frame, row)
     to datasets/bridge_latents/, then fill in the TODO(P8) in loader.BridgeFrames.__getitem__.
  7. Checks: decode 200 random latents back and look at them; row count matches; no all-zero row;
     each channel's mean and standard deviation near 0 and 1.
"""
raise SystemExit("P8 (Wan 2.1 latents) is not written yet; see the TODO list at the top of this file.")
