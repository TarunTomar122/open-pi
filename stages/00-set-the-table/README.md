# Stage 0: the pilot

`pilot.py` measures whether the stage-2 model trains on one 48 GB card or on several, and how fast. It also checks whether the model can run for testing on an 11 GB card.
The default design (`--design base`) has three parts. The brain is Qwen3-1.7B, a text-only language model. The eyes are a ready-made SigLIP 2 image encoder (`--eyes so400m` or `--eyes large`) with a new small projector. The hands are a stand-in action network of about 0.44B parameters, of the planned size but made only for measuring cost; it is not the stage-2 design.
The earlier design, with Qwen3-VL-2B as the brain, can still be measured with `--design vl2b`.
It needs no dataset. It feeds random data of the right shapes and records peak memory, seconds per step, samples per second and the hours that 1.28 million samples would take.
Settings: A, brain frozen while eyes, projector and hands train; B, everything trains with knowledge insulation; C, B with gradient checkpointing; D, B with an 8-bit optimizer for the brain; E, inference only at batch 1. The top of `pilot.py` explains each setting for both designs.
Each setting and batch size runs in a fresh process, and larger batches are skipped after the first out-of-memory.
Run on a 48 GB card from the repo root: `uv run stages/00-set-the-table/pilot.py --eyes so400m`, then the same with `--eyes large`.
Run B and C on several cards of one machine with FSDP: `uv run stages/00-set-the-table/pilot.py --only B,C --gpus 4`.
Run on an 11 GB card: `uv run stages/00-set-the-table/pilot.py --only E --precisions fp16,fp32`
Smoke test with small random models on any computer: `uv run stages/00-set-the-table/pilot.py --tiny`
Results go to `outputs/pilot-<design>-<time>.json` with a short table at the end. The JSON names the GPU and the software versions, so look at it before committing it.
