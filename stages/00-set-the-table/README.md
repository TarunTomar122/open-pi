# Stage 0: the pilot

`pilot.py` measures whether the stage-2 model trains on one 48 GB card or on several, and how fast. It also checks whether the model can run for testing on an 11 GB card.
The default design (`--design base`) has four parts. The language model is Qwen3-1.7B-Base, a text-only language model. The vision encoder is a ready-made SigLIP 2 image encoder (`--eyes large`, the default, or `--eyes so400m`). The projector is new: it joins each 2 × 2 group of neighbouring patch features into one vector and maps it with a small MLP to the language model's width, so the language model reads 64 image tokens per 256 × 256 frame instead of 256. With the large vision encoder the projector has 25,174,016 parameters, and the prompt is 86 tokens. The hands are a stand-in action network of about 0.44B parameters, of the planned size but made only for measuring cost; it is not the stage-2 design.
The earlier design, with Qwen3-VL-2B as the language model, can still be measured with `--design vl2b`.
It needs no dataset. It feeds random data of the right shapes and records peak memory, seconds per step, samples per second and the hours that 1.28 million samples would take.
Settings: A, language model frozen while the vision encoder, projector and action expert train; B, everything trains with knowledge insulation; C, B with gradient checkpointing; D, B with an 8-bit optimizer for the language model; E, inference only at batch 1. The top of `pilot.py` explains each setting for both designs.
Each setting and batch size runs in a fresh process, and larger batches are skipped after the first out-of-memory.
Run on a 48 GB card from the repo root: `uv run stages/00-set-the-table/pilot.py`, then the same with `--eyes so400m`.
Run B and C on several cards of one machine with FSDP: `uv run stages/00-set-the-table/pilot.py --only B,C --gpus 4`. The script starts `torchrun` itself.
Run on an 11 GB card, which has no bf16: `uv run stages/00-set-the-table/pilot.py --only E --precisions fp16`
A 71 GB slice of a larger GPU runs the same command as a whole card. I made sure the script reads nothing from the card's total memory, so a slice needs no special handling.
Smoke test with small random models on any computer: `uv run stages/00-set-the-table/pilot.py --smoke` (the same as `--tiny`). It runs all five settings on a CPU in about a minute.
Results go to `outputs/pilot-<design>-<time>.json` with a short table at the end. Each record stores the device name, its total and free memory, whether it is a slice of a larger GPU, and the software versions, so look at the JSON before committing it.
