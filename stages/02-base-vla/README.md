# Stage 2: the base model

This folder trains the base model of the project: a text-only language model that first learns to read images (stage 2a) and then learns to act on Bridge (stage 2b). It follows [docs/architecture.md](../../docs/architecture.md), sections 1 and 6, and [docs/decisions.md](../../docs/decisions.md), sections 3 and 4. Every later stage starts from the checkpoint this folder makes.

**Nothing here has trained at full size yet.** The numbers at the end come from laptop tests on small random models of the same classes and a made-up data root. They show that the code runs and that its parts are wired as the design says, not how well the model does.

## The model

The script builds the model for either of two language models, picked with `--lm`. Both runs use the same script, settings and data. The parameter counts come from `vla.count_parts` on the full-size shapes:

| Part | What it does | `--lm qwen3` | `--lm granite` |
|---|---|---|---|
| Language model layers and final norm | `Qwen/Qwen3-1.7B-Base`: 28 layers, width 2,048, 16 query heads and 8 key-value heads of size 128. `ibm-granite/granite-4.0-1b-base`: 40 attention layers, width 2,048, 16 query heads and 4 key-value heads of size 128. Both are text-only base models, at pinned revisions. | 1,409,410,048 | 1,426,229,248 |
| Word table | Shared with the output head. It never trains. | 311,164,928 | 205,520,896 |
| Vision encoder | `google/siglip2-large-patch16-256` without its pooling head: a 256 × 256 frame gives 256 patch features of width 1,024. We fine-tune it at a low learning rate. | 303,361,024 | 303,361,024 |
| Projector | The `MergeProjector` of the stage-0 pilot: a LayerNorm over each patch feature, each 2 × 2 group of patches joined into one vector of 4,096 numbers, then Linear(4,096 → 4,096), GELU, Linear(4,096 → 2,048). 64 image tokens per frame. | 25,174,016 | 25,174,016 |
| State token | Linear(7 → 2,048): the robot state as one token after the prompt | 16,384 | 16,384 |
| FAST parts | An input table of 1,025 rows (1,024 codes and an end token) and a head Linear(2,048 → 1,025) on the language model's last layer | 4,199,425 | 4,199,425 |
| Action expert | Flow matching on 8-action chunks. One layer per language-model layer, width 1,024, 16 query heads of size 128, as many key-value heads as the language model, MLP 3,072 (Qwen3) or 1,856 (Granite) so that both stay near 0.44B | 443,645,959 | 441,055,239 |
| **Total** | | **2,496,971,784** | **2,405,556,232** |

Stage 2a builds the model without the state token, the FAST parts and the action expert: 2,049,110,016 parameters with Qwen3 and 1,960,285,184 with Granite.

### How the action expert reads the language model

Each action-expert layer has one attention step. Its queries look at its own keys and values and, side by side, at the keys and values of the language-model layer at the same depth, the layout π0 uses. Forward hooks inside the language model's attention hand those keys and values over: the keys after the key norm (Qwen3 has one, Granite has none) and before the position rotation.

The two language models scale their insides differently. Granite multiplies its input vectors by 12, scales each residual update by 0.22 and uses an attention scale of 1/128 where Qwen3 uses 1/√128, and its keys have no norm. So the action expert normalises what it reads: a learned RMSNorm over the head dimension for the keys and another for the values, in every layer, and then the language model's own rotation at the keys' positions. Its own queries and keys get the same per-head norm. We use this one design for both language models so that the comparison stays fair.

### Knowledge insulation

The action expert reads the language model's keys and values through a stop-gradient (`detach`). So the flow loss trains only the action expert; it never reaches the language model, the projector, the vision encoder, the state token or the FAST parts. The language model learns about actions only from the FAST loss: it predicts the FAST codes of the chunk, one after another, from the state token on. The action expert gets the state from its own input too, Linear(7 → 1,024) added to every action token, because under insulation the state token in the language model learns only from the FAST loss.

### The token sequences

```
robot example (2b):      <start> [64 image tokens] <end> Task: <instruction>\n [STATE] [FAST codes]
image-text example:      <start> [64 image tokens] <end> Question: <q>\nAnswer: <a>\n Question: ...
```

`<start>` and `<end>` are `<|vision_start|>` and `<|vision_end|>` for Qwen3. Granite's tokenizer has no image markers, so we use two of its unused special tokens, `<|unused_15|>` and `<|unused_16|>`. Every token, image tokens included, takes the next position number, and the language model is causal throughout. The action expert sees the prefix (image, prompt and state token) and the 8 action tokens, never the FAST tokens, and action k takes position p + 1 + k, with p the last prefix position. The text loss falls only on the answer tokens, including the newline that ends each answer. A record with several questions keeps as many as fit in 384 tokens, in a new random order at each draw.

FAST codes come from `fast_tokens.py`: the public FAST tokenizer's code at a pinned revision, with a new vocabulary of 1,024 codes fitted on normalised chunks of the Bridge training split. A chunk with more than 32 codes gets no FAST tokens and no FAST loss, and the logs report that share.

## Training

| Setting | Stage 2a | Stage 2b |
|---|---|---|
| Data | Image-text records only, about two passes over the training records: `ceil(2 × records / 256)` steps, about 6,400 for the planned 815,000 records | Every step: a robot batch from the Bridge training split. Every other step: also an image-text batch, drawn by group with Bridge grounding 40%, Visual Genome 20%, spatial 10%, VQA 15%, captions 15% |
| Loss | Answer tokens, weight 1 | CE_FAST + L_flow; on image-text steps, plus 0.1 × the answer loss (0.3 with `--high-text-weight`) |
| Steps × batch | about 7,000 × 256 | 5,000 × 256 for the go/no-go check, counted from the start of 2b; continue with a larger `--steps` |
| Projector | 1e-4 from step 0 | 1e-4 from step 0 |
| New parts (action expert, state token, FAST parts) | none | 1e-4 from step 0 |
| Language model layers | fixed for 500 steps, then 2e-5 | fixed for 1,000 steps, then a linear ramp over 2,000 steps to 1e-5 |
| Vision encoder | fixed for 500 steps, then 1e-5 | fixed for 1,000 steps, then a ramp to 5e-6 |
| Word table | never trains | never trains |
| Shared | AdamW (0.9, 0.95), weight decay 0, gradient clipping at 1.0, float32 weights with bf16 autocast, activations recomputed in the language model and the vision encoder | |

The losses are sums over the whole batch divided by its counts of answer tokens, FAST tokens and valid chunk steps, so splitting a batch into micro-batches changes nothing. The pilot measured 43.5 GB at a micro-batch of 32 and 46.9 GB at 64 on a 48 GB card, so we plan with micro-batches of 64 on the 71 GB GPU slice and 32 on the 48 GB card, both for a batch of 256. A run can move between the two between jobs.

Run it from the repo root with [uv](https://docs.astral.sh/uv/). The data root is the folder named by `OPI_DATA`, as in stage 0.

```
uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --fetch
uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --run-id s2a-qwen3-1
uv run stages/02-base-vla/gate.py --ckpt outputs/stage2/s2a-qwen3-1/final.pt --run-id s2a-qwen3-1
uv run stages/02-base-vla/train.py --stage 2b --lm qwen3 --run-id s2b-qwen3-1 --init outputs/stage2/s2a-qwen3-1/final.pt
```

`--fetch` downloads the pinned weights and tokenizer and stops, for a machine with internet before jobs on machines without it. Replace `qwen3` with `granite` for the second language model.

### The gate

`gate.py` decides whether stage 2b may start. It writes greedy answers to held-out questions, one question at a time in the training layout, and scores three things:

1. **VQAv2:** exact match on the held-out VQAv2 slice, after lower-casing and dropping punctuation and the articles a, an and the. It passes at 60% or more.
2. **Bridge boxes:** the share of held-out Bridge box questions whose predicted box overlaps the labelled one with IoU ≥ 0.5. An answer that does not parse as four numbers counts as a miss. It passes at half or more.
3. **Shuffled images:** both scores again with each question's image swapped for another record's. It passes if both scores fall.

It writes `gate-<step>.json` next to the checkpoint with the scores, eight example answers of each kind and the verdict, and exits with code 1 unless all three pass, so a chained stage-2b job can wait for it. During training a shorter version (1,000 questions of each kind, no shuffling) runs at every validation, and during stage 2b its scores show whether the image-text weight should rise to 0.3.

### Saving and resuming

The script writes `outputs/stage2/<run id>/ckpt/latest.pt` every 60 minutes, at the end, and when the job scheduler asks it to stop (SIGTERM or SIGUSR1) or the time budget `--max-hours` runs out. The checkpoint holds the weights, the optimiser, the random state for the flow noise and times, and the step, about 22 GB in stage 2a and 28 GB in stage 2b at full size by our arithmetic. The robot data comes in a fixed random order per pass and the image-text draws are numbered, so the step alone says where the data continues, and running the same command again resumes. A finished run started again exits at once; with a larger `--steps` it continues from where it stopped. At the end the script writes `final.pt` (the weights and settings) and gives it a second name, `final-step<N>.pt`, which a later continuation leaves alone, so the 5,000-step checkpoint of the go/no-go check survives a longer run.

### The run page

The script writes the run in the format of [tools/RUN_FORMAT.md](../../tools/RUN_FORMAT.md) through `tools/run_logger.py`: the losses (`text` in 2a; `flow`, `fast` and `text` in 2b), the learning rates, the gradient norm, the speed, the FAST and answer token accuracies, the held-out losses and the short gate scores, and in 2b three validation frames per checkpoint with the predicted and recorded chunks. The card appears only by its memory size.

## What we measured on a laptop

`smoke_test.py` runs every check below on small random models of the same classes (Qwen3 with 3 layers and Granite with 4 attention layers, width 64; a SigLIP vision encoder with 2 layers, width 32; an action expert of width 32 with one layer per language-model layer) and the real tokenizers. `smoke_data.py` writes a made-up data root in the real formats, which the real loaders read unchanged: 28 Bridge-like episodes and 184 image-text records, with drawn pictures of one coloured square and answers that are true for the picture. The real FAST code fits its tokenizer on those episodes. Everything ran on the CPU in 32-bit floats, in about 3 minutes for both language models.

| Check | Qwen3 | Granite |
|---|---|---|
| Builds at full size (shapes only) and small, for 2a and 2b | yes | yes |
| Stop-gradient: backward pass of the flow loss alone, everything trainable, activations recomputed | gradient only in the action expert; exactly 0 in the language model, projector, vision encoder, state token and FAST parts | the same |
| Backward pass of the FAST loss alone | exactly 0 in the action expert | the same |
| New FAST codes in the batch | action-expert velocity bit-identical | bit-identical |
| New noisy actions | language-model outputs bit-identical | bit-identical |
| Language-model keys and values after the action expert runs | bit-identical | bit-identical |
| A changed prompt token (to show the test above can fail) | velocity changes | changes |
| Overfit 4 fixed examples, 150 steps (mean of the first 5 steps against the last 5), 2a answers | 11.49 → 3.68 | 11.99 → 5.41 |
| The same in 2b: FAST, flow, answers | 6.81 → 0.069, 1.18 → 0.79, 12.00 → 3.49 | 6.83 → 0.30, 1.18 → 0.87, 12.16 → 6.10 |
| Stop at step 4, resume to 8, against a run that never stopped (2a and 2b) | every logged loss at steps 1 to 8 equal to every digit | equal |
| A finished run started again; then `--steps 10` | exits at once; continues to step 10 and keeps `final-step000008.pt` | the same |
| End to end: 2a, the gate on its checkpoint, 2b from that checkpoint | runs; the gate writes its JSON and fails, as it should for a model trained 8 steps | runs |

For the overfit check the small models train at higher learning rates than the real ones (1e-3), and their word table starts at a larger scale than usual, because at the usual scale an output head that never trains leaves a small random model almost no room to lower its text loss.

## What this cannot show yet

- Whether the full-size model fits and how fast it trains with real data. The pilot measured a stand-in of the same size; the first real job will print the peak memory and the speed.
- The step-0 tests of architecture.md, section 3.5, which need the real weights: strict loading, the language model's text loss through our code against the plain library's, and the vision features against the reference.
- Whether Granite's two unused marker tokens have sensible rows in its word table. They never trained, and the word table stays fixed, so the step-0 tests should look at their size.
- The FAST round-trip check on Bridge. The public scale of 10 rounds each coefficient to a step of 0.1, which allows errors near 0.1 in normalised units, above the 0.02 bound of architecture.md. We choose the scale from `fast_tokens.py check` on the real split before stage 2b.
- Multi-card training with FSDP. This script trains on one card.
