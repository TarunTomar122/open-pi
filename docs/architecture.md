# Architecture

**Changed on 31 December 2026: v2 predicts V-JEPA 2.1 features instead of video.** Sections 1.1 to 1.4 and 12 now say so for v2. The video parts, the Wan VAE, the clean latent of the current frame and the video's copy of the actions are gone from v2. Section 7 stays as v1's stage 3. The reasons and the measurements are in [decisions.md](decisions.md), section 19. The 4B model has not been trained with this design yet.

![The planned main run model](assets/open-pi1-v2-arch.svg)

**Changed on 28 December 2026: section 1 describes the main run (v2).** Sections 1.1 to 1.4 now give v2's model as the code has it: Qwen3-4B-Base with 36 layers, 256 tokens for the current frame, wrist cameras, and future targets 0.8 and 1.6 seconds ahead. What the pilot (v1, Qwen3-1.7B-Base) had instead is given under "v1" in each of them. Sections 2 to 7 describe v1 unless they say v2. The v2 numbers are read from the v2 training code and its notes (`V2.md`), which are not on this branch yet.

**Changed again on 21 December 2026: no bolt-ons.** Stages 4 and 5 are rewritten (sections 8 and 9). Stage 4 is π1's full reasoning stack (memory, task-level thinking with coordinates, a subtask, motion-level thinking) and stage 5 is a value expert that learns V and Q with a distributional TD loss; both train inside the joint run from the stage-2a checkpoint, as video does, and are measured by switching them off at test time ([decisions.md](decisions.md), sections 10 to 12). v2 adds visual memory (5 past frames) and broad robot data (decisions.md, sections 13 and 14). The summary tables in sections 1, 11, 12, 13 and 14 follow. Anything not yet decided is marked [open].

**Changed on 21 December 2026.** Stage 2 follows π1's joint recipe ([decisions.md](decisions.md), section 8). Stage 2a is now 2,000 steps that only connect the LM to the image, with the vision encoder fixed; its gate compares with a projector-only baseline. Stage 2b is the joint run: image-text on every step at weight 0.1, the vision encoder training from step 300, and a new ViT action head that puts an ℓ1 action loss directly on the vision encoder (sections 1.2, 6.1, 6.3, 6.4, 6.6 and 11). After a second research round the same day, the LM and the vision encoder in 2b both start at step 200 and reach their full rates at step 500, the backbone and the action expert are clipped apart, an EMA of the weights is kept for evaluation, the ViT action head reads the instruction, and the training crop is wider (section 6.4).

**Changed again on 20 December 2026.** Stage 2 now starts with stage 2a, about 7,000 image-text-only steps that teach the language model to read images, followed by a gate, before robot training (stage 2b) begins. The image-text data grows to about 0.9 million examples, about half of them grounding (sections 2.1, 6.3 and 6.4).

**Changed on 20 December 2026.** The stage-2 model is now a text-only language model (`Qwen/Qwen3-1.7B-Base`), a pretrained vision encoder (`google/siglip2-large-patch16-256`) joined to it by a new projector, and the same action expert as before: about 2.5B parameters in all. The vision encoder is fine-tuned with the action losses, so the old stage 6 (action training for an image encoder) is merged into stage 2, and the old stage 7 is now stage 6. Stage 2 trains one model; the comparison without knowledge insulation and every other paired control run are dropped for now. The small first design (SmolVLM2-500M) is dropped as a fallback. The previous designs are in the git history. The reasons are in [decisions.md](decisions.md), section 3.

This document describes every network in this project, how the parts connect, and what is trained at each stage. It is the build specification for the code.

**Nothing in this document has been trained yet.** The only measurements are from the stage-0 memory and speed pilot (section 4), run on a stand-in of the same size with random data. Every other speed, hour, memory figure and expected score below is an estimate and is marked as one.

**Which document wins.** The choices in [decisions.md](decisions.md) override this document. How models are tested is described in [evaluation.md](evaluation.md).

## 0. How to read this document

### 0.1 Source flags

| Flag | Meaning |
|---|---|
| **[dec]** | Fixed in [decisions.md](decisions.md). |
| **[src: X]** | Read from a source about this exact model, dataset or setting: a configuration file, a paper, or public code. |
| **[copied: X]** | Copied from a different model or setting, X. It may not be the best value for us. |
| **[ours]** | Our own choice. No source supports the exact value. |
| **[est]** | An estimate or our own arithmetic. Not measured. |
| **[check]** | Not verified yet. It must be checked before anything relies on it. |

"The reference code" means the following. None of it has been run for this project.

- **The model files** on Hugging Face for `Qwen/Qwen3-1.7B-Base` and `google/siglip2-large-patch16-256`: `config.json`, the tokenizer files and the parameter counts in the weight files.
- **SimVLA 2.0** ([github.com/LUOyk1999/SimVLA2](https://github.com/LUOyk1999/SimVLA2), Apache-2.0): `training/train_bridge.sh` and `train_simvla2.py`, for the vision learning rate and the frozen start.
- **starVLA** ([github.com/starVLA/starVLA](https://github.com/starVLA/starVLA)): its Bridge data loader, its split between a policy server and a simulator client, and its flow-matching head as a cross-check.
- **LeRobot**, for its knowledge-insulation policy `fineart_vla` and its flow-matching helpers.

The code for arXiv 2610.19825, the paper whose action-expert layout we copy, has not been released. What we know about it comes from the paper as recorded in our research notes.

### 0.2 Words and abbreviations

| Term | Meaning |
|---|---|
| π1 | The robot model released by Physical Intelligence in December 2026 ([technical report](https://www.pi.website/download/pi1.pdf)). This project is an unofficial, small rebuild of its recipe. |
| LM | The language model: Qwen3-1.7B-Base in v1, Qwen3-4B-Base in v2. Older notes call it the "brain". |
| Vision encoder | The network that turns an image into patch tokens, here SigLIP 2. Older notes call it the "eyes". |
| Projector | The small new network that turns the vision encoder's patch tokens into tokens the LM can read. |
| Action expert | A separate transformer that turns the LM's internal state into robot actions. Older notes call it the "hands". |
| Value model, value expert | The network that estimates how good a situation (V) or an action (Q) is. Since 21 December it is a value expert trained with the policy (section 9). Older notes call it the "judge". |
| Base model | The stage-2 model. Every later stage starts from it, directly or through the stage before. |
| Checkpoint | A saved copy of a model's weights at one training step. |
| Control run, ablation | A second run that starts from the same checkpoint and leaves one idea out. None are planned for now [dec]. |
| Token, width | A token is one position in a transformer's input: a word piece, a merged group of image patches, a state vector. The width is the length of the vector that represents each token. |
| Layer, MLP | A transformer layer is an attention step, in which each token looks at other tokens, followed by a small feed-forward network, the MLP. |
| Query, key, value | In attention a token's query is compared with other tokens' keys to decide how much of each of their values it takes in. |
| Heads | Attention is split into parallel parts called heads. The LM has 16 query heads (32 in v2) that share 8 key and value heads, each of size 128. |
| Causal | Each token sees only the tokens before it, as when writing text left to right. |
| Patch, 2 × 2 merge | The vision encoder cuts the image into 16 × 16 pixel patches. In v1 the projector merges each 2 × 2 group of neighbouring patches into one token; in v2 every patch of the current frame keeps its own token. |
| Flow matching | Training a network to turn random noise into data (here, action sequences) step by step. Each step at run time is an Euler step. |
| Chunk, re-plan | The model predicts a chunk of future actions. The robot carries out some of them, then the model is called again: a re-plan. |
| KI | Knowledge insulation ([paper](https://arxiv.org/abs/2505.23705)): the action expert reads the LM's keys and values, but its training signal is stopped from flowing back. The LM learns about actions only through a separate output that predicts coarse action tokens. |
| Gradient, stop-gradient | The gradient is the training signal that says how to change each weight. A stop-gradient blocks it at one point. |
| FAST | An action tokenizer ([paper](https://arxiv.org/abs/2501.09747)) that turns an action chunk into a short sequence of discrete symbols: the coarse action tokens. |
| CE, MSE | Cross-entropy, the usual loss for predicting discrete tokens, and mean squared error. |
| VAE, latent | A VAE compresses an image into a small grid of numbers, the latent. v1's stage 3 uses the frozen Wan 2.1 video VAE only as a compressor. v2 has no VAE. |
| V-JEPA 2.1, features | A frozen vision model from Meta. It turns pictures into features, numbers that describe each part of the picture. v2 learns to predict its features for later frames. |
| Co-training | Mixing image-text examples into robot training so the LM learns to read images and keeps its text ability. |
| Frozen | A frozen part still runs but does not learn. |
| Learning rate, warm-up, ramp | The learning rate is how large each training update is. During a warm-up or ramp it rises linearly from zero. |
| AdamW | The standard optimiser. It keeps two running averages for every trained weight, which is why training needs several times more memory than running. |
| FSDP | Fully sharded data parallel: training on several cards, with the weights, gradients and optimiser state split across them. |
| Recomputing activations | A memory-saving trick, also called gradient checkpointing: keep only some intermediate results and recompute the rest when needed. |
| fp32, bf16 | Number formats of 32 and 16 bits. |
| q01 / q99 normalisation | Scaling a number so its 1st percentile maps to −1 and its 99th to +1, then clipping. |
| Advantage, quantile q | How much better an action is than the value expert expected (Q − V), and the same thing written as a quantile between 0 and 1. Older notes call the quantile the rank. |
| Practice layouts | Simulator tasks and layouts kept apart from the test. All tuning and checkpoint choices use only these [dec]. |

### 0.3 Flow-matching convention

The project uses the convention of the LeRobot helpers (`FlowConvention.NOISE_AT_ONE`) [src: LeRobot code]:

- τ = 1 is pure noise and τ = 0 is data.
- The noisy sample is x_τ = τ·ε + (1 − τ)·x, where x is the true action chunk and ε is random noise.
- The network predicts a velocity, and its training target is u = ε − x.
- At run time, start from noise at τ = 1 and take K Euler steps of size −1/K down to τ = 0.

starVLA and open-pi-zero both use the opposite convention, in which time 0 is noise [src: their code]. Code copied from either must have its time flipped.

---

## 1. The whole model

### 1.1 Block diagram

The main run (v2). Dotted arrows and parts marked "training only" are not used when the robot runs.

```mermaid
flowchart LR
  subgraph IN["Inputs at time t"]
    IMG["Outside camera, 256 x 256:<br/>the current frame and 5 past frames, 1 s apart"]
    WR["Wrist camera, current frame, if the robot has one;<br/>two on a two-arm robot"]
    PR["Prompt: robot tag, Task + instruction"]
    ST["Robot state, up to 32 numbers"]
  end

  VE["Vision encoder: SigLIP 2 L/16-256<br/>24 layers, width 1,024, about 303M<br/>256 patch tokens per frame"]
  VH["ViT action head, training only<br/>reads the encoder and the instruction"]
  PJ["Projector, about 9M, one token per patch:<br/>256 for the current frame and for each wrist frame,<br/>16 per past frame (pooled)"]
  JE["V-JEPA 2.1 ViT-L at 256 pixels, frozen,<br/>training only, never on the robot"]

  subgraph LMB["Language model: Qwen3-4B-Base, 36 layers, about 4.0B"]
    LM["LM layers 1-36, width 2,560"]
    HEAD["LM output head (shared with the word table)<br/>writes answers and reasoning text;<br/>reasoning is optional, off by default when serving"]
    FASTH["FAST head, 1,025 classes<br/>training only"]
    LMQ["64 future queries, up to layer 30<br/>training only"]
  end

  CACHE[("Per-layer keys and values of the LM.<br/>Read-only for the experts,<br/>gradient stopped (KI)")]

  subgraph AE["Action expert: about 0.82B, 36 layers, width 1,280"]
    ACT["8 noisy action tokens<br/>+ state input"]
    ROWS["64 future rows, 8 x 8 over the picture,<br/>read out after layer 27, one pass"]
  end

  FUT["Real later frames, 0.8 s and 1.6 s ahead<br/>(0.6 s and 1.2 s on human video), training only"]
  TGT["Two targets: the change in features,<br/>and features of the clip now + later"]
  REC["Recorded actions,<br/>training only"]
  subgraph VAL["Value expert, about 0.20B, training only"]
    V["V and Q tokens, distributional TD<br/>reads images, prompt and state;<br/>Q also reads the recorded actions"]
  end

  IMG --> VE --> PJ --> LM
  WR --> VE
  VE -.-> VH
  PR -.-> VH
  PR --> LM
  ST --> LM
  ST --> ACT
  IMG -.-> JE
  FUT -.-> JE -.-> TGT
  TGT -. "loss" .-> ROWS
  TGT -. "loss, also trains the LM and SigLIP 2" .-> LMQ
  LM -.-> LMQ
  LM --> HEAD
  LM -.-> FASTH
  LM --> CACHE
  CACHE --> ACT
  CACHE --> ROWS
  ROWS -- "the actions read the rows,<br/>the rows never read the actions" --> ACT
  CACHE -.-> V
  REC -.-> V
  V -. "quality level q, one LM token;<br/>stays at 0 for the whole run" .-> LM
  ACT --> OUT["Velocity for the action chunk;<br/>10 Euler steps"]
```

The value expert trains beside the policy. Its quality level does not steer the actions in this run (section 9).

**v1 (the pilot)** had Qwen3-1.7B-Base with 28 layers (about 1.72B), a projector that merged each 2 × 2 group of patches (64 tokens per frame), one camera with no past frames and no wrist view, a 7-number state, an action expert of about 0.44B (28 layers, width 1,024), and video targets at t+5 and t+10, 1 and 2 seconds ahead. Its actions read no video token at all, not even the clean one, so its robot needed no VAE.

### 1.2 Parameter budget

**The main run (v2)**, counted by `vla.count_parts` on the full-size shapes (`V2.md`, section 6b):

| Part | Shape | Parameters | Used when the robot runs |
|---|---|---|---|
| LM layers and final norm | Qwen3-4B-Base: 36 layers, width 2,560, 32 query and 8 key-value heads of 128, MLP 9,728 | 3,633,511,936 | yes |
| Word table, shared with the output head | 151,936 × 2,560, never trained | 388,956,160 | yes |
| Own rows for four markers | `<think>`, `</think>` and the two image markers | 10,240 | yes |
| Vision encoder | SigLIP 2 L/16-256, as in v1 | 303,361,024 | yes |
| Projector | one token per patch: LayerNorm, Linear(1,024 → 2,560), GELU, Linear(2,560 → 2,560) | 9,182,208 | yes |
| Action expert | 36 layers, width 1,280, 16 query heads over the LM's 8 key-value heads, MLP 3,840 | 819,112,224 | yes |
| Value expert | 36 layers, width 512, 16 query heads, MLP 1,536 | 198,460,818 | no |
| Future prediction parts | the 64 rows, their input and their output heads; the 64 LM queries and their heads | not counted here yet; small next to the rest | in part: the 64 rows and their input |
| ViT action head | reads the vision encoder and the instruction | 6,301,952 | no |
| FAST parts | input embedding and head, 1,025 codes | 5,249,025 | no |
| Quality input | MLP(3 → 256 → 2,560); q stays at 0 | 658,944 | yes, as a constant token |
| State input | Linear(32 → 2,560) | 84,480 | yes |
| **Total in training** | with the 25,517,056 parameters of the earlier video parts, which v2 no longer has, and without the new future prediction parts | **5,390,406,067, about 5.4B** | |

The frozen V-JEPA 2.1 encoder is not part of this count. The value expert's slow copy is an averaged copy used only in training, and is not counted either.

**v1 (the pilot).** The rest of this section is v1's budget, with Qwen3-1.7B-Base.

**The language model, read from files.** The `Qwen/Qwen3-1.7B-Base` weight file holds **1,720,574,976** parameters, with the word table stored once and shared with the output head (`tie_word_embeddings: true`) [src: Hugging Face files and `config.json`]. We rebuilt that total from the shapes in `config.json`, and the sum matches exactly. The chat model `Qwen/Qwen3-1.7B` stores a second copy of the output head (311,164,928 more), so its files hold 2,031,739,904; we do not use it.

**The vision encoder.** `config.json` gives width 1,024, 24 layers, MLP 4,096, 16 heads and image size 256; the patch size is 16 [src: `config.json`; research notes]. The weight file holds 316.0M parameters for the vision tower, of which 12.6M are the attention-pooling head that we drop [src: research notes, read from the weight file]. Our sum of the remaining pieces is below.

| Piece | Arithmetic | Parameters |
|---|---|---|
| LM attention in one layer | queries 2,048 × 2,048, keys 2,048 × 1,024, values 2,048 × 1,024, output 2,048 × 2,048 | 12,582,912 |
| LM MLP in one layer | 3 matrices of 2,048 × 6,144 | 37,748,736 |
| LM norms in one layer | 2 × 2,048, plus 2 × 128 for the query and key norms | 4,352 |
| 28 LM layers | 28 × 50,336,000 | 1,409,408,000 |
| LM final norm | 2,048 | 2,048 |
| Word table | 151,936 × 2,048, shared by the input and the output head | 311,164,928 |
| **Language model** | | **1,720,574,976** |
| Vision: patch embedding | 3 colours × 16 × 16 × 1,024, plus 1,024 | 787,456 |
| Vision: position table | 256 × 1,024 | 262,144 |
| Vision: 24 layers | 24 × 12,596,224 (attention and MLP with biases, two norms) | 302,309,376 |
| Vision: final norm | 2 × 1,024 | 2,048 |
| **Vision encoder without its pooling head** | agrees with 316.0M − 12.6M read from the file | **303,361,024** [est] |
| **Projector** [ours] | norm over 1,024 (2,048); Linear(4,096 → 4,096); Linear(4,096 → 2,048), the shape of Qwen3-VL's merger | **25,174,016** [est] |
| State input into the LM [ours] | Linear(7 → 2,048) | 16,384 |
| FAST input embedding and FAST head [ours] | 1,025 × 2,048, and Linear(2,048 → 1,025) | 4,199,425 |
| ViT action head [ours] (stage 2b) | a learned query (1,024), attention over the patch features (4 × 1,024 × 1,024 with biases), LayerNorm (2,048), MLP(1,024 → 1,024 → 56); since 21 Dec its instruction input Linear(768 → 1,024) and a null vector (1,024): 788,480 | 6,096,952 |

**The action expert, our estimate.** The paper gives 28 layers, width 1,024 and 16 heads [src: arXiv 2610.19825, from our notes]. Two more sizes are our choices: the attention uses the LM's shapes (16 query heads and 8 key and value heads of size 128), so the action expert can read the LM's keys and values directly; and the MLP is 3,072 wide, three times the width, which is the LM's own ratio [ours]. The paper's MLP size is not in our notes [check].

| Piece | Arithmetic | Parameters |
|---|---|---|
| Attention in one layer | queries 1,024 × 2,048, keys 1,024 × 1,024, values 1,024 × 1,024, output 2,048 × 1,024 | 6,291,456 |
| MLP in one layer | 3 matrices of 1,024 × 3,072 | 9,437,184 |
| Norms in one layer | 2 × 1,024, plus 2 × 128 | 2,304 |
| 28 layers | 28 × 15,730,944 | 440,466,432 |
| Action input and output, time network, state input | Linear(7 → 1,024), Linear(1,024 → 7), MLP(2,048 → 1,024 → 1,024), Linear(7 → 1,024) | 3,171,335 |
| **Action expert** | | **443,637,767** [est] |

With an MLP four times the width it would be about 0.53B [est].

**The whole v1 model.**

| Part | Parameters | Trains in | Source |
|---|---|---|---|
| Language model layers and final norm | 1,409.4M | stage 2a (after step 400) and the joint run (after step 200) | [src: files] |
| Word table (also the output head) | 311.2M | never [ours] | [src: files] |
| Vision encoder | 303.4M | stage 2b (after step 200), at a low learning rate; fixed in stage 2a | [est from files] |
| Projector | 25.2M | stage 2 | [ours; est] |
| State input and FAST parts | 4.2M | the joint run | [ours] |
| ViT action head | 6.1M | stage 2b, training only | [ours; counted by `vla.count_parts`] |
| Action expert | 443.6M | the joint run | [est] |
| **Base model at the end of stage 2** | 1,720.6 + 303.4 + 25.2 + 4.2 + 443.6 + 6.1 | **about 2,503M ≈ 2.5B** | [est] |
| Video parts (section 7.3) | 16.4M, 8.4M of it the self-flow head | stage 3 (2b with `--video`), training only | [ours; counted by `vla.count_parts`] |
| Self-flow teacher (section 7.4) | an EMA copy of the action expert and the video parts, 460M, never trained | stage 3, training only | [ours; counted] |

### 1.3 The token sequence

The LM is a base model with no chat format, so the layout is our own [ours]. The image markers `<|vision_start|>` and `<|vision_end|>` already exist in the Qwen3 tokenizer [src: `tokenizer_config.json`], although the text-only model was never trained with images.

Robot example in the main run (v2; the stage-4 and stage-5 lines are set out in sections 8.2 and 9.4):

```
<|vision_start|> [5 past frames, 16 tokens each] [current frame, 256 tokens] <|vision_end|>
Wrist camera: <|vision_start|> [256 tokens] <|vision_end|>      (only with a wrist view; a two-arm robot has
                                       "Left wrist camera:" and "Right wrist camera:", 256 tokens each)
Robot: <tag>\nTask: <instruction>\n [STATE]
<memory> … </memory>                   (stage 4: the previous step's memory, input only)
[QUALITY]                              (stage 5: the quality level q, at 0 for the whole run)
<effort> <think> <subtask> <memory> <motion>   (stage 4, on labelled samples; optional when serving, default off)
[FAST tokens]                          (training only, whenever the LM trains)
```

Image-text example (stage 2 co-training):

```
<|vision_start|> [256 image tokens; 64 in v1] <|vision_end|> Question: <question>\nAnswer: <answer>
```

An image with several questions holds them as consecutive `Question: … Answer: …` pairs after one image. Boxes and points are written as text on a 0–1000 grid, for example `Answer: [371, 609, 465, 762]` ([data.md](data.md), step P12). The text loss falls only on the answer (or caption) tokens [ours].

The main run (v2):

| # | Segment | Lives in | Tokens | Cap | Source |
|---|---|---|---|---|---|
| 1 | Current frame of the outside camera | LM | 256, one per patch, and 2 markers | 256 | `vla.n_image` |
| 2 | Past frames, 1 s apart | LM | 16 each | 80 | `v2.HISTORY_TOKENS`; decisions.md, section 13 |
| 3 | Wrist frames, current only | LM | about 262 per view with its words and markers; none without a wrist camera | 2 views | `V2.md`, section 5e |
| 4 | Prompt `Robot: <tag>\nTask: <instruction>\n` | LM | about 25 [est] | 16 + 32 (48 for the task on tracked human hands) | `v2.TAG_CAP`, `batches.TASK_CAP` |
| 5 | State token | LM | 1 | 1 | [dec] |
| 6 | Input memory, then after the quality token effort, think, subtask, updated memory, motion | LM | about 300 to 450 at a full task-level step [est] | 240; 12, 160, 48, 240, 100 | `v2.CAPS`; section 8.2 |
| 7 | Quality token | LM | 1 | 1 | section 9.4 |
| 8 | FAST tokens, training only | LM | | 48; longer chunks are left out of the FAST loss | `vla.FAST_MAX` |
| 9 | Action tokens (one noisy chunk) | action expert | 8; in training 4 × 8, four noise draws that cannot read each other | | `V2.md`, section 5l |
| 10 | Future rows, an 8 × 8 grid over the current picture | action expert | 64, also on the robot | 64 | decisions.md, section 19 |
| 11 | Future queries, training only | LM, behind its sequence, up to layer 30 of 36 | 64 | 64 | decisions.md, section 19 |

A whole LM sequence runs from about 300 to 1,200 tokens, without the future queries. On the robot the action expert's own sequence is 72 tokens: 8 actions and the 64 future rows.

The future targets are 0.8 and 1.6 seconds ahead on robots, rounded to the robot's own rate (4 and 8 steps at 5 Hz), and 0.6 and 1.2 seconds ahead on human video. On robots at 5 Hz both lie inside the action chunk.

**v1 (the pilot)** had 64 image tokens for its single frame, no wrist view, no robot tag, no reasoning in 2b, a FAST cap of 32, 8 action tokens, and 192 video tokens in training: the clean current latent and two noisy ones at t+5 and t+10. The prefix was about 85 tokens [est]. Its actions never read the clean current latent, and the video tokens were dropped on the robot.

### 1.4 Attention: who sees whom

Rows are the tokens that look. Columns are the tokens looked at. ✓ means the row sees the whole block. "c" means causal. ✓sg means the row sees the block's keys and values with the **gradient stopped** (KI). ✗ means never visible. The tables are the main run's (v2).

**The language model and the value expert:**

| looks ↓ / looked at → | IMAGES, PROMPT, STATE | INPUT MEMORY | QUALITY | REASONING | FAST | Recorded actions (clean) |
|---|---|---|---|---|---|---|
| IMAGES, PROMPT, STATE | c | ✗ | ✗ | ✗ | ✗ | ✗ |
| INPUT MEMORY | ✓ | c | ✗ | ✗ | ✗ | ✗ |
| QUALITY | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| REASONING | ✓ | ✓ | ✓ | c | ✗ | ✗ |
| FAST | ✓ | ✓ | ✓ | ✓ | c | ✗ |
| Value expert, V token | ✓sg | **✗** | **✗** | **✗** | **✗** | **✗** (no action at all) |
| Value expert, Q token | ✓sg | **✗** | **✗** | **✗** | **✗** | ✓ |

**The action expert.** "Text and state" is everything in the LM's sequence after the pictures, but never the FAST tokens:

| looks ↓ / looked at → | Pictures | Text and state | Policy's actions | Future rows | LM future queries | FAST |
|---|---|---|---|---|---|---|
| Policy's actions | ✓sg | ✓sg | ✓, their own noise draw only | ✓, hidden on 15% of samples | **✗** | **✗** |
| Future rows | ✓sg | ✓sg | **✗** | ✓ | **✗** | **✗** |

The LM's 64 future queries read everything before them in the LM's sequence, with no gradient stop (on half of the samples, not the FAST tokens), so their loss trains the LM and the vision encoder. No other token reads them. No row reads an action step past the end of the episode. On the robot both rows of this table exist, and the LM's future queries do not.

The bold cells are the rules that matter most, and they are tested:

1. Action tokens never see FAST tokens or the LM's future queries. Both are absent when the robot runs.
2. Action tokens do see the 64 future rows, which the robot also has. The real future frames are only targets of the loss and never an input, so nothing from the future can reach the policy.
3. The future rows never read the actions, so their prediction does not depend on the noisy action chunk.
4. The value expert's V token sees neither the reasoning text, the FAST tokens nor any action, because each of them would leak the answer; its Q token sees the recorded action chunk and nothing else beyond V's view. Neither sees the input memory, which only demonstrations have, nor the quality token, which is computed from them.
5. No LM token ever sees an action-expert token.

**v1 (the pilot)** had no copy of the actions and one noise draw. Its actions read no video token at all, and its video tokens read the policy's own noisy actions:

| v1, looks ↓ / looked at → | LM tokens before FAST | Actions | Clean current frame | Noisy future frames |
|---|---|---|---|---|
| Actions | ✓sg | ✓ | ✗ | ✗ |
| Clean current frame | ✓sg | ✓ | ✓ | ✓ |
| Noisy future frames | ✓sg | ✓ | ✓ | ✓ |

The LM is causal from the first token to the last, image tokens included, because that is how it was trained [ours].

### 1.5 How the action expert attaches

- The action expert has one layer paired with each LM layer [dec]: 28 in v1, 36 in v2.
- Each layer has one attention step. Its queries look at the paired LM layer's keys and values and at the action expert's own, side by side, under the mask above [ours]. This is the layout π0 uses: two sets of weights inside one attention.
- The LM's keys and values are read-only and pass through a stop-gradient first [dec].
- The LM normalises its queries and keys head by head and then rotates them by position, and its cache holds the keys after both steps [src: transformers Qwen3 code]. The action expert does the same to its own queries and keys so the two sets are on the same scale [ours].
- The action expert is trained from scratch, as in π1.

**What is not settled.** The paper's code is not released, so we do not know exactly how its network reads the LM [check]. starVLA's flow head instead feeds each LM layer's output vectors, through a norm and a linear layer, to its own attention [src: starVLA code]. We keep reading keys and values because that is what π1 and the KI paper describe. The starVLA wiring is the fallback if ours proves hard to build.

### 1.6 Position numbers

Qwen3 is a text model with one position number per token, rotated into the queries and keys (RoPE, base 1,000,000) [src: `config.json`]. Each token, image tokens included, takes the next position number in the sequence [ours]. Qwen3-VL gives image tokens three-axis positions, but our LM never saw those, so plain positions are the simpler start.

- **LM:** positions come from the model's own function.
- **Action expert** [ours]: let p be the last position among the LM tokens it reads. Action k gets p + 1 + k. In v1's stage 3 the clean latent of the current frame gets p + 1, and a video latent n steps ahead gets p + 1 + n (n is 5 and 10), so actions and video share one time axis, as π1's positions are "indexed from a shared time origin". The 64 tokens of one latent share that number and are told apart by a learned 8 × 8 spatial embedding.
- Positions never depend on whether FAST or video tokens are present. They do depend on whether reasoning text is present, which is intended: at run time the text is written first. In v2 the past frames come before the current one, in time order, each taking the next position numbers [ours].

---

## 2. Pieces shared by all stages

### 2.1 Data, images, state and actions

The data choices are fixed in [decisions.md](decisions.md), section 2, and described in [data.md](data.md). In short:

- **Robot data:** BridgeData V2 in the copy `IPEC-COMMUNITY/bridge_orig_lerobot`, camera `image_0` only, 256 × 256, 5 frames per second [dec]. Only episodes with a written instruction, about 1.31 million frames before the splits [dec]. 4% of episodes are kept for validation and three whole scenes are held out [dec].
- **Image-text data (stage 2):** about 0.9 million examples in five groups: 250,000 Bridge grounding questions built from the ECoT labels (object lists, boxes, gripper points, gripper traces), 200,000 Visual Genome boxes and points, about 127,000 spatial examples (100,000 SAT questions, VSR, and about 26,000 CLEVR images), VQAv2, A-OKVQA and Visual7W on about 114,000 images, and 200,000 Localized Narratives captions [dec]. Since 21 December, stage 2 leaves out Visual Genome and SAT, and the Bridge grounding set grows towards about 2 million questions (section 6.3). Every web image is resized to 256 × 256 with a plain resize, the same size as the robot frames [ours; data.md, P12].
- **Statistics** for normalisation and the FAST tokenizer are fitted on the training split only [ours].
- **Images:** the 256 × 256 frame goes to the vision encoder unchanged [dec]. Its pixel scaling follows the checkpoint's own processor [check: read `preprocessor_config.json` and match it exactly].
- **One function** prepares images in the training loader and in the simulator client [dec]. starVLA uses two different resize calls [src: starVLA code]. We avoid that.
- **Augmentation** (stage 2 onward, decided on practice layouts): random crops and colour jitter applied in training only [dec].
- **Aspect ratio:** Bridge was recorded at 640 × 480 and stored at 256 × 256. On day 1, check whether it was squashed or cropped, and treat simulator frames the same way [ours].
- **State:** 7 numbers: x, y, z, roll, pitch, yaw, gripper. The dataset's unused eighth entry is dropped [src: open-pi-zero Bridge config]. The first 6 are q01/q99-normalised. The state enters the LM as one token and is also added to every action token [dec].
- **Actions:** 7 numbers per step: changes in position and rotation, and the gripper [dec]. For the gripper, 1 means open [src: open-pi-zero]. The 6 motion numbers are q01/q99-normalised.
- **Chunk:** by default predict 8 actions (1.6 seconds) and execute 4 [dec]. If an episode ends early the chunk is padded with the last action and the padding is left out of the loss. Chunk length, the number executed and chunk blending are tuned in stage 2 (section 6.5).
- **Time sampling:** τ = 0.999 · Beta(1.5, 1) + 0.001, which favours the noisy end [src: KI paper]. 10 Euler steps at run time [dec].

### 2.2 How later stages build on the base model

Stage 3 is not a fine-tune: it is the stage-2b run again with video prediction added, compared with plain 2b step for step (section 7; decisions.md, section 9). Since 21 December stages 4 and 5 are not fine-tunes either: reasoning and the value expert join the same joint run from the stage-2a checkpoint, and each is measured by switching it off at test time (sections 8 and 9; decisions.md, sections 10 to 12) [dec]. The fine-tune forms and defaults below are kept for debugging runs on a finished checkpoint. There are no control runs for now. Any new module is zero-initialised where that is possible, so that at step 0 the fine-tuned model gives the same actions as the checkpoint it started from; this is the strongest wiring test available [ours].

**Fine-tune defaults** for stages 3 to 5 [ours]: a fresh AdamW optimiser (β = 0.9, 0.95; weight decay 0; gradient clipping at 1.0), a 200-step warm-up, then a constant learning rate. The action expert trains at 1e-4.

**The honest limit:** a test-time switch shows how much the trained model relies on a piece, not what training with it did to the rest of the model; only a separately trained run shows that [dec].

### 2.3 Model forms, memory and time

| Form | What trains | Card |
|---|---|---|
| Tiny: the stage-1 policy, about 36M | everything | 11 GB |
| Base: the stage-2 model | everything except the word table (after the frozen start) | 48 GB: one card with activations recomputed, or up to four with FSDP |
| Fine-tune L: vision encoder, projector and word table frozen | LM layers, FAST parts, action expert | 48 GB |
| Fine-tune E: vision encoder, projector and LM frozen | action expert and the stage's new modules | 48 GB |

**Memory, all estimates.** Training a weight with AdamW in mixed precision takes about 16 bytes: the weight, its gradient and AdamW's two running averages. A frozen weight held in 16-bit numbers takes 2 bytes. Activations come on top.

| Form | Arithmetic | Weights and optimiser [est] |
|---|---|---|
| Base, word table frozen | 2.19B × 16 + 0.31B × 2 bytes | about 36 GB |
| Base, with FSDP over four cards | 36 GB / 4 | about 9 GB per card |
| Fine-tune L | 1.88B × 16 + 0.64B × 2 bytes | about 31 GB |
| Fine-tune E | 0.44B × 16 + 2.05B × 2 bytes | about 11 GB |
| Running only, 32-bit | 2.50B × 4 bytes | about 10.0 GB |
| Running only, 16-bit | 2.50B × 2 bytes | about 5.0 GB |

On one card the base form leaves about 12 GB of 48 for activations. The pilot (section 4) confirmed that a same-size stand-in trains on one card only with activations recomputed, at a micro-batch of 32. FSDP over several cards would remove most of that pressure [est].

**Time.** At the pilot's 15.7 examples a second on one 48 GB card [measured on a stand-in with random data], stage 2a's 2,000 × 256 = 512,000 image-text examples take at most about 9 hours per language model (they skip the action expert and the vision encoder's backward pass, so they should be faster), and a stage-2b run of 5,000 × 256 = 1.28 million robot examples takes about 23 hours, 20,000 steps about 3.8 days and 50,000 steps about 9.4 days, plus 30% to 100% for the image-text batch that now comes on every step [est: arithmetic; decisions.md, section 1]. Each later fine-tune of 4,000 × 128 = 512,000 examples takes about 3 to 8 hours, from the pilot's speeds with parts frozen [est]. The pilot ran without real data loading, without the image-text steps and with the old vision encoder, so real training will be somewhat slower. Four cards are not measured [dec].

---

## 3. What was checked, and the tests before any long run

### 3.1 The language model

1. **Sizes.** 28 layers, width 2,048, MLP 6,144, 16 query heads and 8 key and value heads of size 128, vocabulary 151,936, tied word table, RoPE base 1,000,000, context 32,768 [src: `config.json`]. Apache-2.0 [src: model card].
2. **Base, not chat.** `Qwen/Qwen3-1.7B` is the post-trained chat model with a thinking mode switched on by default, and `Qwen/Qwen3-1.7B-Base` is the pretrained model it was built from [src: model cards]. We use the Base model [dec].
3. **Tied word table.** The output head has no weights of its own. Freezing the word table also freezes the output head. Answers and subtask text use ordinary words the LM already knows, and FAST tokens have their own small head [ours].
4. **Attention.** The LM is causal. Queries and keys are normalised per head before the position rotation [src: transformers code].

### 3.2 The vision encoder

1. **Sizes.** Width 1,024, 24 layers, MLP 4,096, 16 heads, patch 16, image 256, so 256 patch tokens with no resizing [src: `config.json`; research notes]. Apache-2.0 [src: model card].
2. **Pooling head dropped.** The checkpoint ends in an attention-pooling head meant for whole-image matching. We use the patch tokens before it, as SimVLA 2.0 does ("retaining patch tokens and discarding the classification head") [src: SimVLA 2.0 paper].
3. **The text tower is not used.** The checkpoint also holds SigLIP 2's text encoder. Stage 1 uses a text encoder separately (section 5); stage 2 does not load it [ours].

### 3.3 SimVLA 2.0's training code

1. **Learning rates.** The Bridge script trains with a base rate of 1e-4 and a vision multiplier of 0.05 (`--learning_rate 1e-4 --learning_coef_vision 0.05`) [src: `training/train_bridge.sh`].
2. **Frozen start.** For the first 1,000 steps (`--freeze_steps 1000`) the vision tower, the text embedding and the action transformer core get a learning rate of 0; only the action heads train [src: `update_group_lrs` in `train_simvla2.py`].
3. **No ramp in their Bridge run.** The code has an optional linear warm-up of 2,000 steps after the frozen start (`--use_warmup`, `--warmup_steps 2000`), but the Bridge script does not switch it on, so there every rate jumps to its full value at step 1,000 [src: same files]. We switch the ramp on [dec].
4. **Their setting is not ours.** They train with no LM, absolute hand-position actions, a chunk of 30, and a patched simulator [src: research notes]. We copy only the vision learning rate and the frozen start.

### 3.4 starVLA

1. **A loading flag we do not copy.** It loads with `ignore_mismatched_sizes=True`, which silently replaces weights of the wrong shape with random numbers [src: starVLA code]. We load strictly.
2. **Two noise draws per example.** The LM runs once per example and the action head runs twice with different noise [src: starVLA code]. Worth copying [ours].
3. **Its evaluator** blends overlapping chunks, re-plans every step and runs 120 steps per episode [src: starVLA code]. These are among the levers we try on practice layouts (section 6.5); the 120-step limit is not used for reported scores.
4. **Its learning rates** are 1e-5 for the LM and 1e-4 for the action network, with AdamW β = (0.9, 0.95) and clipping at 1.0 [src: starVLA config]. Ours are the same.

### 3.5 Tests that must pass before any long run

1. **Weights.** Load strictly, with no missing or unexpected weights, and compare three weights of each pretrained part with the published files [dec].
2. **The LM still works.** On 1,000 text-only passages, the next-token loss through our code (with image, state, FAST parts and action expert off) equals the plain transformers loss to within 1e-3 relative [dec; tolerance ours].
3. **The vision encoder still works.** On 100 Bridge frames, our patch tokens equal those of the reference implementation to within 1e-3 relative [ours].
4. **Image path.** Our preparation function gives the same pixel values as the checkpoint's processor, and the prompt holds exactly 64 image tokens.
5. **Read-only cache.** The LM's keys and values are identical before and after the action expert runs.
6. **Who trains.** During the frozen start, the vision encoder and LM are bit-identical after 10 steps and the new parts have changed. After unfreezing, every part that should train has changed and the word table is bit-identical.
7. **Saving and resuming,** on one card and under FSDP: stop a run and restart it, and the loss curve and data order must continue unbroken.

### 3.6 Still to be checked

- How the network in arXiv 2610.19825 reads the LM, and its MLP size.
- The token counts of prompts, subtasks and FAST tokens under the Qwen3 tokenizer.
- Whether a state token placed in the prompt disturbs the LM's text ability.
- Whether 1e-5 is a high enough learning rate for an LM that, under KI, learns only from token losses. It is watched through the FAST accuracy and the image-question accuracy in stage 2.
- Whether recomputing activations works together with reading the LM's keys and values, on one card and under FSDP.

---

## 4. Stage 0: the memory and speed pilot

The pilot ran on 20 December 2026 on one 48 GB card and one 11 GB card. It used a stand-in of about the same size as the new model: the previous design's language model and its 407M vision encoder (Qwen3-VL-2B) with a 443M stand-in action expert, fed random data with no data loading, using PyTorch's built-in attention, fp32 weights with bf16 autocast, and AdamW. Every figure in this section is **measured on a stand-in with random data; real training will be somewhat slower**.

| What trains | Activations recomputed | Micro-batch | Peak memory | Examples a second |
|---|---|---|---|---|
| Vision encoder and action expert (language model frozen) | no | 64 | 22.2 GB | 60.7 |
| Language model and action expert (vision encoder frozen) | no | 16 | 41.6 GB | 21.5 |
| Everything | no | 8 (16 ran out of memory) | 44.1 GB | 9.6 |
| **Everything** | **yes** | **32** | **43.5 GB** | **15.7** |
| Everything | yes | 64 | 46.9 GB | 17.9 |

- **The setting to plan with** is the bold row: everything trains, activations recomputed, micro-batch 32, with 8 micro-batches accumulated for a batch of 256. The micro-batch of 64 is too close to the 48 GB limit to rely on.
- **Running for testing** (batch 1, one language-model pass and 10 action-expert steps per chunk): on the 48 GB card, fp32 used 10.4 GB at 348 ms per chunk and bf16 5.2 GB at 477 ms; on the 11 GB card, fp32 used 10.4 GB at 272 ms and fp16 5.2 GB at 275 ms. So simulator testing runs on 11 GB cards at full precision, which the test settings require [dec].

**Still open.**

1. Speed on several cards with FSDP. Not measured; the four-card figures in [decisions.md](decisions.md), section 1, are guesses.
2. An 8-bit optimiser, which would free memory for a larger micro-batch.
3. Speed with real data loading and the image-text steps.
4. The new SigLIP 2 vision encoder, which is smaller (303M against 407M) but gives 256 patch tokens per frame before the projector merges them.
5. The step-0 tests of section 3.5 and the save-and-resume test, which need the real model.

---

## 5. Stage 1: flow matching, from a toy to a tiny policy

Stage 1 does not use the stage-2 model. It runs on an 11 GB card.

**What is added.**

1. **A two-dimensional toy** (done). A path must go around an obstacle, and half the training examples go left and half go right. A plain regression model predicts the average path, which goes straight into the obstacle. A flow-matching model produces paths that go one way or the other.
2. **A tiny policy (about 36M parameters) on Bridge** [ours]. It exercises the data pipeline, normalisation, flow matching, chunking and the simulator client.

**Layers** [ours]. A ResNet-18 with ready-made weights, giving 64 tokens of width 512. One text token from a frozen, cached SigLIP2-B/16-256 embedding of the instruction, and one state token. Eight action tokens, each joined with an embedding of τ. A transformer of 8 layers, width 512, 8 heads, in which the conditioning tokens cannot see the actions. Output Linear(512 → 7).

**Loss and training.** The masked MSE between the predicted velocity and ε − x over the valid chunk steps. Learning rate 1e-4 (ResNet 1e-5), 500-step warm-up [ours]. AdamW (0.9, 0.95), weight decay 0, clipping 1.0 [copied: SimVLA's Bridge recipe, [paper](https://arxiv.org/abs/2602.18224)]. **5,000 steps × batch 256** [dec].

**Checks that must pass.**

1. Overfit one batch of 32 examples: the loss falls by at least 95% [ours].
2. Normalisation round trip is exact to 1e-6, and the gripper means 1 = open in both dataset and simulator client.
3. **Pass mark [dec]:** on held-out data, the sampled chunk beats "always predict the average action".
4. Zeroing the image, or swapping in another task's text, raises the validation loss.
5. Feeding a training episode through the simulator-client code path gives the same actions as offline inference, bit for bit.
6. The four standard tasks run once. There is **no simulator pass mark** [dec].
7. Saving and resuming is tested on purpose.

---

## 6. Stage 2: the base model

### 6.1 What is built

The LM (Qwen3-1.7B-Base), the vision encoder (SigLIP 2 L/16-256), the projector, the action expert (section 1.5), the state inputs, the FAST parts and the ViT action head [dec]. Stage 2 runs in two parts, following π1's joint recipe ([decisions.md](decisions.md), section 8) [dec]. **Stage 2a** ("connect") trains the projector and then the LM on image-text data alone, with the vision encoder fixed, so the LM learns to read the image tokens before it sees robot data. **Stage 2b**, the joint run, starts from the stage-2a checkpoint, adds the action expert, the state inputs, the FAST parts and the ViT action head, and trains everything together on robot data and image-text data from its first step; the vision encoder joins after a short warm-up and learns first from actions. KI is on from the start of stage 2b [dec].

### 6.2 How the parts attach

- **Inputs:** pixel values [B, 3, 256, 256], prompt token ids, state [B, 7], noisy actions [B, chunk, 7], and up to 33 FAST token ids. **Outputs:** a velocity [B, chunk, 7] from the action expert, and FAST logits over 1,025 classes.
- **Projector** [ours]: take the 16 × 16 grid of patch tokens, join each 2 × 2 group into one vector of 4,096 numbers, apply a norm and an MLP(4,096 → 4,096 → 2,048). This is the shape of Qwen3-VL's merger, which does the same 2 × 2 compression [src: arXiv 2511.21631].
- **Two passes** [ours]. Pass 1 runs the LM over the prefix and the FAST tokens, keeping each layer's keys and values. Pass 2 runs the action expert, which reads those keys and values cut to the prefix, with the gradient stopped. Because no LM token ever sees an action-expert token, this gives the same values as one joint pass.
- **Action tokens are bidirectional** among themselves [copied: π0 and open-pi-zero].
- **State input into the action expert** [ours]. Under KI the LM's state token is trained only through token losses, so Linear(7 → 1,024)(state) is also added to each action token.
- **FAST parts** [ours]: an input embedding with 1,025 rows (1,024 codes plus an end token) and a separate head Linear(2,048 → 1,025) on the LM's last layer. This leaves the 151,936-word table untouched.
- **FAST tokenizer:** fitted on normalised chunks from the training split, vocabulary 1,024 [copied: miniVLA on Bridge, [paper](https://arxiv.org/abs/2608.10484)], starting from the public `physical-intelligence/fast` tokenizer. Chunks longer than 32 codes are dropped from the FAST loss and their share is logged [ours].
- **ViT action head** [ours, after π1 section 3.1]: one learned query attends over SigLIP's 256 patch features, then LayerNorm and an MLP(1,024 → 1,024 → 56) predict the normalised 8 × 7 action chunk from the image, with an ℓ1 loss over the valid chunk steps. Since 21 December the query also reads the instruction: the cached SigLIP 2 base text embedding of the instruction (768 numbers, stage 0, P7) goes through Linear(768 → 1,024) and is added to the query; a frame without one, and 10% of training frames, use a learned null vector instead (`--vit-head-text`, on by default in 2b). Both start at zero, so an older head loads and works as before. The head does not run when the robot acts. π1 trains its vision encoder with an ℓ1 action-prediction loss among its own objectives. The head reads the encoder's output, not the projector's, so the loss shapes the encoder itself and not the LM's input. Its gradient reaches only the head and the vision encoder; the KI path between the action expert and the LM is untouched. Weight 0.25, `--vit-action-loss-weight` (0 turns it off) [dec; weight ours].
- **Reference for KI:** LeRobot's `fineart_vla` stops the gradient on the VLM's keys and values for the action queries and adds FAST and text losses on the VLM. Our mask and gradient tests are checked against it [dec].

### 6.3 Co-training with image-text data

- **Stage 2a:** image-text examples only, at full weight, 2,000 steps (section 6.4) [dec].
- **Stage 2b:** every optimiser step adds a batch of image-text examples to the robot batch, and the next-token loss on answer and caption tokens is added with weight 0.1 [weight copied: NEO-VLA, Section 4.3]. That is about 1:10 between grounding and action loss, the best of ST4VLA's ratios (1:1 47.2, 1:10 71.7, 1:20 68.3); the old every-other-step mode was about 1:20 and stays available as `--text-every 2` [dec; decisions.md, section 8].
- The mix ([data.md](data.md), step P12): A, Bridge grounding, 250,000 (object lists, boxes, gripper points and five-point gripper traces on our own `train` frames); B, Visual Genome boxes and points, 200,000; C, spatial (SAT, VSR, CLEVR); D, VQA (VQAv2, A-OKVQA, Visual7W); E, Localized Narratives captions, 200,000 [dec].
- The mixes are one table, `MIXES` in `imagetext_loader.py` [dec; shares ours]. Stage 2a: A 40%, D 30%, E 30%. Stage 2b: A 40%, F (varied robot and simulated scenes) 20%, the small spatial sets VSR and CLEVR 15%, D 13%, E 12%. Visual Genome (B) and SAT are left out of both: VLM4VLA found generic image-text tuning did nothing for control, and the gate needs neither. Within a bucket every record is drawn equally often, however many D7 shards it comes from, so the Bridge grounding set can grow to about 2 million questions without changing its share. A batch of 256 on every step over 20,000 steps is about 5.1 million draws [our arithmetic].
- The stage-2a checks (held-out VQAv2 accuracy and Bridge box IoU) are rerun at every saved checkpoint of stage 2b. If either drops by more than 5 points, the image-text weight is raised from 0.1 to 0.3 [dec].
- Box and gripper answers are in the mix. That is safe for stage 4, which trains and tests only `Subtask:` text; a later stage that wrote boxes or gripper positions as thinking text would need the trace questions held back [dec].
- Why: the LM has never seen an image. The image-text loss teaches it to read the projector's tokens and keeps its ability to write text, which stage 4 needs. NEO-VLA reports that after action-only training its model "cannot produce valid text", while its co-trained model kept its understanding scores within 1.5 points [src: NEO-VLA, from the research notes]. Those were two different runs of a different design, so this is a reason, not a prediction.

### 6.4 Losses and schedule

**Stage 2a, "connect"** [dec; our choice; [decisions.md](decisions.md), section 8]:

| Part | Steps 0 to 399 | From step 400 | Source |
|---|---|---|---|
| Projector | warm-up over 50 steps to 3e-4 | down to 1e-4 over 200 steps, then constant | 1e-4 [copied: starVLA config; SimVLA 2.0]; warm-up and 3e-4 [ours, between 1e-4 and LLaVA's 1e-3; decisions.md, section 8] |
| LM layers and final norm | frozen | rises over 200 steps to 2e-5, then constant | rate [copied: LLaVA-1.5's language-model rate]; ramp [ours] |
| Vision encoder | frozen | frozen | [dec: VLM4VLA Table 4; Prismatic, PaliGemma, BitVLA] |
| Word table | frozen | frozen | [ours] |

Over the last 15% of 2a (steps 1,700 to 1,999) every rate cools down along a half cosine to a tenth of its value [ours; decisions.md, section 8]. The 2a mix is Bridge grounding 40%, VQA 12%, captions 48%.

- Loss: CE_text on answer and caption tokens, weight 1. 2,000 steps × batch 256 = 512,000 examples, close to LLaVA-1.5's 558,000-example alignment stage [dec]. The vision encoder runs without a graph, so 2a is cheaper per step than before.
- At step 400 the projector alone has trained. `train.py` scores the gate on that model (the same held-out questions as the final gate, with and without shuffled images), writes the scores to `gate-baseline.json` and the weights to `baseline.pt`, and only then lets the LM train [ours].
- It runs for both language models (Qwen3 and Granite). The gate scores are an early comparison of the two [dec].
- **The gate before stage 2b** (section 6.6, check 6): shuffled images clearly lower, and VQAv2 and the Bridge box score each clearly above the projector-only baseline [dec; thresholds ours].
- `--recipe old` brings back the schedule of 20 December 2026: about 7,000 steps over every record, the vision encoder joining at step 500 at 1e-5.

**Stage 2b, the joint run:**

- **Every step:** L = CE_FAST + α · L_flow + 0.25 · L1_ViT + 0.1 · CE_text, with **α = 1** [α src: KI paper; 0.1 copied: NEO-VLA; 0.25 ours]. Robot and image-text batches are both 256.

| Part | Steps 0 to 199 | Steps 200 to 499 | From step 500 | Source |
|---|---|---|---|---|
| Action expert, projector, state inputs, FAST parts, ViT action head | 1e-4 | 1e-4 | 1e-4, constant | [copied: starVLA config; SimVLA 2.0] |
| Vision encoder | frozen | rises over 300 steps to 5e-6 | 5e-6, constant | rate [copied: SimVLA 2.0, Table 12 and code]; start and ramp [dec, 21 Dec research round] |
| LM layers and final norm | frozen | rises over 300 steps to 1e-5 | 1e-5, constant | rate [copied: starVLA; check, section 3.6]; start and ramp [dec, 21 Dec research round] |
| Word table | frozen | frozen | frozen | [ours] |

- The vision encoder and the LM wait 200 steps so that the new parts which pass gradient into them (the FAST head, the state token and the ViT action head) have left their random starts first, then both rise over 300 steps and reach their full rates at step 500 [dec; decisions.md, section 8, "21 December, research round"]. Until then (first plan: vision at 300 over 500 steps, LM at 1,000 over 2,000) the LM sat out a fifth of the 5,000-step go/no-go run.
- While the LM is frozen, the projector learns from the FAST loss and the image-text loss passed back through the frozen LM; KI stops the flow loss before it reaches the LM.

| 2b setting (21 Dec research round) | Value | Flag | Source |
|---|---|---|---|
| Gradient clipping | two clips at 1.0: the backbone (LM, vision encoder, projector, state token, FAST parts, ViT head) and the action expert (with the video parts in stage 3); both norms logged before clipping | `--clip-mode split` (`joint`: one clip) | [ours; decisions.md, section 8] |
| Evaluation EMA | float32 EMA of every trained weight, decay 0.999 (0.9998 in run v2's Stage 2b, which also cools the learning rate to 0.02 of its peak from step 660,000 of 750,000) with the warm-up min(d, (1 + s) / (10 + s)), updated every 10 steps on the CPU; saved in checkpoints and `final.pt` | `--eval-ema` (0 = off), `--eval-ema-every`, `--eval-ema-device` | [ours; common practice in open VLA code] |
| ViT action head | its query reads the instruction: query + Linear(768 → width) of the cached SigLIP 2 text embedding (stage 0, P7); a learned null vector without one, and for 10% of training frames | `--vit-head-text`, `--vit-text-dropout` | [ours] |
| Training crop | 80 to 100% of the area, shape ratio 0.9 to 1.1, then colour jitter; evaluation sees the whole frame | `--crop-scale`, `--crop-ratio`, `--no-image-aug` | [copied: open-pi-zero and Octo crop values] |
| Vision-gradient check | every 100 steps, the gradient norm reaching the vision encoder from the FAST, ViT-head and image-text losses, on 8 examples each; does not change training | `--grad-diag-every`, `--grad-diag-samples` | [ours] |
| Validation extras | ViT head ℓ1 against always predicting the average action (and with the null vector); action accuracy at 0.05, 0.1, 0.2, 0.3, 0.5 (all 7 numbers within t, open-pi-zero style); share of predicted numbers outside −1 … 1 | none | [copied: open-pi-zero's accuracy; ours] |
- No long projector-only stage: Prismatic found it unnecessary, Molmo skips it, and π1 describes none [src: research notes]. Stage 2a's 400 projector-only steps are the only exception, and they also give the gate its baseline.
- AdamW (0.9, 0.95), weight decay 0, clipping 1.0 [copied: SimVLA 2.0; starVLA uses the same].
- **5,000 steps × batch 256** of stage 2b for the go/no-go run, counted from the start of stage 2b, then the same run continues to 20,000 to 50,000 steps or more, with the learning rate constant after the ramp so nothing is wasted [dec].
- bf16 mixed precision, one to four 48 GB cards on one machine with FSDP, chained jobs that resume across the two-day limit [dec].
- `--recipe old` brings back the old 2b: image-text on every other step with the old mix, the vision encoder ramping with the LM from step 1,000, no ViT head loss, one gradient clip, no evaluation EMA and the old crop (90 to 100% of the area, ratio 0.95 to 1.05).

**Run time:** one LM pass over the prefix (about 85 tokens), 10 Euler steps of the action expert on the stored keys and values, then execute part of the chunk. FAST tokens are never generated at run time.

### 6.5 Levers tried on practice layouts

All of these are chosen on the practice layouts (ids 1000 to 1099), never on test tasks [dec].

| Lever | Kind | How it is chosen |
|---|---|---|
| Steps executed per chunk (1, 2, 4 or all), re-planning after every step | run time | One checkpoint, each setting on the same practice layouts |
| Blending overlapping chunks (action ensembling) | run time | As above |
| Chunk length (8 or 16, for example) | training | Switched when the run continues; kept if practice scores do not get worse |
| Image augmentation: random crops and colour jitter | training | As above |
| Action normalisation: per-dimension q01/q99 statistics, gripper handling, clipping, checked by a round trip | training and run time | Checked by unit tests first, then as above |
| Step limit | run time, diagnostic only | Tried on practice layouts to see how many failures are time-outs. Reported scores always use the standard limit |

A training lever switched on mid-run is a before-and-after check, not a controlled comparison [dec].

### 6.6 Checks that must pass

1. **The step-0 tests** of section 3.5.
2. **KI gradient test.** A backward pass on L_flow alone leaves every LM, projector, vision-encoder and ViT-head gradient empty or exactly 0. One on CE_FAST alone leaves every action-expert and ViT-head gradient exactly 0. One on L1_ViT alone reaches only the ViT head and the vision encoder.
3. **Mask tests.** Changing the FAST token ids leaves the action expert's output bit-identical. Changing the noisy actions leaves the LM's logits bit-identical.
4. **FAST round trip.** decode(encode(chunk)) has a maximum normalised error below 0.02 on 10,000 validation chunks [ours]. Waived on 21 December for scale 10 (largest error 0.116 on 5,000 chunks), because finer scales put most chunks over the 32-code cap ([decisions.md](decisions.md), section 8).
5. **Agreement with `fineart_vla`** on the mask for action queries.
6. **The LM reads images: the stage-2a gate, before stage 2b starts** [dec; thresholds ours; [decisions.md](decisions.md), section 8]. On held-out questions ([data.md](data.md), P12) the gate measures VQAv2 exact match and the share of Bridge box questions with IoU ≥ 0.5, with real and with shuffled images. It passes if (a) for both, the real-image score beats the shuffled one by at least max(2 points, 3 standard errors of the difference), and (b) both rise over the projector-only baseline of step 400 by at least max(5 points, 3 standard errors). The absolute numbers and the old bars (VQAv2 ≥ 60%, half of the boxes) are still reported. If it fails, stage 2a trains longer. The same scores are tracked through stage 2b (section 6.3).
7. **Who trains.** In stage 2a the vision encoder's weights stay bit-identical; in stage 2b they stay bit-identical through the warm-up and change after it [ours; smoke_test.py].
8. **The LM keeps its text.** Next-token loss on a small held-out set of plain text is logged before and during training [ours].
9. **Offline.** Validation flow loss and chunk error beat stage 1 on the same held-out episodes.
10. **Go/no-go [dec].** After the first 5,000 steps of stage 2b the model scores about 15% or more on the practice layouts. If not, the cause is found and it trains for longer, decided from validation loss and practice layouts, never from test scores.

**Later, if wanted:** starting the vision encoder from CAIP's action-trained SigLIP 2 L/16 weights (`yuvansharma/caip-vitl256`, MIT), which were trained on human hand video, not Bridge [src: research notes]; the KI-off comparison and more seeds as ablations.

---

## 7. Stage 3: predicting future video

**This section describes v1's stage 3.** The main run (v2) does not predict video. It predicts V-JEPA 2.1 features in the same joint run (section 1.4 and [decisions.md](decisions.md), section 19). Notes about v2 in the rest of this section describe its earlier design, which predicted Wan latents.

Stage 3 follows π1, section 3.3, as closely as our scale allows: the stage-2b run again, with video prediction added to the action expert. The choices and their sources are in [decisions.md](decisions.md), section 9.

### 7.1 What is added

- **The run.** `train.py --stage 2b --video` starts from the same stage-2a checkpoint as plain 2b, with the same seed, data order and steps [dec]. Every part that plain 2b has starts with bit-identical weights (the video parts draw from their own seed), the robot samples come in the same order, and the action noise and times come from the same random-number stream. The video noise, times and self-flow tokens come from a second stream. So the two runs differ only in the video part, and we compare them step for step [dec].
- **The sequence.** In the same pass as the 8 action tokens, the action expert takes 64 clean tokens of the current frame's latent and 128 noisy tokens of the latents of frames t+5 and t+10 (1 and 2 seconds ahead). It predicts the actions' velocity and the future latents' velocity together, both by conditional flow matching [src: π1, section 3.3].
- **What the video can change.** Knowledge insulation stops the video gradient at the language model's keys and values, as it stops the action gradient [src: π1, section 3.3]. So the video loss trains only the action expert and the video parts. The vision encoder and the language model train exactly as in plain 2b, from the FAST loss, the ViT action head and image-text [dec].
- **At run time** v1 drops the video tokens; the actions come out the same, and the robot is no slower [src: π1, section 3.3]. v2 has no video tokens and runs no VAE (section 1.4).
- **What comes next.** `--video` is one flag on the 2b run and combines with the others. Stage 4 adds reasoning into the same run; the final π1-style run is 2b plus video plus reasoning [dec].

### 7.2 The latent cache

- **VAE:** Wan 2.1 (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, subfolder `vae`), frozen: 16 latent channels, 8× spatial compression [src: Wan config].
- Each frame is encoded alone as a one-frame clip. P8 keeps the mean of the latent distribution, normalised per channel with the VAE's published constants [copied: LeRobot's FastWAM policy]. One frame gives 16 × 32 × 32 numbers, 32,768 bytes in 16-bit.
- **Rescaling.** On Bridge the cached channels come out with standard deviations of 0.29 to 0.51, not 1 [measured, P8]. The video parts rescale each channel to unit scale, (z − mean) / std, with statistics from 4,096 frames of the cache's training episodes, drawn when the run starts and kept in the checkpoint [ours]. Flow matching mixes data with unit-scale noise, so unscaled latents would carry 4 to 12 times less signal power at every noise level.
- **Coverage.** The cache holds about 9,000 of the stage-2 training episodes and 300 validation episodes, whole, spread evenly over tasks (data.md, P8). Both runs draw robot samples from every training episode in the same order; a sample from a cached episode carries the video loss, any other trains exactly as in plain 2b [ours]. About a quarter of the robot samples carry video with this cache. Encoding all stage-2 frames (about 40 GB, about 3 to 4 GPU-hours on 11 GB cards) would give every sample video, as in π1, and needs no code change [est].

### 7.3 How it attaches

- **Targets:** [B, 2, 16, 32, 32] for t+5 and t+10, clamped to the last frame at episode end, cut into 4 × 4 patches to give [B, 128, 256]. The current frame's latent [B, 16, 32, 32] gives 64 more tokens the same way [ours].
- **Video input:** Linear(256 → 1,024) of each patch, plus a learned 8 × 8 spatial embedding [ours]. The noise level enters through the norms, not the input (below).
- **Time conditioning:** one shared time projection, sinusoidal(τ) → Linear(1,024 → 1,024) → SiLU → Linear(1,024 → 6 × 1,024), gives a scale and a shift for the attention norm, the MLP norm and the final norm; each layer adds its own offsets, zero-initialised; each token takes the scale and shift of its own noise level: 0 for the current frame, the video time for the future frames [src: π1, section 3.3]. The norm becomes RMSNorm(x) · (1 + scale) + shift. The last Linear of the projection is zero-initialised too, so every adaptive norm starts as the plain norm [ours; DiT's adaLN-Zero]. The action tokens keep stage 2b's π0-style time input and plain norms, so that a video weight of 0 reproduces plain 2b; `--action-adarms` gives them the adaptive norms too, as π1 does [ours].
- **Video output:** after the expert's final norm (adaptive), Linear(1,024 → 256), zero-initialised [ours].
- **Who sees whom** (section 1.4): video tokens see the language model's keys and values (gradient stopped), the noisy action tokens and every video token; in v1, action tokens never see a video token [src: π1, section 3.3]. In v2 they see the 64 clean tokens of the current frame, never a noisy one.
- **Positions** in v1 (section 1.6): the current frame at p + 1, t+5 at p + 6, t+10 at p + 11 [ours].
- **Parameters:** 16.4M of video parts, 8.4M of them the self-flow head [counted].

### 7.4 Noise, losses and training

- **Action noise:** unchanged, τ = 0.999 · Beta(1.5, 1) + 0.001 [src: π1, section 3.3, π0's schedule].
- **Video noise:** heavily skewed towards noise, τ_v = sigmoid(N(0, 1) + ln 3): median 0.75, 86% of draws above 0.5 [src: π1 says "heavily noise-skewed"; the form and the shift follow Self-Flow's video setting, α = 2.95]. Each sample draws τ and τ_v independently, τ_v from its own random-number generator [src: π1, section 3.3].
- z_τ = τ_v · ε + (1 − τ_v) · x_v, and the target velocity is ε − x_v. L_video is a plain mean squared error over the latent numbers of samples with cached latents [ours].
- **Self-flow** [src: π1, section 3.3; Chefer et al. 2026, sections 3.3 and A.3]. Each sample draws a second video time s; 10% of its future-frame tokens take s, the rest take τ_v. An EMA copy of the action expert and the video parts (decay 0.9999, with the warm-up min(0.9999, (1 + n) / (10 + n)) at step n [ours]) sees every future-frame token at the cleaner level, min(τ_v, s), with the same actions. The student's residual stream after layer 0.3 L (8 of 28 for Qwen3, 12 of 40 for Granite), through a projection head MLP(1,024 → 2,048 → 2,048 → 1,024), is pulled towards the teacher's after layer 0.7 L (20 and 28) by cosine similarity. L_self-flow is the mean of 1 − cosine over the future-frame tokens.
- **Loss:** L = L_2b + **0.1** · (L_video + **0.8** · L_self-flow), where L_2b is plain 2b's CE_FAST + L_flow + 0.25 · L1_ViT + 0.1 · CE_text [dec; Self-Flow's γ = 0.8].
- **Logged:** the video loss, the self-flow term, the video loss split by the action noise level τ (bins 0–0.25, 0.25–0.5, 0.5–0.75, 0.75–1), and the share of robot samples with video. At each validation, on held-out frames of the cached validation episodes: the video loss with the actions noised as in training, with clean actions and with pure-noise actions at the same video noise, and the one-step estimate of the future, x̂ = z_τ − τ_v · v̂, against copying the current frame.
- **Schedule and settings:** those of stage 2b (section 6.4). The video parts train with the new parts at 1e-4. The action expert recomputes its activations in the backward pass when video is on [ours].
- **Cost over plain 2b** [est; our arithmetic, not measured]: about 20% more compute per step, nearly all in the expert, whose sequence grows from 8 to 200 tokens (one pass forward, one recomputed, one backward, plus the teacher's pass through 70% of it); and about 3 to 5 GB more memory: the teacher (1.8 GB), the video parts and their optimiser state (0.3 GB), and the expert's activations. The pilot measured 43.5 GB at a micro-batch of 32 on a 48 GB card, so the video run needs a micro-batch of 16 there, or the 71 GB slice at 64. The first job prints the peak memory.
- **Debug check before the real run:** `--video-debug-from <a 2b checkpoint>` starts every non-video part from a finished 2b run and trains a few hundred steps, to see the video loss fall and the action-noise split open up. It is a check, not the comparison [dec].

### 7.5 Checks that must pass

On the small stand-ins of both language models (`smoke_test_video.py`; README of stage 2 for the numbers):

1. **Weight zero.** With the video weight at 0, the run gives the same losses as plain 2b at every step and the same weights at the end, to float rounding [dec].
2. **No video at run time (v1).** Dropping the video tokens leaves the action velocity the same to float rounding; new video latents leave it bit-identical [dec].
3. **Insulation.** The video loss and the self-flow loss reach only the action expert and the video parts: exactly zero gradient in SigLIP, the projector, the language model, the state token, the FAST parts and the ViT head.
4. **Mask (v1).** New noisy actions change the video output (video sees actions); new video latents leave the actions untouched. In v2 a new current-frame latent does change the actions, and new future frames still leave them untouched (`test_v2.py`, `action_latent_mask` and `clean_action_mask`).
5. **Zero start.** Every part that plain 2b has starts bit-identical; at step 0 every adaptive norm equals the plain norm.
6. **Resume and overfit.** A stopped and resumed run matches an unbroken one; on 4 fixed examples the flow and video losses fall.

On the real run:

7. Decode 200 cached latents and look at the gripper, spoon and carrot (P8 writes the sheets). If they are lost, the targets cannot carry what matters.
8. **Does the video branch use the actions?** The video loss must be lower with clean actions than with pure-noise actions, and the logged split by action noise must rise with τ.
9. **Beats copying the current frame.** The one-step estimate x̂ must beat the current frame's latent as a guess of the future; evaluation.md, stage 3, sets the margin.

**Later, if wanted:** a version in which the video queries read the LM without the stop-gradient and the LM trains, because the two positive published results on Bridge (VLAFlow, [paper](https://arxiv.org/abs/2607.01586); FutureVLA, [paper](https://arxiv.org/abs/2603.10712)) used routes into the language model that KI blocks [src: research notes]. So little or no effect is the likely outcome here [est].

---

## 8. Stage 4: reasoning in the joint run

Stage 4 follows π1, section 3.5, in full, and trains inside the joint run from the stage-2a checkpoint, not as a fine-tune [dec: decisions.md, sections 10 and 11]. In v1 it is at most a light run on the first labelled Bridge chains; in v2 it trains with everything else from step 0.

### 8.1 What is added

- **Text fields written by the LM,** in the P13 format ([data.md](data.md), step P13): `<memory>` (one line on what just happened, the plan with open and done steps, one state line per task-relevant object), `<effort>` (`low` or `high`), `<think>` (task-level reasoning with object points on the 0–1000 grid), `<subtask>` (a short command) and `<motion>` (motion-level reasoning for the next 1 to 2 seconds) [src: π1, section 3.5; format ours].
- **Cadence** [ours, from P13]: a task-level step (effort, think, subtask and the updated memory) every 8 frames, 1.6 seconds, inside π1's 1 to 2 seconds; a motion-level step every 4 frames, 0.8 seconds, which is our re-plan interval (π1 runs it about every 250 ms).
- **No new weights.** The text goes through the LM's own output head. Qwen3's tokenizer already holds `<think>` and `</think>` as single tokens; the other tags are written as plain text [check: count them with the tokenizer].

### 8.2 The token sequence

A training sample at a task-level frame:

```
<|vision_start|> [image tokens, section 1.3] <|vision_end|> Task: <instruction>\n [STATE]
<memory> … </memory>          input: the memory written at the previous task-level step; no loss
[QUALITY]                     stage 5 only (section 9.4)
<effort>high</effort>
<think> … the spoon (512, 300) is in the basket … </think>
<subtask>grasp the spoon</subtask>
<memory> … </memory>          the updated memory
<motion> … </motion>
[FAST tokens] [END]           training only
```

At a motion-only frame, the latest task-level fields sit in the context as input, with no loss, and the model writes only `<motion>` and the FAST tokens [ours; open until P13 fixes it]. A chain's first frame has an empty input memory.

| Segment | Typical tokens | Cap | Source |
|---|---|---|---|
| Input memory | about 60 to 120 | about 240 (20 words of event, 8 plan steps of 10 words, 6 objects of 14 words, at about 1.3 tokens a word) | [est from P13's limits] |
| Effort | about 5 | 5 | [est] |
| Think | about 110 to 130 at high effort (70 words plus a few points of about 7 tokens each), about 30 at low | about 140 | [est from P13's limits] |
| Subtask | about 10 | 16 | [est] |
| Updated memory | as the input memory | about 240 | [est] |
| Motion | about 60 to 70 | about 80 | [est from P13's limits] |

So a full task-level sample adds about 300 to 450 LM tokens to plain 2b's prefix of about 85 [est]; v2's 6 frames take 336 image tokens against v1's 64, and each wrist view about 262 more (section 1.3).

### 8.3 Who sees whom

- The LM is causal over the whole sequence, as in stage 2 [ours].
- The action expert and the video tokens read the keys and values of every LM token before the FAST tokens, reasoning included, with the gradient stopped [src: π1, section 3.5; KI]. They never see FAST tokens (section 1.4).
- The value expert never sees the reasoning (section 9.3).
- Positions shift with the length of the text. That is intended: at run time the text is written before the actions (section 1.6).

### 8.4 Losses

- L = CE_FAST + L_flow + **0.8** · CE_reason, plus every other loss of the joint run (video, the ViT head, image-text and, in stage 5, the value loss) [0.8 copied: EgoLAP's text weight, [paper](https://arxiv.org/abs/2610.08726); open].
- CE_reason is the next-token loss on the fields the model writes: effort, think, subtask, the updated memory and motion. The input memory and, at motion-only frames, the task-level context get no loss. Like the other losses, it is a sum over the batch divided by its count of reasoning tokens [ours, as in stage 2].
- **Teacher forcing:** the sequence always holds the label text, never the model's own [dec].

### 8.5 Dropout and corrupted memory

- **Reasoning dropout of about 50%** [dec]. We split the dropped half between no text at all and the subtask alone, so both π1's "no reasoning" mode (instruction to subtask to action) and a bare policy are in the training distribution [ours; split open: 50 / 25 / 25].
- **The effort token:** at `low` effort the label's `<think>` is the short one [src: π1; P13]. Whether the model chooses its own effort at test time is open.
- **Stale or corrupted input memory:** 10 to 20% of samples get the memory from an earlier step, or one with a wrong plan flag or object state, with the correct updated memory as the target [dec; src: MEM].

### 8.6 Run time

At each task-level step the LM writes the effort, think, subtask and memory by greedy decoding, up to each field's cap; at each re-plan it writes the motion field; then the action expert takes 10 Euler steps on keys and values that include the text. The previous fields stay in the key-value cache. Reasoning is optional: v2's policy server has it off by default. The same model runs with reasoning off (no text, or subtask only) as π1's "no reasoning" ablation [dec]. The simulator waits for the model, so the time per control step is logged, not scored [ours]. Decoding a few hundred tokens with the 1.7B LM at full precision on an 11 GB card has not been timed [check].

### 8.7 Checks that must pass

1. **The P13 data checks** pass on the labelled chains: the memory at t mentions nothing after t; plan items map one to one onto segments; every named object is found by the detector; the memory stays under its cap; 100 chains audited by hand [dec].
2. **Zero test.** With reasoning dropout at 100%, the run gives the same losses as the run without stage 4 (2b plus video) at every step [ours, as the stage-3 weight-zero test].
3. **Mask.** Changing reasoning tokens leaves the LM's outputs at earlier positions bit-identical, and leaves every value-expert output bit-identical (section 9.7).
4. **No label text in offline action measures.** They use decoded text, or the text dropped [dec].
5. **Text quality on held-out chains** [ours; bars open]: the decoded subtask agrees with the label on at least 60% of task-level steps after normalising case and punctuation; the points in `<think>` lie within a set distance of the detector's boxes; the plan's done flags match the label.
6. **Swap test.** Replacing the decoded subtask or motion text with another chain's changes the action chunk by more than its spread across noise draws. If not, the action expert ignores the text.

---

## 9. Stage 5: the value expert, trained with the policy

Stage 5 follows π1, section 3.4: a value expert with its own weights learns V and Q with a distributional TD loss at the same time as the policy, and the policy is conditioned on an advantage quantile q [dec: decisions.md, section 12]. It replaces version 1 of this section (a small head on stored features of the frozen LM, cross-fitted labels and a rank-conditioned fine-tune), which is in the git history. It trains in v2's joint run; v1's job for stage 5 is to collect the practice runs.

**As the main run has it (28 December 2026).** The value expert has 36 layers of width 512, about 0.20B. V and Q do not read the input memory, because only demonstrations have one and it would tell them the outcome. The quality token is in the LM's input but q stays at 0 for the whole run, so the policy is plain behaviour cloning and the value expert does not steer the actions. Switching q on would be a later step. Where the text below says otherwise, this paragraph holds.

### 9.1 What is added

- The value expert (section 9.2), a quality input to the policy (section 9.4), and simulator practice runs from v1 checkpoints in the robot data (section 9.5).
- The value expert is used only in training. At run time the robot runs the policy at a fixed q; the value expert is not called [src: π1].

### 9.2 The value expert

- **Layout:** the action expert's layout: 28 layers, one paired with each LM layer, whose queries read that layer's keys and values with the gradient stopped, beside its own [src: π1, "separate weights … attend to the VLM backbone's KV cache"; layout ours].
- **Size** [open]. At the action expert's shape (width 1,024, MLP 3,072) it is about 0.44B (section 1.2). At half the width (512, MLP 1,536, the same 16 query and 8 key-value heads of 128 so it can read the LM's keys and values): attention 512 × 6,144 = 3,145,728, MLP 3 × 512 × 1,536 = 2,359,296, norms 1,280, so 5,506,304 per layer and 154,176,512 for 28 layers; with the inputs and the two output heads, about 0.15B [est]. We start with the half-width one, because a value expert that is too large memorises episodes more easily [ours].
- **Its tokens:** a learned V token; the 8 actions of the data's chunk, each through Linear(7 → width) plus its position, as clean action tokens; and a learned Q token [ours].
- **Outputs:** the V token's final state goes through Linear(width → 201) and the Q token's through another, each giving a distribution over 201 return bins [copied: π*0.6 for the bins].

### 9.3 Who the value expert sees

| looks ↓ / looked at → | Images, prompt, state, input memory | QUALITY | Reasoning text | FAST | Data's action chunk (clean) |
|---|---|---|---|---|---|
| V token | ✓sg | **✗** | **✗** | **✗** | **✗** |
| Clean action tokens | ✓sg | ✗ | ✗ | ✗ | ✓ |
| Q token | ✓sg | **✗** | **✗** | **✗** | ✓ |

- V never sees the reasoning text, the FAST tokens or the action chunk, because each of them gives the action away [dec].
- Q sees the action chunk but no reasoning [dec: "no reasoning written after it"; the stricter "no reasoning at all" is ours].
- Neither sees the quality token, since q is computed from them. The quality token sits after the input memory, so no LM position that the value expert reads carries q [ours].
- Both read the input memory, which holds only the past [ours; open]. Section 8.7's first check is what makes this safe.

### 9.4 Advantages, quantiles and the quality input

- **Advantage:** A = E[Q(s, a)] − E[V(s)], the means of the two bin distributions, computed on the fly in every training step from the slow copy of the value expert (section 9.5) [ours; π1 gives no formula].
- **Quantile r:** the rank of A among a running buffer of recent advantages from the same source (and, for simulator runs, the same task), scaled to [0, 1] [ours; open]. The alternative is the position of E[Q(s, a)] inside V's return distribution [open].
- **What the policy sees** [copied: `quac-rl`; it matches π1's "q = 0 is behaviour cloning"]: with probability 0.25, q = 0; otherwise q = u · r, with u uniform on [0, 1]. So q is a lower bound on the action's quantile, q = 0 covers every action, and q → 1 only the best. Whether the flow loss is also weighted by 2r, as in `quac-rl`, is open.
- **The quality token:** [q, q², sin(πq)] through MLP(3 → 256 → 2,048) gives one LM token after the input memory, read by the reasoning, the FAST tokens, the action expert and the video tokens, never by the value expert, as π1 puts its advantage in the model's context [src: π1, figure 3; MLP ours]. Once q is switched on, the LM learns it through the FAST and reasoning losses, and the action expert reads its keys and values; in the main run q stays at 0. Adding q to the action tokens as well, as version 1 did, is an option [open].
- **Warm-up:** q is held at 0 until the value loss settles [ours; the step is open].
- **At run time:** q near 1 [src: π1]; we choose among 0.6, 0.9 and 1.0 on practice layouts only, and q = 0 is the "no advantage" test [ours].

### 9.5 Rewards and the TD loss

- **Reward:** −1 per step, 0 at a successful end, −60 at a failed end, no discount [copied: π*0.6 for the form; 60 ours]. Returns are divided by a fixed scale and clipped to [−1, 0], the range of the 201 bins [copied: π*0.6]; the scale was 120 for 60-step tasks, and longer chains need a larger one [open].
- **Distributional TD** [ours; π1 names the loss only]: the target for both V(s_t) and Q(s_t, a_t) is the slow copy's V distribution at s_{t+4}, shifted by the 4 rewards in between and projected back onto the bins; at the end of an episode, a point mass at the final reward. 4 steps is one re-plan. With data from the reference policy, this learns V and Q for that policy. The loss is the cross-entropy between each prediction and its target.
- **The slow copy:** an EMA of the value expert (decay 0.999 [ours; open]) gives the TD targets and the advantages.
- **Next states in the batch:** the loader draws robot samples in pairs (t, t + 4) from the same episode, so the next state's keys and values come from a sample the batch trains on anyway, with no extra backbone pass [ours; open].
- **Weight:** 1 [ours]. Knowledge insulation keeps the value loss inside the value expert, so its weight trades nothing against the policy losses.

### 9.6 Data

- **Demonstrations:** the robot training episodes count as successes (Bridge in v1; the broad mix in v2) [ours].
- **Practice runs:** about 2,400 or more episodes from v1 checkpoints, on the practice tasks only, from layouts numbered 1100 and up, never with test objects [dec; the count and any practice chains open]. Their per-step records are those of [data.md](data.md), section 7.
- **The check before spending** stays: the spread of episode lengths within a task must carry a signal (decisions.md, section 4; median 0.131 on Bridge at a first count) [dec].

### 9.7 Checks that must pass

1. **Leak tests.** Changing the reasoning text, the FAST tokens, the action chunk or q leaves V's output bit-identical; changing the reasoning text or q leaves Q's output bit-identical.
2. **Insulation.** The value loss gives exactly zero gradient in the LM, the vision encoder, the projector, the action expert and the video parts.
3. **Independence.** With q held at 0, changing the value expert's weights changes no policy output.
4. **Value diagnostics** on held-out episodes, logged during the run [ours]: V tracks time-to-go on successes (rank correlation above 0.8); it separates successes from failures half-way through an episode (area under the ROC curve above 0.75); the gap between training and held-out episodes stays below 0.1 ([paper](https://arxiv.org/abs/2611.12676)); and the step number alone explains less than 95% of V, otherwise V is only a clock.
5. **Spread.** If the quantiles of one source collapse (standard deviation of A below a set floor), stop and report [ours].
6. **Collector.** The collector asserts a practice task, a layout of at least 1100 and no test object for every episode.
7. **q curve.** On the practice layouts, success rises with q across {0, 0.3, 0.6, 0.9, 1.0}.

**If the value expert memorises episodes** (check 4's gap above 0.1): compute q from a slower copy, or give the value expert two output heads, each trained on one half of the episodes and used to score the other half [open].

---

## 10. Stage 6: the honest scorecard

No new training. The v1 runs (plain 2b, 2b plus video, and any reasoning run) and the v2 run are tested on the full suites and the long-task test; the v2 model is also tested with each piece switched off (reasoning off, q = 0, history off) [dec: decisions.md, sections 10 and 16]. The controlled changes and the camera test of [evaluation.md](evaluation.md) run here, on the final checkpoint. The Google Robot is never trained on in v1, so it stays the curiosity test for v1 models; v2 trains on Fractal, so for v2 its SimplerEnv tasks are a second benchmark [dec].

Each number is one seed. Switch-off results show what the trained model relies on, and the v1 runs show what separate training changed; neither says what a piece would do in another recipe.

---

## 11. Training settings at a glance

Each value's source flag is in its stage section. All times are estimates and none is measured.

| Stage | Form | What trains | Learning rates | Steps × batch | Loss | Card | Time per run |
|---|---|---|---|---|---|---|---|
| 0 pilot | Base (stand-in) | five settings (section 4) | | a few hundred | | 48 GB and 11 GB | done |
| 1 | Tiny | everything | 1e-4, ResNet 1e-5 | 5,000 × 256 | L_flow | 11 GB | 3 to 10 hours |
| 2a | Base without the action parts | projector from step 0; LM from step 400; vision encoder never; never the word table | projector 3e-4 alone, then 1e-4; LM 2e-5; all cool down over the last 15% | 2,000 × 256 | CE_text | one 71 GB slice or 48 GB card | about 2.5 to 4.5 hours on a 71 GB GPU slice, at most about 9 hours on a 48 GB card, per language model |
| 2b | Base | new parts and ViT head from step 0; vision encoder from step 300; LM from step 1,000; never the word table | new parts 1e-4, LM 1e-5, vision 5e-6 | 5,000 × 256, then to 20,000 to 50,000+ | CE_FAST + L_flow + 0.25 · L1_ViT + 0.1 · CE_text on every step (0.3 if the image checks drop) | one to four 48 GB | about 30 to 45 hours per 5,000 steps on one card (stand-in speed) |
| 3 | Base: the 2b run with `--video` | as in 2b, plus the video parts with the new parts | as in 2b; video parts 1e-4 | as in 2b, step for step | 2b's loss + 0.1 · (L_video + 0.8 · L_self-flow) | 71 GB slice, or 48 GB at a micro-batch of 16 | about 20% more than 2b [est] |
| 4 | In the joint run (light run in v1 [open]; v2) | as in 2b; the LM also learns to write the reasoning | as in 2b | as the joint run [open] | the joint run's loss + 0.8 · CE_reason, about 50% reasoning dropout | [open]; the v2 pilot measures it | part of the joint run; v2 costs roughly 4 to 8 times a 2b step [est] |
| 5 | In the joint run (v2) | as above, plus the value expert and the quality input | value expert 1e-4 [ours] | as the joint run [open] | the joint run's loss + distributional TD (V and Q) | [open] | part of the joint run |
| 6 | none | nothing | | | | 11 GB, testing | |

Shared by every run: AdamW (0.9, 0.95), weight decay 0 (1e-4 for the value heads), gradient clipping at 1.0, one seed, 10 Euler steps, τ from 0.999 · Beta(1.5, 1) + 0.001. Every run writes the logs listed in [decisions.md](decisions.md), section 4.

---

## 12. What π1 does and what we do

The π1 column follows the π1 technical report.

| Design element | π1 | This project | Why we differ |
|---|---|---|---|
| Language model | Qwen3 8B, text only at the start | v1: Qwen3-1.7B-Base. v2: Qwen3-4B-Base. Both text only at the start | Compute. Same family; v2's is about half the size. |
| Vision encoder | ViT-g/16 trained from scratch with captioning, action, grounding and depth losses | SigLIP 2 L/16-256, pretrained, fine-tuned in stage 2b with the action losses, a direct ℓ1 action head (π1's action loss) and image-text co-training | A from-scratch encoder would need far more data than we have. |
| Joining vision to the LM | Trained jointly; no alignment step described | A new projector (v1: 2 × 2 merge, 64 tokens; v2: one token per patch, 256); stage 2a, 2,000 image-text-only steps with the vision encoder fixed (the first 400 for the projector alone); then the joint run, in which vision and action train together | A short connecting step first, because our LM is small and our image-text data far smaller than π1's; the vision encoder learns in the joint run, as in π1 |
| Cameras and history | Several cameras; the current view plus the five preceding ones at 1 Hz, with sliding-window attention | v1: one fixed camera, current frame only. v2: the current frame (256 tokens) plus 5 past frames at 1 Hz (16 tokens each), a zero-start time embedding (MEM), history dropout, and the current wrist frames (256 tokens each) where the robot has them | v1 tests the recipe cleanly; v2 copies π1 (decisions.md, section 13). |
| Robot state | In the input sequence | One LM token, plus a projection added to the action tokens | Under KI the LM token alone is trained only through token losses. |
| Action network | From scratch, separate weights, reads the LM's keys and values | The same pattern. v1: about 0.44B, 28 layers, width 1,024. v2: about 0.82B, 36 layers, width 1,280 | v1's sizes copied from arXiv 2610.19825, v2's width from VLAFlow. |
| Knowledge insulation | Yes | Yes, from the start | Same. |
| Vision-language data during robot training | Internet data and human video | About 0.9 million image-text examples, growing to about 2.6 million as the Bridge grounding set grows: alone in stage 2a, then on every step at weight 0.1 in stage 2b, 60% of it Bridge grounding | Budget. |
| Coarse action tokens | Yes (tokenizer not stated) | FAST, vocabulary 1,024, with a separate head | Nearest open choice. |
| Action chunk | Not stated | Start with 8, execute 4, at 5 Hz; tuned on practice layouts | Bridge and the SimplerEnv protocol. |
| Video targets | Future latents from a frozen Wan VAE, predicted with the actions in one sequence of the generation expert | Wan 2.1 latents of two single frames, 128 tokens, plus the clean current frame as 64 tokens. v1: t+5 and t+10, 1 and 2 s ahead; the actions never see the clean frame. v2: no video; the features of V-JEPA 2.1, 0.8 and 1.6 s ahead, in one pass, and the actions read the prediction | v1: Bridge runs at 5 frames per second. v2: a cleaner and simpler target (decisions.md, section 19). |
| Video training | In the main run, with decoupled noise schedules, adaptive RMSNorm from one shared time projection, and a self-flow loss | The same, in the stage-2b run again from the same stage-2a checkpoint (stage 3); adaptive norms on video tokens only. v2 trains future prediction in the main run, with no noise and no self-flow loss | So the comparison with plain 2b differs only in the video part (decisions.md, section 9). |
| Video signal into the LM | Blocked (follows KI) | v1: blocked. v2: blocked from the action expert; 64 training-only queries in the LM carry the same targets into it | v1: same. v2: so that the LM and the vision encoder learn from it too (decisions.md, section 19). |
| Reasoning text | Text memory with a plan and object states, task-level thinking with coordinates, a subtask, motion-level thinking, an effort token | The same fields (P13 format), task level every 1.6 s and motion level every 0.8 s, from our own Bridge chains labelled by an open model (Qwen 3.5 397B), about 50% dropout | Same design; labels are ours, published on Hugging Face (decisions.md, section 11). |
| Value model | A separate value expert trained with the policy; V and Q with a distributional TD loss | The same, at about 0.20B in v2, reading the LM's keys and values under KI, trained in the joint run | Same design (decisions.md, section 12). |
| Where the advantage enters | A continuous quantile q in the model's context; q → 1 at test, q = 0 is behaviour cloning | One quality token in the LM's context, after the input memory; q stays at 0 for the whole main run | Same place, so the value expert never reads it. Not switched on until V and Q are shown to rank actions well. |
| Training schedule | One joint run with every part from the start, then fine-tuning | v1: plain 2b and 2b plus video from the stage-2a checkpoint, maybe a light reasoning run. v2: one joint run from the same checkpoint with every piece (decisions.md, section 10) | No bolt-ons, as in π1; v1 first, to learn the recipe at low cost. |
| Robot data | Many robots, plus human video | v1: Bridge only. v2: Bridge, Fractal, DROID, SO-100/101 community data and simulator long demos, permissive licences only, plus SOAR for the value expert only (used with approval, not redistributed) (decisions.md, sections 14 and 15) | Licences and budget. |
| Evaluation | Real robots, many tasks | SimplerEnv and its ManiSkill 3 copy, one seed | No robot. |

---

## 13. What is copied and what is written

| Stage | Copied or adapted from open code | Written new |
|---|---|---|
| Common and stage 0 | LeRobot flow helpers; starVLA's loader for this dataset and its split between a policy server and a simulator client; open-pi-zero's Bridge simulator adapter | The frame store; normalisation statistics; the label join; result files and statistics; the logging of metrics, sample frames and clips |
| Pilot and step-0 tests | The transformers Qwen3 and SigLIP 2 code, with its switch for recomputing activations; PyTorch FSDP | The model wrapper; the image function; the pilot; the save-and-resume test; the tests of section 3.5 |
| 1 | torchvision ResNet-18; SigLIP 2's text tower | The toy; the tiny policy |
| 2 | `fineart_vla` as the KI reference; the public FAST tokenizer; SimVLA 2.0's learning-rate groups and frozen start; starVLA's flow head as a cross-check | The projector; the 28-layer action expert and its attention over the LM's keys and values; masks; positions; FAST parts; state inputs; the image-text loader and the Bridge object questions; the levers |
| 3 | LeRobot's Wan VAE wrapper and constants; Self-Flow's method and settings (paper only, no code) | The latent cache; the video parts, adaptive norms and self-flow teacher in `vla.py`; `--video` in `train.py`; the separate noise generator; the tests |
| 4 | The Batch API client; our detector | The P13 labelling pipeline and its checks; the collator with dropout and corrupted memory; the reasoning loss; the decoding loop at two rates; the swap test |
| 5 | RLinf return and two-hot code; `quac-rl`'s q sampler | The value expert and its masks; the distributional TD loss with the slow copy; on-the-fly quantiles; the quality token; the paired loader; the rollout collector; the diagnostics |

The action expert and the projector are the largest new pieces.

---

## 14. Design risks most likely to waste a run

| # | Risk | What it would waste | Cheap early test |
|---|---|---|---|
| 1 | **A pretrained part is fed something it was not trained on,** or its weights silently failed to load: wrong pixel scaling for the vision encoder, a wrong tokenizer setting for the LM. The run trains, but the pretrained ability is gone. | Stage 2 and everything built on it | The step-0 tests of section 3.5. |
| 2 | **The LM never learns to read the image tokens,** so actions come only from the state and the prompt. | Stage 2 | Check 6 of section 6.6 (image against blank image); the FAST accuracy curve. |
| 3 | **Unfreezing damages the vision encoder.** | Stage 2 | The losses around step 300 of stage 2b, the ViT head's loss against the average-action baseline; the vision learning rate kept at 0.05 times the base rate. |
| 4 | **Throughput far below the pilot's.** Real data loading, the image-text steps and four-card scaling are not yet measured. | Calendar time | A short timed run with real data before the first long run; checkpoints that resume the data order. |
| 5 | **A mask or position leak.** Actions see FAST or video tokens, or the value expert sees reasoning text, FAST tokens, the quality token or (for V) the action. The model trains well and fails at test time, or the advantages are meaningless. | Stages 2 to 5 | Tests on every bold cell of section 1.4; the weight-zero test in stage 3; the zero test in stage 4; the leak tests in stage 5. |
| 6 | **A mismatch between training and testing:** gripper polarity, rotation frame, image preparation, aspect ratio, normalisation, or the number of executed steps. | Days of testing and false "no-go" decisions | The pipeline check; the client replay; the aspect-ratio check. |
| 7 | **The base model stays weak.** Causes: KI starving an LM that learns only from FAST tokens at a low learning rate, or too few steps. A published FAST-only baseline on Bridge scored 31.2% (the miniVLA paper), a hint that FAST alone teaches slowly. | Stages 3 to 6 | The FAST accuracy curve; the go/no-go check; the levers; longer training. |
| 8 | **The value expert's quantiles are noise.** Demonstrations are nearly all successes, so it becomes a clock, or, trained with the policy on every episode, it memorises episodes. | Stage 5 | The episode-length check; the value diagnostics on held-out episodes from the start of the run; the remedies in section 9.7. |
| 10 | **Copycat history.** With past frames, the policy repeats the last action instead of reading the scene. | v2 | Closed-loop with and without history, shuffled history, a probe for the previous action, the stuck rate (decisions.md, section 13). |
| 11 | **Reasoning labels are wrong or leak the future.** | Stage 4 | The P13 checks and the hand audit before any training on them. |
| 12 | **v2 is far slower than guessed.** Six frames, reasoning text and a third expert multiply the cost. | Calendar time | The v2 pilot measures it before the long run (decisions.md, section 17). |
| 9 | **Practice data leaks test conditions.** | Stages 5 and 6 | One task list read by both collector and evaluator; the collector's assertions. |

---

## 15. Open questions this document cannot settle

- Measured speed on four cards, with real data and with the new vision encoder. The pilot measured one card on a stand-in.
- The items of section 3.6, above all how the paper's action network reads the LM.
- How many image-text examples a text-only LM of this size needs before it reads images well enough to act.
- Whether knowledge insulation helps or hurts at this size. That needs an ablation, which comes later.
- Whether a video loss that cannot reach the LM changes a 0.44B action expert enough to show on 576 states. A small or zero effect is expected.
- π1's exact advantage formula, reward and discount are not public, nor how it takes quantiles from V and Q.
- Whether a 1.7B LM writes useful reasoning, and how long it takes to decode on an 11 GB card.
- Whether a value expert trained with the policy memorises episodes at our data size.
- Whether 5 past frames help or make a copycat, and whether past frames need the vision encoder's gradient.
- The real cost of a v2 step.
- Whether Bridge frames were squashed or cropped from 640 × 480.
