# Architecture

**Changed on 21 December 2026.** Stage 2 follows π1's joint recipe ([decisions.md](decisions.md), section 8). Stage 2a is now 2,000 steps that only connect the LM to the image, with the vision encoder fixed; its gate compares with a projector-only baseline. Stage 2b is the joint run: image-text on every step at weight 0.1, the vision encoder training from step 300, and a new ViT action head that puts an ℓ1 action loss directly on the vision encoder (sections 1.2, 6.1, 6.3, 6.4, 6.6 and 11).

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
| LM | The language model, here Qwen3-1.7B-Base. Older notes call it the "brain". |
| Vision encoder | The network that turns an image into patch tokens, here SigLIP 2. Older notes call it the "eyes". |
| Projector | The small new network that turns the vision encoder's patch tokens into tokens the LM can read. |
| Action expert | A separate transformer that turns the LM's internal state into robot actions. Older notes call it the "hands". |
| Value model | The network that estimates how good a situation or action is. Older notes call it the "judge". |
| Base model | The stage-2 model. Every later stage starts from it, directly or through the stage before. |
| Checkpoint | A saved copy of a model's weights at one training step. |
| Control run, ablation | A second run that starts from the same checkpoint and leaves one idea out. None are planned for now [dec]. |
| Token, width | A token is one position in a transformer's input: a word piece, a merged group of image patches, a state vector. The width is the length of the vector that represents each token. |
| Layer, MLP | A transformer layer is an attention step, in which each token looks at other tokens, followed by a small feed-forward network, the MLP. |
| Query, key, value | In attention a token's query is compared with other tokens' keys to decide how much of each of their values it takes in. |
| Heads | Attention is split into parallel parts called heads. The LM has 16 query heads that share 8 key and value heads, each of size 128. |
| Causal | Each token sees only the tokens before it, as when writing text left to right. |
| Patch, 2 × 2 merge | The vision encoder cuts the image into 16 × 16 pixel patches. The projector merges each 2 × 2 group of neighbouring patches into one token. |
| Flow matching | Training a network to turn random noise into data (here, action sequences) step by step. Each step at run time is an Euler step. |
| Chunk, re-plan | The model predicts a chunk of future actions. The robot carries out some of them, then the model is called again: a re-plan. |
| KI | Knowledge insulation ([paper](https://arxiv.org/abs/2505.23705)): the action expert reads the LM's keys and values, but its training signal is stopped from flowing back. The LM learns about actions only through a separate output that predicts coarse action tokens. |
| Gradient, stop-gradient | The gradient is the training signal that says how to change each weight. A stop-gradient blocks it at one point. |
| FAST | An action tokenizer ([paper](https://arxiv.org/abs/2501.09747)) that turns an action chunk into a short sequence of discrete symbols: the coarse action tokens. |
| CE, MSE | Cross-entropy, the usual loss for predicting discrete tokens, and mean squared error. |
| VAE, latent | A VAE compresses an image into a small grid of numbers, the latent. We use the frozen Wan 2.1 video VAE only as a compressor. |
| Co-training | Mixing image-text examples into robot training so the LM learns to read images and keeps its text ability. |
| Frozen | A frozen part still runs but does not learn. |
| Learning rate, warm-up, ramp | The learning rate is how large each training update is. During a warm-up or ramp it rises linearly from zero. |
| AdamW | The standard optimiser. It keeps two running averages for every trained weight, which is why training needs several times more memory than running. |
| FSDP | Fully sharded data parallel: training on several cards, with the weights, gradients and optimiser state split across them. |
| Recomputing activations | A memory-saving trick, also called gradient checkpointing: keep only some intermediate results and recompute the rest when needed. |
| fp32, bf16 | Number formats of 32 and 16 bits. |
| q01 / q99 normalisation | Scaling a number so its 1st percentile maps to −1 and its 99th to +1, then clipping. |
| Advantage, rank | How much better an action turned out than the value model expected, and the same thing written as a percentile between 0 and 1. |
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

Parts marked "training only" are not used when the robot runs.

```mermaid
flowchart LR
  subgraph IN["Inputs at time t"]
    IMG["Camera image_0,<br/>256 x 256, not resized"]
    PR["Prompt: Task + instruction"]
    ST["Robot state, 7 numbers"]
  end

  VE["Vision encoder: SigLIP 2 L/16-256<br/>24 layers, width 1,024, about 303M<br/>256 patch tokens"]
  PJ["Projector, new, about 25M<br/>2 x 2 merge: 64 tokens of width 2,048"]

  subgraph LMB["Language model: Qwen3-1.7B-Base, 28 layers, about 1.72B"]
    LM["LM layers 1-28, width 2,048"]
    HEAD["LM output head (shared with the word table)<br/>writes answers and subtask text"]
    FASTH["FAST head, 1,025 classes<br/>training only"]
  end

  CACHE[("Per-layer keys and values of the LM.<br/>Read-only for the action expert,<br/>gradient stopped (KI)")]

  subgraph AE["Action expert: about 0.44B, 28 layers, width 1,024"]
    ACT["Noisy action tokens<br/>+ state input + rank and source tag"]
    VID["64 clean tokens of the current frame and<br/>128 noisy video tokens of t+5 and t+10<br/>(Wan 2.1 latents), training only, stage 3"]
  end

  subgraph VAL["Value model, version 1, about 4.4M, training only"]
    V["Small head on stored LM features<br/>image, prompt, state only"]
  end

  IMG --> VE --> PJ --> LM
  PR --> LM
  ST --> LM
  LM --> HEAD
  LM --> FASTH
  LM --> CACHE
  CACHE --> ACT
  CACHE --> VID
  ACT -. "video reads actions; actions never read video" .-> VID
  LM -. "stored features of the frozen LM" .-> V
  V -- "rank, training only" --> ACT
  ACT --> OUT["Velocity for the action chunk;<br/>10 Euler steps"]
```

### 1.2 Parameter budget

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
| ViT action head [ours] (stage 2b) | a learned query (1,024), attention over the patch features (4 × 1,024 × 1,024 with biases), LayerNorm (2,048), MLP(1,024 → 1,024 → 56) | 5,308,472 |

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

**The whole model.**

| Part | Parameters | Trains in | Source |
|---|---|---|---|
| Language model layers and final norm | 1,409.4M | stage 2a (after step 400), stage 2b (after step 1,000) and stage 4 | [src: files] |
| Word table (also the output head) | 311.2M | never [ours] | [src: files] |
| Vision encoder | 303.4M | stage 2b (after step 300), at a low learning rate; fixed in stage 2a | [est from files] |
| Projector | 25.2M | stage 2 | [ours; est] |
| State input and FAST parts | 4.2M | stages 2 and 4 | [ours] |
| ViT action head | 5.3M | stage 2b, training only | [ours; counted by `vla.count_parts`] |
| Action expert | 443.6M | stages 2 to 5 | [est] |
| **Base model at the end of stage 2** | 1,720.6 + 303.4 + 25.2 + 4.2 + 443.6 + 5.3 | **about 2,502M ≈ 2.5B** | [est] |
| Video parts (section 7.3) | 16.4M, 8.4M of it the self-flow head | stage 3 (2b with `--video`), training only | [ours; counted by `vla.count_parts`] |
| Self-flow teacher (section 7.4) | an EMA copy of the action expert and the video parts, 460M, never trained | stage 3, training only | [ours; counted] |
| Rank and source-tag inputs (section 9.4) | 0.27M | stage 5 | [ours; est] |
| Value model, version 1 (section 9.2) | about 4.4M | stage 5, training only | [ours; est] |
| **Total at the end of stage 5** | | **about 2.51B** | [est] |

### 1.3 The token sequence

The LM is a base model with no chat format, so the layout is our own [ours]. The image markers `<|vision_start|>` and `<|vision_end|>` already exist in the Qwen3 tokenizer [src: `tokenizer_config.json`], although the text-only model was never trained with images.

Robot example:

```
<|vision_start|> [64 image tokens] <|vision_end|> Task: <instruction>\n [STATE]
Subtask: <text>\n                      (stage 4 onward, in half of the training examples)
[FAST tokens] [END]                    (training only, whenever the LM trains)
```

Image-text example (stage 2 co-training):

```
<|vision_start|> [64 image tokens] <|vision_end|> Question: <question>\nAnswer: <answer>
```

An image with several questions holds them as consecutive `Question: … Answer: …` pairs after one image. Boxes and points are written as text on a 0–1000 grid, for example `Answer: [371, 609, 465, 762]` ([data.md](data.md), step P12). The text loss falls only on the answer (or caption) tokens [ours].

| # | Segment | Lives in | Typical | Cap | Source |
|---|---|---|---|---|---|
| 1 | Image markers | LM | 2 | 2 | [src: tokenizer] |
| 2 | Image tokens (256 × 256 frame) | LM | 64 | 64 | 16 × 16 patches merged 2 × 2 [ours] |
| 3 | Prompt `Task: <instruction>\n` | LM | about 18 | 32 | [est]; to be counted with the Qwen3 tokenizer in stage 0 |
| 4 | State token | LM | 1 | 1 | [dec] |
| 5 | `Subtask: <text>\n` | LM | about 9 | 16 | [est]; to be counted again |
| 6 | FAST tokens, then an end token | LM | about 11 to 31 | 33 | [est]; cap [ours] |
| 7 | Action tokens (one noisy chunk) | action expert | 8 by default | | [dec]; chunk length is tuned in stage 2 |
| 8 | Video tokens (the clean current latent, then 2 noisy future latents, 64 each) | action expert | 192 | 192 | [dec]; the current latent [ours, section 7] |

So the prefix that the action expert reads is about 85 tokens in stage 2, and about 94 with a subtask [est].

### 1.4 Attention: who sees whom

Rows are the tokens that look. Columns are the tokens looked at. ✓ means the row sees the whole block. "c" means causal. ✓sg means the row sees the block's keys and values with the **gradient stopped** (KI). ✗ means never visible.

| looks ↓ / looked at → | PREFIX (image, prompt, state) | SUBTASK | FAST | ACT | VIDEO |
|---|---|---|---|---|---|
| PREFIX | c | ✗ | ✗ | ✗ | ✗ |
| SUBTASK | ✓ | c | ✗ | ✗ | ✗ |
| FAST | ✓ | ✓ | c | ✗ | ✗ |
| ACT (action expert) | ✓sg | ✓sg | **✗** | ✓ | **✗** |
| VIDEO (action expert) | ✓sg | ✓sg | ✗ | **✓** | ✓ |
| Value model (version 1) | stored features | **✗** | **✗** | not applicable | not applicable |

The bold cells are the rules that matter most, and each has a unit test:

1. Action tokens never see FAST or video tokens. Both are absent when the robot runs.
2. Video tokens see the action tokens. This is the only route by which predicting video can shape the actions.
3. The value model sees neither the subtask text, the FAST tokens nor any action, because each of them would leak the answer.
4. No LM token ever sees an action-expert token.

The LM is causal from the first token to the last, image tokens included, because that is how it was trained [ours].

### 1.5 How the action expert attaches

- The action expert has 28 layers, one paired with each LM layer [dec].
- Each layer has one attention step. Its queries look at the paired LM layer's keys and values and at the action expert's own, side by side, under the mask above [ours]. This is the layout π0 uses: two sets of weights inside one attention.
- The LM's keys and values are read-only and pass through a stop-gradient first [dec].
- The LM normalises its queries and keys head by head and then rotates them by position, and its cache holds the keys after both steps [src: transformers Qwen3 code]. The action expert does the same to its own queries and keys so the two sets are on the same scale [ours].
- The action expert is trained from scratch, as in π1.

**What is not settled.** The paper's code is not released, so we do not know exactly how its network reads the LM [check]. starVLA's flow head instead feeds each LM layer's output vectors, through a norm and a linear layer, to its own attention [src: starVLA code]. We keep reading keys and values because that is what π1 and the KI paper describe. The starVLA wiring is the fallback if ours proves hard to build.

### 1.6 Position numbers

Qwen3 is a text model with one position number per token, rotated into the queries and keys (RoPE, base 1,000,000) [src: `config.json`]. Each token, image tokens included, takes the next position number in the sequence [ours]. Qwen3-VL gives image tokens three-axis positions, but our LM never saw those, so plain positions are the simpler start.

- **LM:** positions come from the model's own function.
- **Action expert** [ours]: let p be the last position among the LM tokens it reads. Action k gets p + 1 + k. The clean latent of the current frame gets p + 1, and the video latents for t+5 and t+10 get p + 1 + 5 and p + 1 + 10, so actions and video share one time axis, as π1's positions are "indexed from a shared time origin". The 64 tokens of one latent share that number and are told apart by a learned 8 × 8 spatial embedding.
- Positions never depend on whether FAST or video tokens are present. They do depend on whether a subtask is present, which is intended: at run time the subtask is written first.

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

Stage 3 is not a fine-tune: it is the stage-2b run again with video prediction added, compared with plain 2b step for step (section 7; decisions.md, section 9). Each later stage is **one fine-tune** that starts from the previous stage's checkpoint [dec]. There are no control runs for now. Any new module is zero-initialised where that is possible, so that at step 0 the fine-tuned model gives the same actions as the checkpoint it started from; this is the strongest wiring test available [ours].

**Fine-tune defaults** for stages 3 to 5 [ours]: a fresh AdamW optimiser (β = 0.9, 0.95; weight decay 0; gradient clipping at 1.0), a 200-step warm-up, then a constant learning rate. The action expert trains at 1e-4.

**The honest limit:** comparing a fine-tuned checkpoint with the one it started from cannot show what caused a difference, because the fine-tune also adds training steps [dec]. And π1 trained everything together from the start, which is a different question.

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
- **ViT action head** [ours, after π1 section 3.1]: one learned query attends over SigLIP's 256 patch features, then LayerNorm and an MLP(1,024 → 1,024 → 56) predict the normalised 8 × 7 action chunk from the image alone, with an ℓ1 loss over the valid chunk steps. π1 trains its vision encoder with an ℓ1 action-prediction loss among its own objectives. The head reads the encoder's output, not the projector's, so the loss shapes the encoder itself and not the LM's input. Its gradient reaches only the head and the vision encoder; the KI path between the action expert and the LM is untouched. Weight 0.25, `--vit-action-loss-weight` (0 turns it off) [dec; weight ours].
- **Reference for KI:** LeRobot's `fineart_vla` stops the gradient on the VLM's keys and values for the action queries and adds FAST and text losses on the VLM. Our mask and gradient tests are checked against it [dec].

### 6.3 Co-training with image-text data

- **Stage 2a:** image-text examples only, at full weight, 2,000 steps (section 6.4) [dec].
- **Stage 2b:** every optimiser step adds a batch of image-text examples to the robot batch, and the next-token loss on answer and caption tokens is added with weight 0.1 [weight copied: NEO-VLA, Section 4.3]. That is about 1:10 between grounding and action loss, the best of ST4VLA's ratios (1:1 47.2, 1:10 71.7, 1:20 68.3); the old every-other-step mode was about 1:20 and stays available as `--text-every 2` [dec; decisions.md, section 8].
- The mix ([data.md](data.md), step P12): A, Bridge grounding, 250,000 (object lists, boxes, gripper points and five-point gripper traces on our own `train` frames); B, Visual Genome boxes and points, 200,000; C, spatial (SAT, VSR, CLEVR); D, VQA (VQAv2, A-OKVQA, Visual7W); E, Localized Narratives captions, 200,000 [dec].
- The mixes are one table, `MIXES` in `imagetext_loader.py` [dec; shares ours]. Stage 2a: A 40%, D 30%, E 30%. Stage 2b: A 60%, the small spatial sets VSR and CLEVR 15%, D 13%, E 12%. Visual Genome (B) and SAT are left out of both: VLM4VLA found generic image-text tuning did nothing for control, and the gate needs neither. Within a bucket every record is drawn equally often, however many D7 shards it comes from, so the Bridge grounding set can grow to about 2 million questions without changing its share. A batch of 256 on every step over 20,000 steps is about 5.1 million draws [our arithmetic].
- The stage-2a checks (held-out VQAv2 accuracy and Bridge box IoU) are rerun at every saved checkpoint of stage 2b. If either drops by more than 5 points, the image-text weight is raised from 0.1 to 0.3 [dec].
- Box and gripper answers are in the mix. That is safe for stage 4, which trains and tests only `Subtask:` text; a later stage that wrote boxes or gripper positions as thinking text would need the trace questions held back [dec].
- Why: the LM has never seen an image. The image-text loss teaches it to read the projector's tokens and keeps its ability to write text, which stage 4 needs. NEO-VLA reports that after action-only training its model "cannot produce valid text", while its co-trained model kept its understanding scores within 1.5 points [src: NEO-VLA, from the research notes]. Those were two different runs of a different design, so this is a reason, not a prediction.

### 6.4 Losses and schedule

**Stage 2a, "connect"** [dec; our choice; [decisions.md](decisions.md), section 8]:

| Part | Steps 0 to 399 | From step 400 | Source |
|---|---|---|---|
| Projector | 1e-4 | 1e-4, constant | [copied: starVLA config; SimVLA 2.0] |
| LM layers and final norm | frozen | rises over 200 steps to 2e-5, then constant | rate [copied: LLaVA-1.5's language-model rate]; ramp [ours] |
| Vision encoder | frozen | frozen | [dec: VLM4VLA Table 4; Prismatic, PaliGemma, BitVLA] |
| Word table | frozen | frozen | [ours] |

- Loss: CE_text on answer and caption tokens, weight 1. 2,000 steps × batch 256 = 512,000 examples, close to LLaVA-1.5's 558,000-example alignment stage [dec]. The vision encoder runs without a graph, so 2a is cheaper per step than before.
- At step 400 the projector alone has trained. `train.py` scores the gate on that model (the same held-out questions as the final gate, with and without shuffled images), writes the scores to `gate-baseline.json` and the weights to `baseline.pt`, and only then lets the LM train [ours].
- It runs for both language models (Qwen3 and Granite). The gate scores are an early comparison of the two [dec].
- **The gate before stage 2b** (section 6.6, check 6): shuffled images clearly lower, and VQAv2 and the Bridge box score each clearly above the projector-only baseline [dec; thresholds ours].
- `--recipe old` brings back the schedule of 20 December 2026: about 7,000 steps over every record, the vision encoder joining at step 500 at 1e-5.

**Stage 2b, the joint run:**

- **Every step:** L = CE_FAST + α · L_flow + 0.25 · L1_ViT + 0.1 · CE_text, with **α = 1** [α src: KI paper; 0.1 copied: NEO-VLA; 0.25 ours]. Robot and image-text batches are both 256.

| Part | Steps 0 to 299 | Steps 300 to 999 | From step 1,000 | Source |
|---|---|---|---|---|
| Action expert, projector, state inputs, FAST parts, ViT action head | 1e-4 | 1e-4 | 1e-4, constant | [copied: starVLA config; SimVLA 2.0] |
| Vision encoder | frozen | rises over 500 steps to 5e-6, then constant | 5e-6 | rate [copied: SimVLA 2.0, Table 12 and code]; start [dec; ours] |
| LM layers and final norm | frozen | frozen | rises from 0 to 1e-5 over 2,000 steps, then constant | rate [copied: starVLA; check, section 3.6]; ramp [dec] |
| Word table | frozen | frozen | frozen | [ours] |

- The vision encoder waits 300 steps so that the heads which pass gradient into it (the FAST head through the LM, and the ViT action head) have left their random starts first. Its first changes then come from actions and the joint loss [dec].
- While the LM is frozen, the projector and the vision encoder learn from the FAST loss and the image-text loss passed back through the frozen LM, and the encoder also from the ViT action head; KI stops the flow loss before it reaches the LM.
- No long projector-only stage: Prismatic found it unnecessary, Molmo skips it, and π1 describes none [src: research notes]. Stage 2a's 400 projector-only steps are the only exception, and they also give the gate its baseline.
- AdamW (0.9, 0.95), weight decay 0, clipping 1.0 [copied: SimVLA 2.0; starVLA uses the same].
- **5,000 steps × batch 256** of stage 2b for the go/no-go run, counted from the start of stage 2b, then the same run continues to 20,000 to 50,000 steps or more, with the learning rate constant after the ramp so nothing is wasted [dec].
- bf16 mixed precision, one to four 48 GB cards on one machine with FSDP, chained jobs that resume across the two-day limit [dec].
- `--recipe old` brings back the old 2b: image-text on every other step with the old mix, the vision encoder ramping with the LM from step 1,000, no ViT head loss.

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

Stage 3 follows π1, section 3.3, as closely as our scale allows: the stage-2b run again, with video prediction added to the action expert. The choices and their sources are in [decisions.md](decisions.md), section 9.

### 7.1 What is added

- **The run.** `train.py --stage 2b --video` starts from the same stage-2a checkpoint as plain 2b, with the same seed, data order and steps [dec]. Every part that plain 2b has starts with bit-identical weights (the video parts draw from their own seed), the robot samples come in the same order, and the action noise and times come from the same random-number stream. The video noise, times and self-flow tokens come from a second stream. So the two runs differ only in the video part, and we compare them step for step [dec].
- **The sequence.** In the same pass as the 8 action tokens, the action expert takes 64 clean tokens of the current frame's latent and 128 noisy tokens of the latents of frames t+5 and t+10 (1 and 2 seconds ahead). It predicts the actions' velocity and the future latents' velocity together, both by conditional flow matching [src: π1, section 3.3].
- **What the video can change.** Knowledge insulation stops the video gradient at the language model's keys and values, as it stops the action gradient [src: π1, section 3.3]. So the video loss trains only the action expert and the video parts. The vision encoder and the language model train exactly as in plain 2b, from the FAST loss, the ViT action head and image-text [dec].
- **At run time** the video tokens are dropped; the actions come out the same, and the robot is no slower [src: π1, section 3.3].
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
- **Who sees whom** (section 1.4): video tokens see the language model's keys and values (gradient stopped), the noisy action tokens and every video token; action tokens never see a video token [src: π1, section 3.3].
- **Positions** (section 1.6): the current frame at p + 1, t+5 at p + 6, t+10 at p + 11 [ours].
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
2. **No video at run time.** Dropping the video tokens leaves the action velocity the same to float rounding; new video latents leave it bit-identical [dec].
3. **Insulation.** The video loss and the self-flow loss reach only the action expert and the video parts: exactly zero gradient in SigLIP, the projector, the language model, the state token, the FAST parts and the ViT head.
4. **Mask.** New noisy actions change the video output (video sees actions); new video latents leave the actions untouched.
5. **Zero start.** Every part that plain 2b has starts bit-identical; at step 0 every adaptive norm equals the plain norm.
6. **Resume and overfit.** A stopped and resumed run matches an unbroken one; on 4 fixed examples the flow and video losses fall.

On the real run:

7. Decode 200 cached latents and look at the gripper, spoon and carrot (P8 writes the sheets). If they are lost, the targets cannot carry what matters.
8. **Does the video branch use the actions?** The video loss must be lower with clean actions than with pure-noise actions, and the logged split by action noise must rise with τ.
9. **Beats copying the current frame.** The one-step estimate x̂ must beat the current frame's latent as a guess of the future; evaluation.md, stage 3, sets the margin.

**Later, if wanted:** a version in which the video queries read the LM without the stop-gradient and the LM trains, because the two positive published results on Bridge (VLAFlow, [paper](https://arxiv.org/abs/2607.01586); FutureVLA, [paper](https://arxiv.org/abs/2603.10712)) used routes into the language model that KI blocks [src: research notes]. So little or no effect is the likely outcome here [est].

---

## 8. Stage 4: writing the next subtask

### 8.1 What is added

One short text field, `Subtask: <text>\n`, after the prompt and before the FAST tokens. The LM is trained to write it, and at run time it writes it before the actions [dec]. Example: `Subtask: grasp the spoon in the basket`.

### 8.2 Labels and how the field attaches

- Labels come from `Embodied-CoT/steering_features_bridge`, joined to the episodes as described in [data.md](data.md), section 4. Dataset frame j uses label step j + 1 [dec]. They have no stated licence, are used for research only, and are not committed [dec].
- The subtask tokens are causal and see the prefix. FAST tokens see the subtask. The action expert reads the subtask's keys and values (gradient stopped), so the text conditions the actions.
- **Dropout:** the field is present with probability 0.5 [dec for "randomly dropped"; 0.5 is ours, after ECoT-Lite, [paper](https://arxiv.org/abs/2505.08243)]. When present, with probability 0.2 the label is replaced by the previous re-plan's label, so that slightly stale text is familiar [ours].

### 8.3 Loss and training

- L = L_flow + CE_FAST + **0.8** · CE_text [copied: EgoLAP's text weight, [paper](https://arxiv.org/abs/2610.08726)].
- **Fine-tune L:** vision encoder, projector and word table frozen. LM layers and FAST parts train at 1e-5, the action expert at 1e-4.
- **4,000 steps × batch 128** [dec], from the stage-3 checkpoint with video off, on a 48 GB card, about 3 to 8 hours [dec; est]. This form needs about 31 GB before activations [est].

**Run time.** At each re-plan the LM writes the subtask by greedy decoding, at most 16 tokens. Then the action expert takes 10 Euler steps on keys and values that include the subtask. The same model is also tested with the subtask dropped.

### 8.4 Checks that must pass

1. The label join passes the strict rules in [data.md](data.md), section 4.
2. **Text quality gate:** greedy subtask exact match on validation frames of at least 60% [ours].
3. **No true labels in offline action metrics.** They are computed with decoded subtasks or with the field dropped.
4. Changing the subtask tokens leaves the LM's outputs at prefix positions bit-identical.
5. **Swap test.** Replacing the decoded subtask with another episode's must change the action chunk by more than its spread across noise draws. If not, the action expert ignores the text.

**Later, if wanted:** a second field describing the motion, computed by rule from the next 5 actions.

---

## 9. Stage 5: the value model and rank-conditioned actions

### 9.1 Data and the check before spending

- **Rollouts:** about 2,400 episodes on the 8 practice tasks only, from layouts numbered 1100 and up, never with test objects [dec]. They come from the stage-2, stage-3 and stage-4 checkpoints [ours].
- **Bridge:** the language-labelled training episodes, treated as successes [ours].
- **The check [dec]:** if the spread of episode lengths within a task (standard deviation over mean) has a median below 0.1, speed differences among Bridge demonstrations are noise [ours for 0.1]. A first count put the median at 0.131, just above this, so most of the signal is expected from rollouts.

### 9.2 The value model, version 1

The stage-4 LM is frozen in stage 5, so its features for a frame never change. Version 1 stores them once and fits a small head on them [dec; design ours].

- **Features:** the LM's last-layer output at prefix positions: the 64 image tokens average-pooled to 16, the mean over the prompt tokens, and the state token. That is 18 vectors of 2,048 numbers, about 74 KB per frame in 16-bit [est].
- **Which frames:** every 4th Bridge training frame and every rollout frame, about 450,000 frames and about 33 GB; with every 8th Bridge frame, about 21 GB [est]. The cache is deleted after labelling.
- **Head:** Linear(2,048 → 384), a learned source-tag token and a learned value token, 2 transformer layers of width 384, then Linear(384 → 201). About 4.4M parameters [ours; est].
- **Never seen by the value model:** subtask text and FAST tokens [dec], and actions [ours].

### 9.3 Rewards, ranks and training the value model

- **Reward:** −1 per step, 0 at a successful last step, −60 at a failed last step, no discount [dec for the form, following π*0.6, [paper](https://arxiv.org/abs/2511.14759); 60 is ours].
- **Target:** the sum of future rewards divided by 120 and clipped to [−1, 0], written as a "two-hot" distribution over 201 bins [copied: π*0.6 for the bins; RLinf for two-hot]. The loss is cross-entropy.
- **Advantage:** A_t = (sum of the next 5 rewards) / 120 + V(o_{t+5}) − V(o_t) [ours for the horizon of 5].
- **Rank:** the percentile of A_t among frames of the same source and, for rollouts, the same task [ours].
- **Cross-fitting:** two heads, each trained on one half of the episodes and used to label the other half [ours].
- Each head trains for **3,000 steps × batch 128** [dec] on an 11 GB card [dec]. AdamW, learning rate 1e-4, weight decay 1e-4, 500-step warm-up [copied: RLinf].

### 9.4 The policy

- **q and its weight** [copied: `quac-rl`]: with probability 0.25, q = 0 and weight w = 1. Otherwise u is drawn uniformly from [0, 1], q = u · r and w = 2r, where r is the frame's rank.
- **Injection into the action expert** [ours]: the features [q, q², sin(πq)] go through MLP(3 → 256 → 1,024) whose last layer is zero-initialised. The source tag goes through Embedding(5, 1,024), zero-initialised, and is replaced by a "null" tag with probability 0.15. Both are added to each action token. Neither enters the LM.
- **Why in the action expert and not in the prompt, as in π1:** under KI a q in the LM would be learned only through the FAST loss, so it would barely be learned.
- **Loss:** the mean of w · L_flow over the batch [copied: `quac-rl`].
- **Fine-tune E:** the LM is frozen. The action expert and the new inputs train at 1e-4. **4,000 steps × batch 128** [dec], 70% Bridge and 30% rollout frames [ours], from the stage-4 checkpoint, on a 48 GB card, about 3 to 8 hours [dec; est].
- **Run time:** the value model is not used. The policy runs with a fixed q of 0.6 or 0.9, chosen once on the practice layouts [ours].

### 9.5 Checks that must pass

1. The check before spending (section 9.1).
2. **Step-0 identity.** Before the first update, the policy's outputs equal the stage-4 checkpoint's bit for bit.
3. **Value diagnostics** on held-out episodes [ours]: the value tracks time-to-go on successes (rank correlation above 0.8); it separates successes from failures half-way through an episode (area under the ROC curve above 0.75); the gap between training and held-out episodes is below 0.1 ([paper](https://arxiv.org/abs/2611.12676)); and the step number alone explains less than 95% of the value, otherwise the value model is only a clock.
4. If the ranks' standard deviation within a source is below 0.1, stop and report [ours].
5. The collector asserts a practice task, layout ≥ 1100 and no test object for every episode.
6. **q curve.** On the practice layouts, success rises with q across {0, 0.3, 0.6, 0.9}.

**Later, if wanted:** a control run with shuffled ranks (an ablation); version 2 of the value model, a separate network built like the action expert and trained as π1 trains its own [dec: stretch].

---

## 10. Stage 6: the honest scorecard

No new training. Every checkpoint of the chain (stage 2, then 3, 4 and 5) is tested on the full suites, and the result is reported as a staircase [dec]. The controlled changes and the camera test of [evaluation.md](evaluation.md) run here, on the final checkpoint, and optionally the never-trained-on Google Robot, where the expected score is near zero [dec].

It shows how the score moved along the chain, at one seed. It cannot say which idea caused a change. The control chain that could (the stage-2 checkpoint fine-tuned for the same steps with nothing added) is an ablation for later [dec].

---

## 11. Training settings at a glance

Each value's source flag is in its stage section. All times are estimates and none is measured.

| Stage | Form | What trains | Learning rates | Steps × batch | Loss | Card | Time per run |
|---|---|---|---|---|---|---|---|
| 0 pilot | Base (stand-in) | five settings (section 4) | | a few hundred | | 48 GB and 11 GB | done |
| 1 | Tiny | everything | 1e-4, ResNet 1e-5 | 5,000 × 256 | L_flow | 11 GB | 3 to 10 hours |
| 2a | Base without the action parts | projector from step 0; LM from step 400; vision encoder never; never the word table | projector 1e-4, LM 2e-5 | 2,000 × 256 | CE_text | one 71 GB slice or 48 GB card | about 2.5 to 4.5 hours on a 71 GB GPU slice, at most about 9 hours on a 48 GB card, per language model |
| 2b | Base | new parts and ViT head from step 0; vision encoder from step 300; LM from step 1,000; never the word table | new parts 1e-4, LM 1e-5, vision 5e-6 | 5,000 × 256, then to 20,000 to 50,000+ | CE_FAST + L_flow + 0.25 · L1_ViT + 0.1 · CE_text on every step (0.3 if the image checks drop) | one to four 48 GB | about 30 to 45 hours per 5,000 steps on one card (stand-in speed) |
| 3 | Base: the 2b run with `--video` | as in 2b, plus the video parts with the new parts | as in 2b; video parts 1e-4 | as in 2b, step for step | 2b's loss + 0.1 · (L_video + 0.8 · L_self-flow) | 71 GB slice, or 48 GB at a micro-batch of 16 | about 20% more than 2b [est] |
| 4 | Fine-tune L | LM layers, FAST parts, action expert | LM 1e-5, action expert 1e-4 | 4,000 × 128 | L_flow + CE_FAST + 0.8 · CE_text | 48 GB | 3 to 8 hours |
| 5 value heads | small head | head only | 1e-4 | 3,000 × 128 | CE on two-hot | 11 GB | a few hours |
| 5 policy | Fine-tune E | action expert, rank inputs | 1e-4 | 4,000 × 128 | weighted L_flow | 48 GB | 3 to 8 hours |
| 6 | none | nothing | | | | 11 GB, testing | |

Shared by every run: AdamW (0.9, 0.95), weight decay 0 (1e-4 for the value heads), gradient clipping at 1.0, one seed, 10 Euler steps, τ from 0.999 · Beta(1.5, 1) + 0.001. Every run writes the logs listed in [decisions.md](decisions.md), section 4.

---

## 12. What π1 does and what we do

The π1 column follows the π1 technical report.

| Design element | π1 | This project | Why we differ |
|---|---|---|---|
| Language model | Qwen3 8B, text only at the start | Qwen3-1.7B-Base, text only at the start | Compute. Same family, about a fifth of the size. |
| Vision encoder | ViT-g/16 trained from scratch with captioning, action, grounding and depth losses | SigLIP 2 L/16-256, pretrained, fine-tuned in stage 2b with the action losses, a direct ℓ1 action head (π1's action loss) and image-text co-training | A from-scratch encoder would need far more data than we have. |
| Joining vision to the LM | Trained jointly; no alignment step described | A new 2 × 2 merging projector; stage 2a, 2,000 image-text-only steps with the vision encoder fixed (the first 400 for the projector alone); then the joint run, in which vision and action train together | A short connecting step first, because our LM is small and our image-text data far smaller than π1's; the vision encoder learns in the joint run, as in π1 |
| Cameras and history | Several cameras, the current view plus earlier ones | One fixed camera, current frame only | Bridge's fixed view. |
| Robot state | In the input sequence | One LM token, plus a projection added to the action tokens | Under KI the LM token alone is trained only through token losses. |
| Action network | From scratch, separate weights, reads the LM's keys and values | The same pattern at about 0.44B: 28 layers, width 1,024 | Sizes copied from arXiv 2610.19825. |
| Knowledge insulation | Yes | Yes, from the start | Same. |
| Vision-language data during robot training | Internet data and human video | About 0.9 million image-text examples, growing to about 2.6 million as the Bridge grounding set grows: alone in stage 2a, then on every step at weight 0.1 in stage 2b, 60% of it Bridge grounding | Budget. |
| Coarse action tokens | Yes (tokenizer not stated) | FAST, vocabulary 1,024, with a separate head | Nearest open choice. |
| Action chunk | Not stated | Start with 8, execute 4, at 5 Hz; tuned on practice layouts | Bridge and the SimplerEnv protocol. |
| Video targets | Future latents from a frozen Wan VAE, predicted with the actions in one sequence of the generation expert | Wan 2.1 latents of t+5 and t+10, single frames, 128 tokens, plus the clean current frame as 64 tokens the actions never see | Bridge runs at 5 frames per second. |
| Video training | In the main run, with decoupled noise schedules, adaptive RMSNorm from one shared time projection, and a self-flow loss | The same, in the stage-2b run again from the same stage-2a checkpoint (stage 3); adaptive norms on video tokens only | So the comparison with plain 2b differs only in the video part (decisions.md, section 9). |
| Video signal into the LM | Blocked (follows KI) | Blocked | Same. |
| Reasoning text | Thinking, scene description, plan check and subtask, plus motion-level text | Subtask only | Subtask labels exist for Bridge; the rest would need new labels. |
| Value model | A separate expert trained with the policy | Version 1: a small head on stored features of the frozen LM, with cross-fitted labels | Cheaper, easier to debug, less prone to memorising episodes. |
| Where the rank enters | In the LM's context | Added to the action tokens, zero-initialised | Under KI an LM-side q would barely be learned. |
| Training schedule | One joint run with every part from the start, then fine-tuning | One joint run for vision, language and actions, run a second time with video as stage 3; text and ranks each added later as a fine-tune | Budget. Adding an idea late asks a different question, so video joins the main run, as in π1. |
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
| 4 | Label-join scripts written during planning | The collator with dropout and staleness; text loss; the decoding loop; the swap test |
| 5 | RLinf return and two-hot code; `quac-rl` rank and sampler | The feature cache; the value head; cross-fitting; rank inputs; the rollout collector; the diagnostics |

The action expert and the projector are the largest new pieces.

---

## 14. Design risks most likely to waste a run

| # | Risk | What it would waste | Cheap early test |
|---|---|---|---|
| 1 | **A pretrained part is fed something it was not trained on,** or its weights silently failed to load: wrong pixel scaling for the vision encoder, a wrong tokenizer setting for the LM. The run trains, but the pretrained ability is gone. | Stage 2 and everything built on it | The step-0 tests of section 3.5. |
| 2 | **The LM never learns to read the image tokens,** so actions come only from the state and the prompt. | Stage 2 | Check 6 of section 6.6 (image against blank image); the FAST accuracy curve. |
| 3 | **Unfreezing damages the vision encoder.** | Stage 2 | The losses around step 300 of stage 2b, the ViT head's loss against the average-action baseline; the vision learning rate kept at 0.05 times the base rate. |
| 4 | **Throughput far below the pilot's.** Real data loading, the image-text steps and four-card scaling are not yet measured. | Calendar time | A short timed run with real data before the first long run; checkpoints that resume the data order. |
| 5 | **A mask or position leak.** Actions see FAST or video tokens, or the value model sees subtask text. The model trains well and fails at test time. | Stages 2 to 5 | Tests on every bold cell of section 1.4; the weight-zero test in stage 3; the step-0 identity in stage 5. |
| 6 | **A mismatch between training and testing:** gripper polarity, rotation frame, image preparation, aspect ratio, normalisation, or the number of executed steps. | Days of testing and false "no-go" decisions | The pipeline check; the client replay; the aspect-ratio check. |
| 7 | **The base model stays weak.** Causes: KI starving an LM that learns only from FAST tokens at a low learning rate, or too few steps. A published FAST-only baseline on Bridge scored 31.2% (the miniVLA paper), a hint that FAST alone teaches slowly. | Stages 3 to 6 | The FAST accuracy curve; the go/no-go check; the levers; longer training. |
| 8 | **The value model's labels are noise.** Bridge demonstrations are nearly all successes, so the value model becomes a clock or memorises episodes. | Stage 5 | The episode-length check; the value diagnostics. |
| 9 | **Practice data leaks test conditions.** | Stages 5 and 6 | One task list read by both collector and evaluator; the collector's assertions. |

---

## 15. Open questions this document cannot settle

- Measured speed on four cards, with real data and with the new vision encoder. The pilot measured one card on a stand-in.
- The items of section 3.6, above all how the paper's action network reads the LM.
- How many image-text examples a text-only LM of this size needs before it reads images well enough to act.
- Whether knowledge insulation helps or hurts at this size. That needs an ablation, which comes later.
- Whether a video loss that cannot reach the LM changes a 0.44B action expert enough to show on 576 states. A small or zero effect is expected.
- π1's exact advantage formula, reward and discount are not public.
- Whether Bridge frames were squashed or cropped from 640 × 480.
