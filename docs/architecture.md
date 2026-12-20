# Architecture

On 20 December 2026 the model's "brain" was changed from SmolVLM2-500M (a whole model of about 460M parameters) to Qwen3-VL-2B (a whole model of about 2.6B). We had found no published score on our test for a model as small as the first design, so there was a real chance it would sit near zero and show nothing, and Qwen3-VL is the model family that π1 itself started from. The reasons and the costs are in [decisions.md](decisions.md), section 3. This document describes the new design. The first design is kept only as the fallback and is summarised in Appendix A.

This document describes every network in this project, how the parts connect, and what is trained at each stage. It is the build specification for the code.

**Nothing in this document has been run yet.** No model has been trained and no speed or memory use has been measured. Every speed, hour, memory figure and expected score below is an estimate and is marked as one.

**Which document wins.** The choices in [decisions.md](decisions.md) override this document. If the two disagree, the decisions file is right and this one should be fixed. How models are tested is described in [evaluation.md](evaluation.md).

## 0. How to read this document

### 0.1 Source flags

Every number carries a flag in square brackets that says where it came from.

| Flag | Meaning |
|---|---|
| **[dec]** | Fixed in [decisions.md](decisions.md). |
| **[src: X]** | Read from a source about this exact model, dataset or setting: a configuration file, a paper, or public code. |
| **[copied: X]** | Copied from a different model or setting, X. It may not be the best value for us. |
| **[ours]** | Our own choice. No source supports the exact value. |
| **[est]** | An estimate or our own arithmetic. Not measured. |
| **[check]** | Not verified yet. It must be checked before anything relies on it. |

"The reference code" means the following. The first three were read for this rewrite and none was run.

- **The Qwen3-VL model files** on Hugging Face (`Qwen/Qwen3-VL-2B-Instruct`): `config.json`, `preprocessor_config.json`, `chat_template.json`, `generation_config.json`, and the parameter count in the model's file listing.
- **The transformers library, version 4.57.0**, folder `models/qwen3_vl`. This code runs the brain, and it is the version starVLA pins [src: starVLA `requirements.txt`].
- **starVLA** ([github.com/starVLA/starVLA](https://github.com/starVLA/starVLA)) at its commit of 10 December 2026. It trains Qwen3-VL with a flow-matching action network on our dataset and tests it in our simulator [dec].
- **LeRobot**, for its Knowledge Insulation policy `fineart_vla` and its flow-matching helpers. Statements about it are carried over from the earlier version of this document.

The code for arXiv 2610.19825, the paper whose layout we copy, has not been released [dec]. What we know about it comes from the paper as recorded in our research notes.

### 0.2 Words and abbreviations

| Term | Meaning |
|---|---|
| π1 | The robot model released by Physical Intelligence in December 2026 ([technical report](https://www.pi.website/download/pi1.pdf)). This project is an unofficial, small rebuild of its recipe. |
| VLM, LM | A vision-language model is an image encoder feeding a language model (LM). |
| Brain, eyes | Our names for the VLM (here Qwen3-VL-2B) and for its image encoder alone. |
| Hands | Our name for the action network: a separate transformer that turns the brain's internal state into robot actions. |
| Judge | Our name for the value model, which estimates how good a situation or action is. |
| Token, width | A token is one position in a transformer's input: a word piece, a summary of image patches, a state vector. The width is the length of the vector that represents each token. |
| Layer, MLP | A transformer layer is an attention step, in which each token looks at other tokens, followed by a small feed-forward network, the MLP. |
| Query, key, value | In attention a token's query is compared with other tokens' keys to decide how much of each of their values it takes in. The stored keys and values of a network are its cache. |
| Heads | Attention is split into parallel parts called heads. Qwen3-VL-2B has 16 query heads that share 8 key and value heads, each of size 128. |
| Causal | Each token sees only the tokens before it, as when writing text left to right. |
| Positions | Numbers that tell a network where each token sits. Qwen3-VL gives every token three: time, height and width. |
| Patch, token merging | The eyes cut the image into 16 × 16 pixel patches. Qwen3-VL then merges each 2 × 2 group of patches into one token. |
| DeepStack | A feature of Qwen3-VL: image features from three depths inside the eyes are added again inside the first three LM layers. |
| Chat template | The fixed wrapping of special tokens Qwen3-VL was trained with, marking who is speaking and where an image starts and ends. |
| Flow matching | Training a network to turn random noise into data (here, action sequences) step by step. Each step at run time is an Euler step. |
| Chunk, re-plan | The model predicts a chunk of 8 future actions. The robot carries out 4, then the model is called again: a re-plan. |
| KI | Knowledge Insulation ([paper](https://arxiv.org/abs/2505.23705)): the hands read the brain's keys and values, but their training signal is blocked from flowing back. The brain learns about actions only through a separate output that predicts coarse action tokens. |
| Gradient, stop-gradient | The gradient is the training signal that says how to change each weight. A stop-gradient blocks it at one point. |
| FAST | An action tokenizer ([paper](https://arxiv.org/abs/2501.09747)) that turns an action chunk into a short sequence of discrete symbols: the "coarse action tokens". |
| CE, MSE | Cross-entropy, the usual loss for predicting discrete tokens, and mean squared error. |
| VAE, latent | A VAE compresses an image into a small grid of numbers, the latent. We use the frozen Wan 2.1 video VAE only as a compressor. |
| Parent, twin, fine-tune | The parent is the model trained in stage 2. A fine-tune is a shorter round of training that starts from it. In each later stage two fine-tunes run side by side: one adds the idea and its twin leaves it out. |
| Frozen | A frozen part still runs but does not learn. |
| Learning rate, warm-up | The learning rate is how large each training update is. During warm-up it rises from zero. |
| Logits | The raw scores a network gives each possible token. |
| AdamW | The standard optimiser. It keeps two running averages for every trained weight, which is why training needs several times more memory than running. |
| Batch, gradient accumulation | The batch is the number of examples per update. Gradient accumulation reaches a large batch by summing the gradients of several smaller "micro-batches". |
| Activations | The intermediate results a network must keep during training to compute gradients. |
| Recomputing activations | A memory-saving trick, also called gradient checkpointing: keep only some activations and recompute the rest when needed. It saves memory and costs time. |
| Adapters | A memory-saving trick, also called LoRA: freeze a network's own weights and train small extra matrices beside them. |
| fp32, bf16 | Number formats of 32 and 16 bits. |
| q01 / q99 normalisation | Scaling a number so its 1st percentile maps to −1 and its 99th to +1, then clipping. |
| Advantage, rank | How much better an action turned out than the judge expected, and the same thing written as a percentile between 0 and 1. |
| Probe | A small model trained on frozen features to test what information they contain. |
| SimplerEnv, ManiSkill | SimplerEnv is the standard simulator test for models trained on Bridge. A faster copy of the same robot exists in ManiSkill 3. |
| Standard tasks, main comparison set | The four SimplerEnv tasks for the Bridge robot, and the 576 fixed starting states on the ManiSkill 3 copy on which every pair of twins is compared [dec]. |
| Practice tasks, tuning layouts | Simulator tasks and layouts kept apart from the test tasks. Rollouts for training and all tuning choices use only these [dec]. |

### 0.3 Flow-matching convention

The project uses the convention of the LeRobot helpers (`FlowConvention.NOISE_AT_ONE`) [src: LeRobot code]:

- τ = 1 is pure noise and τ = 0 is data.
- The noisy sample is x_τ = τ·ε + (1 − τ)·x, where x is the true action chunk and ε is random noise.
- The network predicts a velocity, and its training target is u = ε − x.
- At run time, start from noise at τ = 1 and take K Euler steps of size −1/K down to τ = 0.

starVLA and open-pi-zero both use the opposite convention, in which time 0 is noise [src: starVLA code, `LayerwiseFM_ActionHeader.py`; open-pi-zero code]. Code copied from either must have its time flipped.

---

## 1. The whole model at the end of stage 5

### 1.1 Block diagram

Parts marked "training only" are not used when the robot runs.

```mermaid
flowchart LR
  subgraph IN["Inputs at time t"]
    IMG["Camera image_0,<br/>256 x 256, not resized"]
    PR["Prompt: Task + instruction"]
    ST["Robot state, 7 numbers"]
  end

  subgraph BRAIN["Brain: Qwen3-VL-2B, all 28 LM layers, about 2.13B"]
    EYES["Eyes: 24 layers, width 1,024, 0.41B<br/>2 x 2 token merging: 64 tokens"]
    LM["LM layers 1-28, width 2,048"]
    HEAD["LM output head (shared with the word table)<br/>writes the subtask text"]
    FASTH["FAST head, 1,025 classes<br/>training only"]
  end

  CACHE[("Per-layer keys and values of the brain.<br/>Read-only for the hands,<br/>gradient stopped under KI")]

  subgraph HANDS["Hands: about 0.44B, 28 layers, width 1,024"]
    ACT["8 noisy action tokens<br/>+ state input + rank and source tag"]
    VID["128 noisy video tokens:<br/>Wan 2.1 latents of t+5 and t+10<br/>training only, stage 3"]
  end

  subgraph JUDGE["Judge, version 1, about 4.4M, training only"]
    VAL["Small head on stored brain features<br/>image, prompt, state only"]
  end

  IMG --> EYES --> LM
  EYES -. "DeepStack: extra image features into LM layers 1-3" .-> LM
  PR --> LM
  ST --> LM
  LM --> HEAD
  LM --> FASTH
  LM --> CACHE
  CACHE --> ACT
  CACHE --> VID
  ACT -. "video reads actions; actions never read video" .-> VID
  LM -. "stored features of the parent brain" .-> VAL
  VAL -- "rank, training only" --> ACT
  ACT --> OUT["Velocity for 8 x 7 actions;<br/>10 Euler steps; execute 4"]
```

### 1.2 Parameter budget

**The brain, read from files.** The model's file listing gives **2,127,532,032** parameters [src: Hugging Face API]. We rebuilt that total from the shapes in `config.json` and the layer definitions in the transformers code, and the sum matches exactly.

| Piece | Arithmetic | Parameters |
|---|---|---|
| Attention in one LM layer | queries 2,048 × 2,048, keys 2,048 × 1,024, values 2,048 × 1,024, output 2,048 × 2,048 | 12,582,912 |
| MLP in one LM layer | 3 matrices of 2,048 × 6,144 | 37,748,736 |
| Norms in one LM layer | 2 × 2,048, plus 2 × 128 for the query and key norms | 4,352 |
| 28 LM layers | 28 × 50,336,000 | 1,409,408,000 |
| Final norm | 2,048 | 2,048 |
| Word table | 151,936 × 2,048, shared by the input and the output head | 311,164,928 |
| **Language model** | | **1,720,574,976** |
| Eyes: patch embedding | 3 colours × 2 frames × 16 × 16 × 1,024, plus 1,024 | 1,573,888 |
| Eyes: position table | 2,304 × 1,024 | 2,359,296 |
| Eyes: 24 layers | 24 × 12,596,224 (width 1,024, MLP 4,096, 16 heads) | 302,309,376 |
| Eyes: merger to the LM's width | 4,096 → 4,096 → 2,048 | 25,174,016 |
| Eyes: 3 DeepStack mergers | 3 × 25,180,160 | 75,540,480 |
| **Eyes** | | **406,957,056** |
| **Brain as published** | 1,720,574,976 + 406,957,056 | **2,127,532,032** |

**The hands, our estimate.** The paper gives 28 layers, width 1,024 and 16 heads [src: arXiv 2610.19825, from our notes]. Two more sizes are needed to count parameters, and both are our choices:

- So that the hands can read the brain's keys and values directly, their attention uses the brain's shapes: 16 query heads and 8 key and value heads of size 128 [ours].
- The MLP is 3,072 wide, three times the hands' width, which is the brain's own ratio (6,144 / 2,048) [ours]. The paper's MLP size is not in our notes [check].

| Piece | Arithmetic | Parameters |
|---|---|---|
| Attention in one layer | queries 1,024 × 2,048, keys 1,024 × 1,024, values 1,024 × 1,024, output 2,048 × 1,024 | 6,291,456 |
| MLP in one layer | 3 matrices of 1,024 × 3,072 | 9,437,184 |
| Norms in one layer | 2 × 1,024, plus 2 × 128 | 2,304 |
| 28 layers | 28 × 15,730,944 | 440,466,432 |
| Action input and output, time network, state input | Linear(7 → 1,024), Linear(1,024 → 7), MLP(2,048 → 1,024 → 1,024), Linear(7 → 1,024) | about 3.2M |
| **Hands** | | **about 444M [est]** |

The decisions file rounds this to "about 0.45B, to be confirmed when it is built". With an MLP four times the width the hands would be about 0.53B [est].

**The whole model.**

| Part | Parameters | Trains in | Source |
|---|---|---|---|
| Eyes | 407.0M | stage 2 only; frozen afterwards [ours] | [src: files] |
| LM layers 1 to 28 and final norm | 1,409.4M | stages 2 and 4, and the optional stage-3 arm | [src: files] |
| Word table (also the output head) | 311.2M | never [ours] | [src: files] |
| State projection into the brain, Linear(7 → 2,048) | 0.02M | stages 2 and 4 | [ours] |
| FAST input embedding (1,025 × 2,048) and FAST head (2,048 → 1,025) | 4.2M | stage 2 (KI parent only) and stage 4 | [ours] |
| **Brain subtotal** | **about 2.13B** | | |
| **Hands** | **about 0.44B** | stages 2 to 5 | [est] |
| Video modules (section 7.3) | 3.7M | stage 3, training only | [ours; est] |
| Rank and source-tag inputs (section 9.4) | 0.27M | stage 5 | [ours; est] |
| Judge, version 1 (section 9.2) | about 4.4M | stage 5, training only | [ours; est] |
| **Total at the end of stage 5** | **about 2.58B** | | [est] |

The decisions file calls this "about 2.6B". About 2.57B of it is used when the robot runs.

### 1.3 The token sequence at each stage

One training example is laid out as below [ours]. The first two lines are the "prefix" that the hands read. The wrapper tokens come from Qwen3-VL's chat template, which has no default system message [src: `chat_template.json`].

```
<|im_start|>user\n<|vision_start|> [64 image tokens] <|vision_end|> Task: <instruction>\n [STATE]
<|im_end|>\n<|im_start|>assistant\n
Subtask: <text>\n                      (stage 4 onward, in half of the training examples)
[FAST tokens] [END]                    (training only, whenever the brain trains)
```

| # | Segment | Lives in | Typical | Cap | Source |
|---|---|---|---|---|---|
| 1 | Chat wrapper tokens | brain | 10 | 10 | layout [src: `chat_template.json`]; count [est], to be counted with the tokenizer |
| 2 | Image tokens (256 × 256) | brain | 64 | 64 | [src: `config.json`, processor code]: 16 × 16 patches merged 2 × 2 |
| 3 | Prompt `Task: <instruction>\n` | brain | about 18 | 32 | [est], counted for the old tokenizer; cap [ours] |
| 4 | State token | brain | 1 | 1 | [dec] |
| 5 | `Subtask: <text>\n` | brain | about 9 | 16 | [est], counted before the brain changed; cap [ours] |
| 6 | FAST tokens, then an end token | brain | about 11 to 31 | 33 | [est]; cap [ours] |
| 7 | Action tokens (one noisy chunk of 8 × 7) | hands | 8 | 8 | [dec] |
| 8 | Video tokens (2 future latents × 64) | hands | 128 | 128 | [dec] |

What each network sees at each stage, with the typical counts [est]:

| Stage and run | Brain tokens | Of which the hands read | Hands tokens |
|---|---|---|---|
| Stage 2, KI parent, training | 93 prefix + 11 to 31 FAST (at most 140) | 93 (at most 107) | 8 |
| Stage 2, plain twin, training | 93 | 93 | 8 |
| Stage 3, training | 93 (brain frozen, no FAST) | 93 | 136 in the video twin, 8 in the other |
| Stage 4, training, with a subtask | 93 + 9 + 11 to 31 FAST (at most 156) | 102 (at most 123) | 8 |
| Stage 5, policy training | 93, or 102 with a subtask | the same | 8 |
| Running, stages 2 and 3 | 93 | 93 | 8, passed through 10 times |
| Running, stages 4 and 5 | 93, then up to 16 written subtask tokens | up to 109 | 8, passed through 10 times |

The rank and the source tag are added to the 8 action tokens as vectors, not as extra tokens. The judge reads 18 stored brain vectors per frame.

### 1.4 Attention: who sees whom

Rows are the tokens that look. Columns are the tokens looked at. ✓ means the row sees the whole block. "c" means causal: each token sees itself and earlier tokens only. ✓sg means the row sees the block's keys and values with the **gradient stopped**, which is Knowledge Insulation (in the plain stage-2 twin these cells are plain ✓). ✗ means never visible.

| looks ↓ / looked at → | PREFIX (wrapper, image, prompt, state) | SUBTASK | FAST | ACT | VIDEO |
|---|---|---|---|---|---|
| PREFIX | c | ✗ | ✗ | ✗ | ✗ |
| SUBTASK | ✓ | c | ✗ | ✗ | ✗ |
| FAST | ✓ | ✓ | c | ✗ | ✗ |
| ACT (hands) | ✓sg | ✓sg | **✗** | ✓ | **✗** |
| VIDEO (hands) | ✓sg | ✓sg | ✗ | **✓** | ✓ |
| Judge (version 1) | stored features | **✗** | **✗** | not applicable | not applicable |

The bold cells are the rules that matter most, and each has a unit test:

1. Action tokens never see FAST or video tokens. Both are absent when the robot runs.
2. Video tokens see the action tokens. This is the only route by which predicting video can shape the actions.
3. The judge sees neither the subtask text, the FAST tokens nor any action. FAST tokens encode the recorded actions, and the subtask labels were written by a labeller that saw the whole episode, so either would leak the answer.
4. No brain token ever sees a hands token.

**The brain is causal from the first token to the last**, because that is how Qwen3-VL was trained and how the transformers code builds its mask [src: transformers code, `create_causal_mask`]. The first design let image and prompt tokens see each other in both directions. That came from the SmolVLA code and is dropped [ours].

### 1.5 How the hands attach

- The hands have 28 layers, one paired with each brain layer [dec].
- Each hands layer has one attention step. The hands' queries look at the paired brain layer's keys and values and at the hands' own, side by side, under the mask above [ours]. This is the layout π0 uses: two sets of weights inside one attention.
- The brain's keys and values are read-only. Under KI they pass through a stop-gradient first.
- The brain normalises its queries and keys head by head and then rotates them by position, and its cache holds the keys after both steps [src: transformers code, `Qwen3VLTextAttention`]. The hands do the same to their own queries and keys so the two sets are on the same scale [ours].
- The hands are trained from scratch, as in π1.

**What is not settled.** The paper's code is not released, so we do not know exactly how its network reads the brain [check]. Its numbers (28 layers, width 1,024, 16 heads) are also exactly what starVLA's `QwenPI_v3` head would build on a 28-layer brain: one block per brain layer, width 1,024, 1,024 / 64 = 16 heads [src: starVLA code]. That head reads the brain differently: each block takes the brain layer's **output vectors**, through a norm and a linear layer, and looks at them with its own keys and values. The paper may have used that wiring and not ours.

We keep reading keys and values because that is what π1 and the KI paper describe. The starVLA wiring is the fallback if ours proves hard to build, since it is already written and tested on this data. KI works the same way in it: the stop-gradient goes on the output vectors. It would be about 0.42B plus 0.06B of projections [est, scaled from the 4B breakdown in starVLA's code comments].

### 1.6 Position numbers

Qwen3-VL gives every token three position numbers [src: `config.json`; transformers code, `get_rope_index`]. A text token gets the same number on all three. An image's 64 tokens share one time number and take height and width numbers from their place in the 8 × 8 grid, and the text after the image continues from the largest number used plus one. So the 64 image tokens use up only 8 position numbers, and a token's position is **not** its count in the sequence.

- **Brain:** positions come from the model's own function, never from a counter of our own.
- **Hands** [ours]: let p be the largest position among the brain tokens the hands read. Action k (k = 0 … 7) gets p + 1 + k on all three axes. The video latents for t+5 and t+10 get p + 1 + 5 and p + 1 + 10, so actions and video share one time axis. The 64 tokens of one latent share that number and are told apart by a learned 8 × 8 spatial embedding.
- Positions never depend on whether FAST or video tokens are present. They do depend on whether a subtask is present, which is intended: at run time the subtask is written first.

---

## 2. Pieces shared by all stages

### 2.1 Data, images, state and actions

The data choices are fixed in [decisions.md](decisions.md), section 2. In short:

- **Dataset:** BridgeData V2 in the copy `IPEC-COMMUNITY/bridge_orig_lerobot`, camera `image_0` only, 256 × 256, 5 frames per second [dec]. starVLA's data loader is built for this copy [src: starVLA README].
- **Episodes for stages 1 to 4:** only those with a written instruction, about 1.31 million frames [dec]. 4% of episodes are kept for validation and three whole scenes are held out for probes [dec].
- **Statistics** for normalisation and the FAST tokenizer are fitted on the training split only [ours].
- **Images:** the 256 × 256 frame is used as it is [dec], with pixel values scaled to the range −1 to 1 [src: `preprocessor_config.json`]. The Qwen processor rounds each side to a multiple of 32 pixels and enlarges any image below 65,536 pixels [src: transformers code, `smart_resize`]. 256 × 256 is exactly 65,536 pixels, so it passes through unchanged and gives 64 tokens.
- **One function** prepares images in the training loader and in the simulator client [dec]. starVLA uses two different resize calls, one in its loader and one in its evaluator [src: starVLA code]. We avoid that.
- **Aspect ratio:** Bridge was recorded at 640 × 480 and stored at 256 × 256. On day 1, check whether it was squashed or cropped, and treat simulator frames the same way [ours].
- **State:** 7 numbers: x, y, z, roll, pitch, yaw, gripper. The dataset's unused eighth entry is dropped [src: open-pi-zero Bridge config]. The first 6 are q01/q99-normalised. The state enters the brain as one token [dec].
- **Actions:** 7 numbers per step: changes in position and rotation, and the gripper [dec]. For the gripper, 1 means open [src: open-pi-zero]. The 6 motion numbers are q01/q99-normalised.
- **Chunk:** predict 8 actions (1.6 seconds), execute 4, then predict again [dec]. If an episode ends early the chunk is padded with the last action and the padding is left out of the loss.
- **Time sampling:** τ = 0.999 · Beta(1.5, 1) + 0.001, which favours the noisy end [src: KI paper]. starVLA uses the same Beta shape in its mirrored convention [src: starVLA code]. 10 Euler steps at run time [dec].

### 2.2 Twins and branches

All stages after stage 2 are run as **twins** [dec]: two fine-tunes that start from the same checkpoint and differ only in the idea being tested. Twins share the starting weights, the data order, the action noise and τ values (from one dedicated random-number generator), the steps, batch size and schedule, the memory-saving trick chosen by the pilot, and all code except the switched-off idea. Any new module is created in both twins, even in the one that does not use it, so that creating it does not shift any random stream [ours].

**Branch fine-tune defaults** for stages 3 to 5 and 7 [ours]: a fresh AdamW optimiser (β = 0.9, 0.95; weight decay 0; gradient clipping at 1.0), a 200-step warm-up, then a constant learning rate. The hands train at 1e-4.

**The honest limit:** a twin pair answers "does adding this idea as a short fine-tune of a trained parent change the model?". π1 trained everything together from the start, which is a different question [dec].

### 2.3 Model forms, memory and time

Hardware is described by memory size only: "an 11 GB card" or "a 48 GB card".

| Form | What trains | Card |
|---|---|---|
| Tiny: the stage-1 policy, about 36M | everything | 11 GB |
| Parent: brain + hands | everything except the word table | 48 GB, with a memory-saving trick |
| Branch-L: parent with eyes and word table frozen | LM layers, FAST parts, hands | 48 GB |
| Branch-E: parent with the whole brain frozen | hands and the stage's new modules | 48 GB |

Small 11 GB cards cannot train the last three forms [dec]. They still serve stage 1, stage 6, the judge's small heads and data preparation.

**Memory, all estimates.** Training a weight in 32-bit numbers takes about 16 bytes: 4 for the weight, 4 for its gradient and 8 for AdamW's two running averages. A frozen weight held in 16-bit numbers takes 2 bytes. Activations come on top.

| Form | Arithmetic | Weights and optimiser [est] |
|---|---|---|
| Parent, every weight trained | 2.58B × 16 bytes | about 41 GB |
| Parent, word table frozen | 2.26B × 16 + 0.31B × 2 bytes | about 37 GB |
| Branch-L | 1.86B × 16 + 0.72B × 2 bytes | about 31 GB |
| Branch-E | 0.45B × 16 + 2.13B × 2 bytes | about 11.4 GB |
| Running only, 32-bit | 2.58B × 4 bytes | about 10.3 GB |
| Running only, 16-bit | 2.58B × 2 bytes | about 5.2 GB |

The first two rows are the "35 to 45 GB for the weights and the optimiser alone" in the decisions file. They leave only a few GB of a 48 GB card for activations, which is why the parent needs a memory-saving trick. Branch-E alone already exceeds 11 GB, which is why the twin fine-tunes moved to the large cards.

**Time, all estimates.** Nothing has been timed. The one anchor is arXiv 2610.19825, which trained this layout (224 pixel images, chunk 8) on 6.4 million examples in 69.7 GPU-hours on H100 cards, about 25 examples a second per card [src: paper, from our notes]. Its video variant took 21% longer. The decisions file assumes a 48 GB card is three to four times slower, which is a guess. Under that guess:

- a stage-2 run of 5,000 × 256 = 1.28 million examples takes 40 to 60 hours [dec; est], which means about 6 to 9 examples a second;
- each later fine-tune of 4,000 × 128 = 512,000 examples is allowed 10 to 25 hours [dec; est].

The paper trained without KI or FAST tokens, and we do not know which memory tricks it used. The KI paper reports about 20% more compute per step than a plain flow loss [src: KI paper, from our notes], and recomputing activations also costs time. Our real speed may be lower than the guess.

---

## 3. What was checked in Qwen3-VL and starVLA

The first design listed traps found in the SmolVLA code. None applies now, because that code is no longer used. This section replaces the list with what we could verify by reading the Qwen3-VL files, the transformers code and the starVLA code. Nothing here was run.

### 3.1 The brain

1. **Sizes.** 28 LM layers, width 2,048, MLP 6,144, 16 query heads and 8 key and value heads of size 128, vocabulary 151,936, tied word tables. Eyes: 24 layers, width 1,024, patch 16, 2 × 2 merging, DeepStack indexes [5, 11, 17] [src: `config.json`]. Apache-2.0, weights stored in bf16 [src: Hugging Face API].
2. **Image size.** A 256 × 256 frame is not resized and gives 64 tokens. A 224 × 224 frame is below the processor's minimum and would be enlarged to 256 × 256 [est: arithmetic on `smart_resize`, not run]. starVLA resizes to 224 and leaves the processor's limits alone [src: starVLA code], so its brain very likely also sees 64 tokens per image. An early note of ours said 49 tokens at 224 pixels. That holds only if the minimum is lowered.
3. **Positions.** An image uses 8 position numbers for its 64 tokens (section 1.6). Code that counts tokens to get positions would be wrong.
4. **DeepStack.** The eyes hand over features from after their 6th, 12th and 18th layers. Each set is merged to 64 tokens and added to the image positions after LM layers 1, 2 and 3 [src: transformers code, `_deepstack_process`]. A hand-written loop over the LM layers that skips this would feed the brain images it was not trained on. Our wrapper therefore calls the model's own forward pass.
5. **Attention.** The LM is causal. Queries and keys are normalised per head before the position rotation [src: transformers code].
6. **Tied word table.** The output head has no weights of its own [src: `config.json`]. Freezing the word table also freezes the output head. We accept that: subtask text uses ordinary words the brain already knows, and FAST tokens have their own small head [ours].
7. **Decoding default.** The model ships with sampling switched on [src: `generation_config.json`]. Our subtask decoding is greedy, so sampling must be switched off explicitly.
8. **Recomputing activations.** The LM layers and the eyes' layers are built on the library's checkpointing base class, and the model declares support for it [src: transformers code]. Whether it works together with reading the cache is not known [check].

### 3.2 starVLA

1. **How it loads the brain.** It loads the model in bf16 and wraps each example in the chat template: one user message with the images and then the text, followed by the assistant marker [src: `QWen3.py`]. Our prefix follows the same template.
2. **A loading flag we do not copy.** It loads with `ignore_mismatched_sizes=True` [src: `QWen3.py`]. With that flag a weight whose shape does not fit is replaced by random numbers with only a warning. We load strictly.
3. **Its flow head is not our hands.** `QwenPI` and `QwenPI_v3` feed the output vectors of the 28 LM layers to a 28-block network that looks at them with its own keys and values [src: `QwenPI.py`, `QwenPI_v3.py`, `cross_attention_dit.py`]. It does not read the brain's keys and values. Our hands have to be written (section 1.5).
4. **No Knowledge Insulation.** Nothing stops the gradient between head and brain, and no FAST loss runs beside the flow loss [src: same files]. starVLA's flow head is close to our **plain twin**.
5. **Two noise draws per example.** The brain runs once per example and the head runs twice with different noise [src: `QwenPI.py`]. Worth copying [ours].
6. **Its Bridge recipe is not ours.** It trains on Bridge plus the Google Robot data, at 224 pixels, with no robot state, a chunk of 16 and 4 flow steps. Its evaluator blends overlapping chunks, re-plans every step and runs 120 steps per episode [src: `starvla_cotrain_oxe.yaml`, `model2simpler_interface.py`, `star_bridge.sh`]. Our settings are fixed in the decisions file.
7. **Its learning rates** are 1e-5 for the brain and 1e-4 for the action network, with AdamW β = (0.9, 0.95) and clipping at 1.0 [src: `starvla_cotrain_oxe.yaml`]. Ours are the same.
8. **No 2B recipe.** The repository has no configuration or checkpoint for Qwen3-VL-2B. Its flow-head checkpoint for this test is a Qwen3-VL-4B trained on Bridge plus the Google Robot data, listed at 69.8% under starVLA's own test settings [src: starVLA model list and code comments]. There is still no published number for exactly our setup [dec].
9. **No memory-saving switch for this brain.** The Qwen3 wrapper has no option for recomputing activations and the action trainer has no adapters [src: starVLA code]. Both are ours to add.

### 3.3 Tests that must pass before any long run

1. **Weights.** Load strictly, with no missing or unexpected weights, and compare three weights with the published file [dec for "checked at step 0"].
2. **The brain still works.** Before any training, the brain run through our wrapper describes a Bridge frame sensibly [dec].
3. **Same numbers as the library.** On 1,000 Bridge instructions with images, the next-token loss from our wrapper (with the state token, FAST parts and hands off) equals the plain transformers loss to within 1e-3 relative [ours].
4. **Image path.** Our preparation function gives the same pixel values as the Qwen processor, and the prompt holds exactly 64 image tokens.
5. **Positions.** The position numbers our wrapper passes equal those of the model's own function, with and without a subtask.
6. **Read-only cache.** The brain's keys and values are identical before and after the hands run.
7. **Who trains.** After 10 steps, every part that should train has changed and every frozen part is bit-identical.

### 3.4 Still to be checked

- How the network in arXiv 2610.19825 reads the brain, and its MLP size.
- Whether the brain's keys and values can be collected with their gradient intact, which the plain twin needs, and whether that works with recomputing activations.
- The token counts of the chat wrapper, prompts, subtasks and FAST tokens under Qwen's tokenizer.
- Whether a state token placed inside the user turn disturbs the brain's text ability. Test 2 is also run with it present.
- Whether 1e-5 is a high enough learning rate for a brain that, under KI, learns only from token losses. The first design planned a pilot for this, which was dropped with the brain change [dec]. The rate is copied from starVLA and watched through the FAST accuracy in stage 2.
- Whether the brain trains stably in bf16 under our losses.

---

## 4. Stage 0: the memory and speed pilot

The decisions file lists two early measurements that depend on this model: whether it trains inside 48 GB and how fast, and whether it can be run for testing on an 11 GB card. One short pilot answers both before any long run [dec].

**What is run** [ours]. The full stage-2 model with real data and real losses, for a few hundred steps per arm [dec], recording peak memory and examples per second.

| Arm | What it is | Expected [est] |
|---|---|---|
| A | Parent form, word table frozen, bf16, activations recomputed in the brain | about 37 GB fixed, so it fits only if activations stay under about 7 GB |
| B | As A, with an optimiser that keeps its running averages in 8 bits | several GB less than A |
| C | Adapters on the LM layers, the brain's own weights frozen, hands trained in full | about 12 GB fixed plus activations |

Recomputing activations lowers only the activation memory, not the 37 to 41 GB of weights and optimiser state. That is why arm A may still not fit, and why arms B and C exist.

**What it measures.**

1. **Does it fit in 48 GB, and with which trick?** Take the first of A, B, C that stays under about 44 GB at a micro-batch of at least 16 [ours]. The parent and every later twin then use that trick.
2. **Examples per second**, for the Parent, Branch-L and Branch-E forms. The budget needs about 6 to 9 a second for stage 2. If the measured figure is well below that, the hours are re-priced before stage 2 starts.
3. **Can it be run for testing on an 11 GB card?** Running in 32-bit numbers needs about 10.3 GB for the weights alone [est], which leaves almost nothing of 11 GB. Running in 16-bit would fit, but the test settings fix full-precision inference [dec]. The pilot records peak memory and seconds per re-plan (one brain pass and 10 hands passes). If 32-bit does not fit, simulator testing also needs the large cards [dec].
4. **Saving and resuming.** A stage-2 run is longer than the two-day limit on a single job [dec]. The pilot stops a run and restarts it, and the loss curve and data order must continue unbroken.
5. **The step-0 tests** of section 3.3.

**What arm C would change.** With adapters the brain's own weights never move, so the comparison between the KI parent and the plain twin becomes a comparison of adapters. That is a weaker test of KI, and the write-up must say so if arm C is the one that fits.

**What comes out.** A small table of peak memory and examples per second for each arm and form. It replaces the estimates in section 2.3 and decides whether the plan runs as written, runs with new hours, or falls back to Appendix A [dec].

---

## 5. Stage 1: flow matching, from a toy to a tiny policy

Stage 1 does not use the brain, so nothing in it changed. It runs on an 11 GB card.

**What is added.**

1. **A two-dimensional toy.** A path must go around an obstacle, and half the training examples go left and half go right. A plain regression model predicts the average path, which goes straight into the obstacle. A flow-matching model produces paths that go one way or the other. This is why flow matching is used for actions.
2. **A tiny policy (about 36M parameters) on Bridge** [ours]. It exercises the data pipeline, normalisation, flow matching, chunking and the simulator client.

**Layers** [ours]. A ResNet-18, a small standard image network with ready-made weights, giving 64 tokens of width 512. One text token from a frozen, cached SigLIP2-B/16-256 embedding of the instruction, and one state token. Eight action tokens, each joined with an embedding of τ. A transformer of 8 layers, width 512, 8 heads, in which the conditioning tokens cannot see the actions. Output Linear(512 → 7).

**Loss and training.** L = mean over valid (k, d) of (v_θ(x_τ, τ, observation)[k, d] − (ε − x)[k, d])², where k runs over the 8 chunk steps, d over the 7 action numbers, and v_θ is the predicted velocity. Learning rate 1e-4 (ResNet 1e-5), 500-step warm-up [ours]. AdamW (0.9, 0.95), weight decay 0, clipping 1.0 [copied: SimVLA's Bridge recipe, [paper](https://arxiv.org/abs/2602.18224)]. **5,000 steps × batch 256** [dec].

**Checks that must pass.**

1. Overfit one batch of 32 examples: the loss falls by at least 95% [ours].
2. Normalisation round trip is exact to 1e-6, and the gripper means 1 = open in both dataset and simulator client.
3. **Pass mark [dec]:** on held-out data, the sampled chunk beats "always predict the average action".
4. Zeroing the image, or swapping in another task's text, raises the validation loss.
5. Feeding a training episode through the simulator-client code path gives the same actions as offline inference, bit for bit.
6. The four standard tasks run once. There is **no simulator pass mark** [dec]: a policy this small is expected to score near zero.

---

## 6. Stage 2: the parent, with Knowledge Insulation, next to a plain twin

### 6.1 What is added

The brain (Qwen3-VL-2B, all 28 LM layers) and the hands (section 1.5) [dec]. Two models are trained:

- **The KI parent:** the hands read the brain's keys and values with the gradient stopped, and the brain learns about actions through FAST tokens and a separate FAST head. This is the parent for every later stage.
- **The plain twin:** the hands' training signal flows into the brain, and there are no FAST tokens.

The paper trained this layout with no wall between hands and brain and reports good results, so the plain twin is a real contest [dec].

### 6.2 How the parts attach

- **Inputs:** pixel values [B, 3, 256, 256], prompt token ids, state [B, 7], noisy actions [B, 8, 7], and in the KI parent up to 33 FAST token ids. **Outputs:** a velocity [B, 8, 7] from the hands, and in the KI parent FAST logits over 1,025 classes.
- **Two passes** [ours]. Pass 1 runs the brain over the prefix (and the FAST tokens in the KI parent) through the model's own forward pass, keeping each layer's keys and values. Pass 2 runs the hands, which read those keys and values cut to the prefix: with the gradient stopped in the KI parent, and intact in the plain twin. Because no brain token ever sees a hands token, this gives the same values as one joint pass.
- **Action tokens are bidirectional** among themselves [copied: π0 and open-pi-zero].
- **State input into the hands** [ours]. Under KI the brain's state token is trained only through token losses, so the state might never usefully reach the actions. Linear(7 → 1,024)(state) is therefore added to each action token, in both twins.
- **FAST parts** [ours]: an input embedding with 1,025 rows (1,024 codes plus an end token) and a separate head Linear(2,048 → 1,025) on the brain's last layer. This leaves the 151,936-word table untouched. starVLA's FAST variant instead adds action tokens to the vocabulary of a modified base model [src: `QWen3.py`].
- **FAST tokenizer:** fitted on normalised 8 × 7 chunks from the training split, vocabulary 1,024 [copied: miniVLA on Bridge, [paper](https://arxiv.org/abs/2608.10484)], starting from the public `physical-intelligence/fast` tokenizer. Chunks longer than 32 codes are dropped from the FAST loss and their share is logged [ours].
- **Reference for KI:** LeRobot's `fineart_vla` stops the gradient on the VLM's keys and values for the action queries and adds FAST and text losses on the VLM. It is built on a different brain, so our mask and gradient tests are checked against it and nothing more [dec].

### 6.3 Losses and training

- **Plain twin:** L = L_flow, the masked MSE of section 5.
- **KI parent:** L = CE_FAST + α · L_flow, with **α = 1** [src: KI paper].

| Part | Learning rate | Source |
|---|---|---|
| Hands, state inputs, FAST parts | 1e-4 | [copied: starVLA config] |
| LM layers and final norm | 1e-5 | [copied: starVLA config; check, section 3.4] |
| Eyes | 1e-5 | [copied: starVLA config] |
| Word table | frozen | [ours] |

- The brain is frozen for the first 1,000 steps [copied: SimVLA code]. Those steps are **shared**: one run, flow loss only, from which both twins branch.
- Warm-up of 2,000 steps, then a constant rate [copied: SimVLA code], so the parent can later be continued to 20,000 steps with nothing wasted.
- AdamW (0.9, 0.95), weight decay 0, clipping 1.0 [copied: SimVLA; starVLA uses the same].
- **5,000 steps × batch 256 for each twin**, counted from step 0, continuable to 20,000 [dec]. Batch 256 is reached by gradient accumulation.
- One 48 GB card, bf16, with the trick chosen by the pilot. About 40 to 60 hours for each twin [dec; est]. Not measured.

**What the twins share:** the 1,000-step checkpoint, data order, action noise, schedule, memory trick and all code except two switches: the stop-gradient and the FAST loss. The comparison can show whether, at 5,000 steps and one seed, KI changes simulator success, and whether it protects the brain's language ability. For the second, the brain's next-token loss on 1,000 Bridge instructions and on a small set of generic captions is measured before and after training for both twins.

**Run time:** one brain pass over the prefix (about 93 tokens), 10 Euler steps of the hands on the stored keys and values, then execute 4 actions. FAST tokens are never generated at run time.

### 6.4 Checks that must pass

1. **The pilot** (section 4) and **the step-0 tests** (section 3.3).
2. **KI gradient test.** In the KI parent, a backward pass on L_flow alone leaves every brain gradient empty or exactly 0, and one on CE_FAST alone leaves every hands gradient exactly 0. In the plain twin, L_flow gives non-zero gradients in the LM layers.
3. **Mask tests.** Changing the FAST token ids leaves the hands' output bit-identical. Changing the noisy actions leaves the brain's logits bit-identical.
4. **FAST round trip.** decode(encode(chunk)) has a maximum normalised error below 0.02 on 10,000 validation chunks [ours].
5. **Agreement with `fineart_vla`** on the mask for action queries.
6. **Offline.** Validation flow loss and chunk error beat stage 1 on the same held-out episodes.
7. **Gate for building on the parent [dec].** The parent must score clearly above zero in the simulator. The working pass mark is about 15%, measured on the practice tuning layouts and not on test tasks. If it falls short, the parent is trained for longer, decided from validation loss and the tuning layouts, never from test scores.

**Later, if wanted:** continue the parent to 20,000 steps and train two more seeds; the starVLA wiring for the hands as a third model.

---

## 7. Stage 3: predicting future video, next to a no-video twin

### 7.1 What is added

128 noisy video tokens appended to the hands' sequence. They are trained with flow matching to predict the Wan 2.1 VAE latents of frames t+5 and t+10 (1 and 2 seconds ahead) [dec]. Video tokens may look at action tokens. Action tokens never look at video tokens [dec]. The video tokens are dropped at run time, so video prediction can help only by changing the hands' weights during training.

### 7.2 The latent cache

- **VAE:** Wan 2.1 (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, subfolder `vae`), frozen: 16 latent channels, 8× spatial compression [src: Wan config].
- Each frame is encoded alone as a one-frame clip. Take the mean of the latent distribution and normalise each channel with the VAE's published constants [copied: LeRobot's FastWAM policy]. One frame gives 16 × 32 × 32 numbers, 32,768 bytes in 16-bit.
- **Subset:** about 300,000 frames, about 10 GB [dec], chosen by whole episode and spread evenly over tasks [ours]. Both twins train only on it.
- Expected to take between under 1 and about 21 hours on 11 GB cards [est]. This step does not depend on the brain.

### 7.3 How it attaches

- **Targets:** [B, 2, 16, 32, 32] for t+5 and t+10, clamped to the last frame at episode end, cut into 4 × 4 patches to give [B, 128, 256].
- **Video input:** Linear(256 → 1,024) of the noisy patches, joined with an embedding of the noise level, then MLP(2,048 → 1,024 → 1,024), plus a learned 8 × 8 spatial embedding. **Video output:** a norm, then Linear(1,024 → 256), zero-initialised. The video time network is separate from the action one [ours].
- Video tokens go after the 8 action tokens, with the positions of section 1.6. They see the brain's keys and values (gradient stopped), the noisy action tokens and each other.

### 7.4 Noise, loss and training

- Noise level σ_v = 5u / (1 + 4u), with u uniform on (0, 1), which puts 83% of samples above 0.5 [copied: LeRobot FastWAM code]. π1 says only that its schedule is "heavily noise-skewed". σ_v comes from a **separate random-number generator**, so the action noise is identical in both twins.
- z_σ = σ_v · ε + (1 − σ_v) · x_v, and the target velocity is ε − x_v.
- **Video twin:** L = L_flow + **0.1** · L_video [dec]. The paper also uses 0.1 by default [src: paper, from our notes]. **No-video twin:** L = L_flow.
- L_video is a plain mean squared error [ours]. Clamped targets stay in the loss and their share is logged.
- **Branch-E:** the brain is frozen. The hands and the video modules train at 1e-4. **4,000 steps × batch 128 for each twin** [dec], on a 48 GB card [dec]. 10 to 25 hours each [dec; est]. Not measured.
- Compute is matched by steps, not time. The video twin is expected to be about 20% slower per step [est]. The paper measured +21% for its own video variant, which has different targets and token counts.

**What the twins share:** the KI parent, the 300,000-frame subset, the order, the action noise and the frozen brain. The video modules exist in both. The only difference is the 0.1 · L_video term.

### 7.5 The extra arm, if a 48 GB card is free [dec]

Under KI the video loss cannot reach the brain. The two positive published results on Bridge used routes that this blocks: VLAFlow (+12 points, [paper](https://arxiv.org/abs/2607.01586)) predicted future latents in pre-training, and FutureVLA (+9, [paper](https://arxiv.org/abs/2603.10712)) used an alignment loss into the VLM. So a null result for the video twin is the likely outcome [est].

The decisions file therefore allows one extra arm that lets the video signal reach the brain. We specify it so [ours]: the same as the video twin, except that the LM layers train at 1e-5 and the **video** queries read the brain's keys and values without the stop-gradient. Action queries keep it and the FAST loss stays off, so the only signal reaching the brain is the video loss. It uses the Branch-L form, about 31 GB before activations [est], and is a ninth fine-tune outside the eight the budget counts. It runs if a card is free, whatever the video twin's result.

### 7.6 Checks that must pass

1. **Weight zero equals the twin.** With the video weight at 0, the run reproduces the no-video twin's action loss exactly over 500 steps [dec].
2. Appending random video tokens leaves the action velocities bit-identical.
3. Every brain parameter is bit-identical to the parent's at the end of both twins.
4. Decode 200 cached latents and look at the gripper, spoon and carrot. If they are lost, the targets cannot carry what matters.
5. **Does the video branch use the actions?** L_video must be lower when the actions are clean. A flat curve means it ignores them and cannot shape them.
6. **Beats copying the current frame.** Turn the predicted velocity into an estimate of the clean latent, x̂ = z_σ − σ · v̂, and compare its error with that of the current frame's latent.
7. A linear probe for the gripper position at t+5 and t+10 on the action tokens' final features, for both twins.

**Later, if wanted:** training with video from the start, which is what π1 did; image-feature targets in place of VAE latents, which the paper found more robust on changed scenes [src: paper, from our notes].

---

## 8. Stage 4: writing the next subtask, next to a no-text twin

### 8.1 What is added

One short text field, `Subtask: <text>\n`, after the assistant marker and before the FAST tokens. The brain is trained to write it, and at run time it writes it before the actions [dec]. Example: `Subtask: grasp the spoon in the basket`.

All 28 LM layers are kept, so the brain can already write text [dec]. The first design cut its language model in half and needed a pilot to see whether it could still write. That pilot is dropped [dec].

### 8.2 Labels and how the field attaches

- Labels come from `Embodied-CoT/steering_features_bridge`, joined to the episodes as described in decisions.md section 2. Dataset frame j uses label step j + 1 [dec]. They have no stated licence, are used for research only, and are not committed to this repository [dec].
- The subtask tokens are causal and see the prefix. FAST tokens see the subtask. The hands read the subtask's keys and values (gradient stopped), so the text conditions the actions.
- Subtask logits come from the brain's ordinary output head, over 151,936 words.
- **Dropout:** the field is present with probability 0.5, so the model also works without it [dec for "randomly dropped"; 0.5 is ours, after ECoT-Lite, [paper](https://arxiv.org/abs/2505.08243)]. When present, with probability 0.2 the label is replaced by the previous re-plan's label, so that slightly stale text is familiar [ours].

### 8.3 Loss and training

- **Text twin:** L = L_flow + CE_FAST + **0.8** · CE_text [copied: EgoLAP's text weight, [paper](https://arxiv.org/abs/2610.08726)]. **No-text twin:** L = L_flow + CE_FAST.
- **Branch-L:** eyes and word table frozen. LM layers and FAST parts train at 1e-5, the hands at 1e-4.
- **4,000 steps × batch 128 for each twin** [dec], on a 48 GB card. This form needs about 31 GB before activations [est], so it may also need the pilot's trick. 10 to 25 hours each [dec; est]. Not measured.
- Both twins start from the stage-3 **video** twin, with video off. So this stage measures "text, given video fine-tuning", not text alone.

**Run time.** At each re-plan (every 4 steps, 0.8 seconds [dec]) the brain writes the subtask by greedy decoding (always taking the most likely next token), at most 16 tokens, with sampling switched off (section 3.1, item 7). Then the hands take 10 Euler steps on keys and values that include the subtask, and 4 actions are executed. The text twin is also tested with the subtask dropped.

### 8.4 Checks that must pass

1. The label join passes the strict rules in decisions.md section 2.
2. **Text quality gate:** greedy subtask exact match on validation frames of at least 60% [ours].
3. **No true labels in offline action metrics.** They are computed with decoded subtasks or with the field dropped. The labels were written with hindsight, so true labels would flatter the model.
4. Changing the subtask tokens leaves the brain's outputs at prefix positions bit-identical.
5. **Swap test.** Replacing the decoded subtask with another episode's must change the action chunk by more than its spread across noise draws. If not, the hands ignore the text.
6. The text twin with the field dropped should not fall far below the no-text twin.

What to expect: on a real Bridge robot with a 7B model, ECoT-Lite measured 60.4% with no text at test time against 77.5% with full reasoning. That is a different size and a real robot, so it is a hint, not a prediction.

**Later, if wanted:** a second field describing the motion, computed by rule from the next 5 actions; training with text from the start.

---

## 9. Stage 5: the judge and rank-conditioned actions

Stage 5 has three parts: collect simulator rollouts and check that the data can carry a signal, train the judge and label every training frame with a rank, then fine-tune a policy that is told each action's rank next to a twin given shuffled ranks.

### 9.1 Data and the check before spending

- **Rollouts:** about 2,400 episodes on the 8 practice tasks only, from layouts numbered 1100 and up, never with test objects [dec]. Half come from the stage-4 text twin and half from the parent [ours]. Which card collects them depends on the pilot.
- **Bridge:** the language-labelled training episodes, treated as successes [ours].
- **The check [dec]:** if the spread of episode lengths within a task (standard deviation over mean) has a median below 0.1, speed differences among Bridge demonstrations are noise [ours for 0.1]. A first count put the median only just above this, so most of the signal is expected from rollouts.

### 9.2 The judge, version 1

The parent's brain is frozen, so its features for a frame never change. Version 1 stores them once and fits a small head on them [dec; design ours].

- **Features:** the parent brain's last-layer output at prefix positions: the 64 image tokens average-pooled to 16, the mean over the prompt tokens, and the state token. That is 18 vectors of 2,048 numbers, about 74 KB per frame in 16-bit [est].
- **Which frames:** every 4th Bridge training frame and every rollout frame, about 450,000 frames and about 33 GB. With every 8th Bridge frame it is about 21 GB [est]. This is a little over twice the first design's cache, because the vectors are 2,048 wide in place of 960. Whether the disk budget in the decisions file allows for it is not known [check], so the choice is settled once the disk allowance is known. The cache is deleted after labelling.
- **Head:** Linear(2,048 → 384), a learned source-tag token and a learned value token, 2 transformer layers of width 384, then Linear(384 → 201). About 4.4M parameters [ours; est].
- **Source tag:** an embedding over five tags, of which this plan uses two: Bridge demonstrations and simulator rollouts [ours].
- **Never seen by the judge:** subtask text and FAST tokens [dec], and actions [ours].

### 9.3 Rewards, ranks and training the judge

- **Reward:** −1 per step, 0 at a successful last step, −60 at a failed last step, no discount [dec for the form; it follows π*0.6, [paper](https://arxiv.org/abs/2511.14759); 60 is ours].
- **Target:** the sum of future rewards divided by 120 and clipped to [−1, 0], written as a "two-hot" distribution over 201 bins, in which the weight is split between the two nearest bins [copied: π*0.6 for the bins; RLinf for two-hot]. The loss is cross-entropy.
- **Advantage:** A_t = (sum of the next 5 rewards) / 120 + V(o_{t+5}) − V(o_t) [ours for the horizon of 5, which could not be verified in the π*0.6 text].
- **Rank:** the percentile of A_t among frames of the same source and, for rollouts, the same task [ours].
- **Cross-fitting:** the episodes are split into two halves. A head trained on one half labels the other, so no frame is labelled by a head that trained on it [ours].
- Each head trains for **3,000 steps × batch 128** [dec] on an 11 GB card [dec], half Bridge and half rollout frames [ours]. AdamW, learning rate 1e-4, weight decay 1e-4, 500-step warm-up [copied: RLinf].

Storing the features and labelling every policy-training frame need forward passes of the 2.13B brain. Their hours were estimated for the smaller brain and have not been re-estimated [dec].

### 9.4 The policy

- **q and its weight** [copied: `quac-rl`]: with probability 0.25, q = 0 and weight w = 1. Otherwise u is drawn uniformly from [0, 1], q = u · r and w = 2r, where r is the frame's rank.
- **Injection into the hands** [ours]: the features [q, q², sin(πq)] go through MLP(3 → 256 → 1,024) whose last layer is zero-initialised. The source tag goes through Embedding(5, 1,024), zero-initialised, and is replaced by a "null" tag with probability 0.15. Both are **added** to each of the 8 action tokens. Neither enters the brain.
- **Why in the hands and not in the prompt, as in π1:** under KI a q in the brain would be learned only through the FAST loss, so it would barely be learned. And zero-initialised addition makes the hand-over an exact identity at step 0, which is the strongest wiring test available.
- **Loss:** the mean of w · L_flow over the batch [copied: `quac-rl`].
- **Branch-E:** the brain is frozen. The hands and the new inputs train at 1e-4. **4,000 steps × batch 128 for each twin** [dec], 70% Bridge and 30% rollout frames [ours], on a 48 GB card [dec]. 10 to 25 hours each [dec; est]. Not measured.
- **The twins** both start from the stage-4 text twin. The **shuffled twin** gets the same ranks shuffled at random [dec] among frames of the same source and task [ours]. The only difference is whether q carries information.
- **Run time:** the judge is not used. The policy runs with a fixed q of 0.6 or 0.9, chosen once on the practice tuning layouts [ours].

### 9.5 Checks that must pass

1. The check before spending (section 9.1).
2. **Step-0 identity.** Before the first update, both twins' outputs equal the stage-4 text twin's bit for bit.
3. **Judge diagnostics** on held-out episodes [ours]: the value tracks time-to-go on successes (rank correlation above 0.8); it separates successes from failures half-way through an episode (the chance that a random success scores above a random failure is over 0.75, where 0.5 is no better than guessing); the gap between training and held-out episodes is below 0.1, since a larger gap means memorisation ([paper](https://arxiv.org/abs/2611.12676)); and the step number alone explains less than 95% of the value, otherwise the judge is only a clock.
4. If the ranks' standard deviation within a source is below 0.1, stop and report [ours].
5. The collector asserts a practice task, layout ≥ 1100 and no test object for every episode.
6. **q curve.** On the tuning layouts, success rises with q across {0, 0.3, 0.6, 0.9}. The shuffled twin should show no such rise.

**Later, if wanted:** version 2 of the judge [dec: stretch], a separate network built like the hands and trained as π1 trains its own. Its size has not been worked out for the new brain [check].

---

## 10. Stage 6: action training for a ready-made image encoder

Stage 6 does not use the brain, so little in it changed. It runs on an 11 GB card [dec].

A copy of a ready-made image encoder, SigLIP2-B/16-256, is fine-tuned to predict actions, then measured with probes on scenes it never saw [dec]. It can show whether action training made the features better at predicting actions on unseen scenes. It cannot say anything about π1's from-scratch encoder [dec].

- **Losses** [ours]: an action contrastive loss in the style of CAIP ([paper](https://arxiv.org/abs/2606.17256)) that pulls each image and instruction towards its own action chunk and away from others, weight 1.0; a helper that regresses the 8 × 7 chunk, weight 0.25; and a distillation loss that keeps our patch tokens close to the original encoder's, weight 1.0, which guards against forgetting.
- **Training:** encoder at 1e-5, heads at 1e-4 [ours], **3,000 steps** [dec], batch 128 to 256. About 4 to 12 hours [est]. The three held-out scenes are never used.
- **The twin** is the original SigLIP2-B/16-256, unchanged. Three more encoders are probed for reference: an untrained encoder of the same shape, DINOv2-B, and the brain's own eyes [ours]. The brain's eyes are about five times larger [est], so that comparison is not size-matched.
- **Probes** [ours]: a small head predicts the next 4 actions from frozen features, trained on about 150,000 frames and tested on the held-out scenes with three seeds; a linear probe on CIFAR-100, a small standard picture set, for general features.
- **Downstream pair** [ours]: the stage-1 tiny policy trained twice with its ResNet replaced, once by the original encoder and once by ours, both frozen, and tested on the main comparison set. About 3 to 10 hours [est].
- **Checks:** at step 0 our encoder equals the original; image-to-action retrieval on held-out scenes beats a shuffled control; our encoder "passes" if its action probe beats the original's by more than the spread across seeds while the general probe stays within 2 points [ours].

**Later, if wanted:** a from-scratch encoder, closer to π1; and a text-only twin of the brain [dec: stretch]. Qwen3-1.7B has the same shape as the language model inside Qwen3-VL-2B but different weights, so pairing it with our own image encoder would be an equal-shape comparison, not an equal-weights one.

---

## 11. Stage 7: the stacked model against a control chain

- **The stacked chain:** parent → video twin → text twin → rank-conditioned policy.
- **The control chain:** parent → no-video twin → a no-text continuation (Branch-L, 4,000 × 128) → a plain continuation (Branch-E, unweighted flow loss on the stage-5 data mix, 4,000 × 128) [dec: "two extra fine-tunes"; their settings are ours].

Both final models have seen the same steps, batch sizes and data. The result is reported as a staircase: the parent, then each added idea, next to the control chain at the same step counts. Each extra fine-tune runs on a 48 GB card for 10 to 25 hours [dec; est].

It shows whether the stacked additions together changed the model, at one seed. It cannot separate interactions between ideas. Optionally both models are tested on the never-trained-on Google Robot, where the expected score is near zero [dec].

---

## 12. Training settings at a glance

Each value's source flag is in its stage section. All hours are estimates and none is measured.

| Stage | Form | What trains | Learning rates | Steps × batch | Loss | Card | Hours for each run |
|---|---|---|---|---|---|---|---|
| 0 pilot | Parent, three arms | as stage 2 | as stage 2 | a few hundred | as stage 2 | 48 GB | short |
| 1 | Tiny | everything | 1e-4, ResNet 1e-5 | 5,000 × 256 | L_flow | 11 GB | not re-estimated |
| 2 KI parent | Parent | all but the word table | hands 1e-4, brain 1e-5 | 5,000 × 256 | CE_FAST + L_flow | 48 GB | 40 to 60 |
| 2 plain twin | Parent | all but the word table | hands 1e-4, brain 1e-5 | 5,000 × 256 | L_flow | 48 GB | 40 to 60 |
| 3 twins | Branch-E | hands, video modules | 1e-4 | 4,000 × 128 | L_flow (+ 0.1 · L_video) | 48 GB | 10 to 25 |
| 4 twins | Branch-L | LM layers, FAST parts, hands | LM 1e-5, hands 1e-4 | 4,000 × 128 | L_flow + CE_FAST (+ 0.8 · CE_text) | 48 GB | 10 to 25 |
| 5 judge heads | small head | head only | 1e-4 | 3,000 × 128 | CE on two-hot | 11 GB | not re-estimated |
| 5 policy twins | Branch-E | hands, rank inputs | 1e-4 | 4,000 × 128 | weighted L_flow | 48 GB | 10 to 25 |
| 6 | encoder | encoder, heads | 1e-5, 1e-4 | 3,000 × 128 to 256 | contrastive + regression + distillation | 11 GB | 4 to 12 |
| 7 control chain | Branch-L, then Branch-E | as stages 4 and 5 | as stages 4 and 5 | 4,000 × 128 each | no added idea | 48 GB | 10 to 25 |

Shared by every run: AdamW (0.9, 0.95), weight decay 0 (1e-4 for the judge), gradient clipping at 1.0, one seed, chunk 8 with 4 executed, 10 Euler steps, τ from 0.999 · Beta(1.5, 1) + 0.001.

---

## 13. What π1 does and what we do

The π1 column follows the π1 technical report.

| Design element | π1 | This project | Why we differ |
|---|---|---|---|
| Language model | Qwen3-8B, text-only at the start | The 1.72B language model inside Qwen3-VL-2B, already trained on images | Compute. Same family, about a fifth of the size. |
| Image encoder | A large encoder (ViT-g/16) trained from scratch with captioning, action and grounding losses | The ready-made 0.41B encoder inside Qwen3-VL-2B; stage 6 tests action training on a copy of SigLIP2-B with probes | A from-scratch encoder at our budget would be far weaker. |
| Cameras and history | Several cameras, the current view plus earlier ones | One fixed camera, current frame only | Bridge's fixed view. |
| Robot state | In the input sequence | One brain token, plus a projection added to the action tokens | Under KI the brain token alone is trained only through token losses. |
| Action network | From scratch, separate weights, reads the brain's keys and values | The same pattern at about 0.44B: 28 layers, width 1,024 | Sizes copied from arXiv 2610.19825. |
| Knowledge Insulation | Yes | Yes in the parent; a plain twin for comparison | The paper we copy did well without it, so we measure it. |
| VLM co-training data during robot training | Yes | None | Budget. A known weakness: the KI paper uses co-training to protect the brain. |
| Coarse action tokens | Yes (tokenizer not stated) | FAST, vocabulary 1,024, with a separate head | Nearest open choice. |
| Action chunk | Not stated | Predict 8 and execute 4 at 5 Hz | Bridge and the SimplerEnv protocol. |
| Positions | Multi-view positions from a shared time origin | Qwen3-VL's three-number positions in the brain; one shared time axis for actions and video in the hands | One camera. |
| Video targets | Future latents from a frozen Wan VAE | Wan 2.1 latents of t+5 and t+10, single frames, 128 tokens | Bridge runs at 5 frames per second. |
| Video signal into the brain | Blocked (follows KI) | Blocked in the video twin; one optional arm lets it through | The published Bridge gains used routes KI blocks. |
| Video at run time | Dropped | Dropped | Same. |
| Reasoning text | Thinking, scene description, plan check and subtask, plus motion-level text | Subtask only, every 0.8 seconds | Subtask labels exist for Bridge; the rest would need new labels. |
| Value model | A separate expert trained with the policy, scoring both situations and actions | Version 1: a small head on stored features of the frozen parent brain, with cross-fitted labels | Cheaper, easier to debug, less prone to memorising episodes. |
| Where the rank enters | In the brain's context | Added to the action tokens, zero-initialised | Under KI a brain-side q would barely be learned. |
| Data for learning from experience | Imperfect demonstrations and autonomous rollouts | Bridge demonstrations and about 2,400 simulator rollouts on practice tasks | Keeps the simulator test honest. |
| **Training schedule** | **One joint run with every part from the start, then fine-tuning** | **One parent trained for 5,000 steps; each later idea added as a short fine-tune next to a twin** | **Budget. This is a different experiment: it asks whether adding an idea late changes a trained model.** |
| Evaluation | Real robots, many tasks | SimplerEnv and its ManiSkill 3 copy, one seed | No robot. |

---

## 14. What is copied and what is written

| Stage | Copied or adapted from open code | Written new |
|---|---|---|
| Common and stage 0 | LeRobot flow helpers; starVLA's loader for this dataset and its split between a policy server and a simulator client; open-pi-zero's Bridge simulator adapter | The frame store; normalisation statistics; the label join; result files and statistics |
| Pilot and step-0 tests | The transformers Qwen3-VL model and processor, with its switch for recomputing activations; an adapter library | The brain wrapper; the image function; the pilot's three arms; the save-and-resume test; the tests of section 3.3 |
| 1 | torchvision ResNet-18; SigLIP2's text tower | The toy; the tiny policy |
| 2 | `fineart_vla` as the KI reference; the public FAST tokenizer; starVLA's flow head as a cross-check | The 28-layer hands and their attention over the brain's keys and values; masks; positions; FAST parts; state inputs; the shared warm-up and branching |
| 3 | LeRobot's Wan VAE wrapper and constants | The latent cache; video modules; the separate noise generator; the tests and probes |
| 4 | Label-join scripts written during planning | The collator with dropout and staleness; text loss; the decoding loop; the swap test |
| 5 | RLinf return and two-hot code; `quac-rl` rank and sampler | The feature cache; the judge head; cross-fitting; rank inputs; the rollout collector; the diagnostics |
| 6 | SigLIP2 and DINOv2 weights; open_clip's sigmoid loss | The action encoder and losses; the probe suite; the downstream pair |

The hands are the largest new piece. In the first design they came ready-made from LeRobot's SmolVLA code.

---

## 15. Design risks most likely to waste a run

| # | Risk | What it would waste | Cheap early test |
|---|---|---|---|
| 1 | **The brain is fed something it was not trained on:** a wrong chat wrapper, wrong positions, a skipped DeepStack step, a resized image, or weights that silently failed to load. The run trains, but the brain's ability is gone. | The parent and everything built on it | The step-0 tests of section 3.3. |
| 2 | **The model does not fit, or fits only in a weak form** such as adapters. | Stage 2 and the KI comparison | The pilot of section 4. |
| 3 | **Throughput far below the guess.** The slowdown factor is not measured, and KI and recomputation both add time. Runs take several times longer and wait in the queue for large cards. | Calendar time | The pilot's examples per second; checkpoints that resume the data order; the queue test in decisions.md section 6. |
| 4 | **A mask or position leak.** Actions see FAST or video tokens, the judge sees subtask text, or positions shift when optional tokens are dropped. The model trains well and fails at test time. | Stages 2 to 5 | Tests on every bold cell of section 1.4; the weight-zero test in stage 3; the step-0 identity in stage 5. |
| 5 | **A mismatch between training and testing:** gripper polarity, rotation frame, image preparation, aspect ratio, normalisation, or the number of executed steps. | Days of testing and false "no-go" decisions | The pipeline check in decisions.md; the client replay; the aspect-ratio check. |
| 6 | **The parent is too weak**, so every later pair compares two models near zero. Causes: KI starving a brain that learns only from FAST tokens at a low learning rate, or the short 5,000-step run. A published FAST-only baseline on Bridge scored 31.2% (the miniVLA paper), a hint that FAST alone teaches slowly. | Stages 3 to 7 | The FAST accuracy curve; the KI-against-plain twin; the gate in stage 2. |
| 7 | **The judge's labels are noise.** Bridge demonstrations are nearly all successes, so the judge becomes a clock or memorises episodes. | Stage 5 | The episode-length check; the judge diagnostics; the shuffled twin. |
| 8 | **Practice data leaks test conditions.** | Stages 5 and 7 | One task list read by both collector and evaluator; the collector's assertions. |

---

## 16. Open questions this document cannot settle

- Measured memory and speed for every model form. Every figure here is an estimate until the pilot runs.
- Whether simulator testing can run on 11 GB cards.
- The items of section 3.4, above all how the paper's action network reads the brain.
- Whether Knowledge Insulation helps or hurts at this size.
- Whether a video loss that cannot reach the brain changes a 0.44B action network enough to show on 576 states. A small or zero effect is expected.
- π1's exact advantage formula, reward and discount are not public.
- Whether Bridge frames were squashed or cropped from 640 × 480.

---

## Appendix A. The fallback: the first, small design

If the 48 GB cards cannot be had for long enough, the plan falls back to the first design [dec]. Its full specification is in this file's history in the repository, before the rewrite of 20 December 2026. In short:

- **Brain:** SmolVLM2-500M with the first 16 of its 32 language layers kept (width 960), about 352M. Its 86M eyes need 512 pixel input, so frames were enlarged from 256 to 512 to give 64 image tokens.
- **Hands:** about 100M, 16 layers, width 720, in the layout of LeRobot's SmolVLA, which was also the reference code.
- **Whole model:** about 460M.
- **Everything else was the same:** Knowledge Insulation with FAST tokens, the state token, the action chunk, the video targets, the `Subtask:` field, the rank inputs and the judge.
- **Hardware:** the parent trained on one 48 GB card, or on an 11 GB card with the eyes frozen. Later fine-tunes fitted on 11 GB cards. The learning track was priced at 23 to 55 hours on a 48 GB card plus 85 to 330 hours on 11 GB cards [dec; est].
- **Traps in the SmolVLA code:** an embedding scale factor the language model was never trained with, a last layer and output head that the code froze, a cache that was changed in place, and a default that left the brain's weights random. None applies to the Qwen design.
- **A text pilot** had to decide whether a language model cut to 16 layers could still write subtask text.

It is only the fallback because we found no published score on our test for a model this small [dec]. If it is used, every size, memory figure and hour in this document must be replaced with the old ones.
