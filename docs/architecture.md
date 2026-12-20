# Architecture

> **Note, 20 December 2026.** This document describes the first design, built on SmolVLM2-500M (about 460M parameters). The brain has since been changed to Qwen3-VL-2B (about 2.6B in total). The way the parts connect is unchanged: knowledge insulation, flow matching, the video targets, the subtask text and the judge. The sizes, layer counts, image size, memory figures, hours and reference-code notes below are for the smaller design, which is now the fallback. The current model is set out in [decisions.md](decisions.md), section 3, and that file wins wherever the two disagree. This document will be rewritten once the stage-0 pilot has measured the bigger model's memory use and speed.

This document describes every network in this project, how the parts connect, and what is trained at each stage. It is the build specification: someone writing the code should be able to work from it without going back to the research notes.

**Nothing in this document has been run yet.** No model has been trained and no speed has been measured. Every speed, size on disk, run time and expected score below is an estimate, and is marked as one.

**Which document wins.** The choices recorded in [decisions.md](decisions.md) override this document. Where this document gives a value that the decisions file also gives, the two should agree; if they ever disagree, the decisions file is right and this one should be fixed. How models are tested is described in [evaluation.md](evaluation.md); this document only says what each stage must pass before the next one starts.

## 0. How to read this document

### 0.1 Source flags

Every number carries a flag in square brackets that says where it came from.

| Flag | Meaning |
|---|---|
| **[dec]** | Fixed in [decisions.md](decisions.md). |
| **[src: X]** | From a source about this exact setting, model or dataset. X names the source: a paper, a model's configuration file, or a piece of public code that we read. |
| **[copied: X]** | Copied from a different model or setting, X, because no source gives a value for ours. It may not be the best value for us. |
| **[ours]** | Our own choice. No source supports the exact value. |
| **[est]** | An estimate or a piece of our own arithmetic. It has not been measured. |

Two flags can appear together, for example "[dec; copied: SimVLA]", which means the decisions file fixed a value that was originally copied from SimVLA.

Where this document says "the reference code" it means the LeRobot library's SmolVLA policy (`lerobot/policies/smolvla/`), which our model is built on. Statements about it come from reading the code, not from running it.

### 0.2 Words and abbreviations

Each term is also explained the first time it is used in the text.

| Term | Meaning |
|---|---|
| π1 | The robot model released by Physical Intelligence in December 2026, described in their [technical report](https://www.pi.website/download/pi1.pdf). This project is an unofficial, small reimplementation of its recipe. |
| Policy | A model that maps what the robot sees (and its instruction) to what the robot does next. |
| VLM | Vision-language model: an image encoder feeding a language model, trained on pictures and text. |
| VLA | Vision-language-action model: a VLM extended so that it also outputs robot actions. |
| LM | Language model. |
| Brain | Our name for the VLM part of the model: the image encoder plus the language model. |
| Eyes | Our name for the image encoder alone. |
| Hands | Our name for the action network (also called the "action expert"), a separate transformer that turns the brain's internal state into robot actions. |
| Judge | Our name for the value model, which estimates how good a situation or action is. |
| Transformer layer | The repeated building block of these networks: an attention step (each token looks at other tokens) followed by a small feed-forward network. |
| Token | One position in a transformer's input sequence: a word piece, an image patch summary, a robot-state vector, and so on. |
| Width | The length of the vector that represents each token inside a network. |
| Attention, query, key, value | In attention, each token produces a query, a key and a value. A token's query is compared with other tokens' keys to decide how much of each of their values it takes in. |
| KV, KV cache | The keys and values of a layer, stored so that later tokens (or another network) can read them without recomputing them. |
| Attention mask | A table that says which tokens may look at which others. |
| Causal | A causal block lets each token see only the tokens before it, as when writing text left to right. A bidirectional block lets every token in it see every other. |
| RoPE | Rotary position embedding: the way these networks tell tokens where they sit in the sequence. Each token gets a position number. |
| Flow matching | A way of training a network to generate samples (here, action sequences) by learning to turn random noise into data step by step. Explained in stage 1. |
| Euler step | One small step of the simple numerical method used to follow the learned noise-to-data path. |
| Chunk | The block of future actions that the model predicts at once: 8 actions here. |
| Re-plan | The moment the model is called again. Here the robot carries out 4 of the 8 predicted actions, then the model predicts a new chunk. |
| End-effector | The gripper at the end of the arm. Actions are changes in its position and rotation. |
| KI | Knowledge Insulation ([paper](https://arxiv.org/abs/2505.23705)): the hands read the brain's keys and values, but their training signal is blocked from flowing back into the brain. The brain learns about actions only through a separate output that predicts coarse action tokens. |
| Stop-gradient, detach | The operation that blocks a training signal (a gradient) at a point in the network. In PyTorch it is `.detach()`. |
| FAST | An action tokenizer ([paper](https://arxiv.org/abs/2501.09747)) that compresses an action chunk into a short sequence of discrete, text-like symbols. These are the "coarse action tokens". |
| CE | Cross-entropy, the usual loss for predicting discrete tokens. |
| MSE | Mean squared error. |
| Logits | The raw scores a network outputs for each possible token before they are turned into probabilities. |
| VAE, latent | A variational autoencoder compresses an image into a smaller grid of numbers, the latent, and can decode it back. We use the frozen Wan 2.1 video VAE only as a compressor. |
| Parent, twin | The parent is the one model trained in stage 2. In each later stage, two fine-tunes start from the same parent: one adds the idea, the other (its twin) is identical except that it leaves the idea out. |
| Fine-tune | A further, shorter round of training that starts from an already trained model. |
| Frozen | A frozen part keeps its weights fixed; it still runs, but does not learn. |
| Learning rate (lr) | How large each training update is. |
| AdamW | The standard optimiser used here. β are its two averaging constants; weight decay shrinks weights a little each step. |
| Warm-up | A period at the start of training in which the learning rate rises linearly from zero. |
| Batch, gradient accumulation | The batch is the number of samples used for one update. With gradient accumulation, several smaller "micro-batches" are processed one after another and their updates summed, so that a small card can reach a large batch. |
| bf16, fp16, fp32 | Number formats of 16, 16 and 32 bits. bf16 is safer for training than fp16 but is not supported by the 11 GB cards we expect to use. |
| q01 / q99 normalisation | Scaling each number so that its 1st percentile maps to −1 and its 99th percentile to +1, then clipping. |
| SigLIP, SigLIP2 | Families of image encoders trained by matching pictures with captions. The eyes inside SmolVLM2 are a SigLIP model. |
| ViT | Vision transformer: an image encoder that cuts the image into square patches and treats each patch as a token. |
| Pixel shuffle, connector | SmolVLM2 shrinks the image encoder's 1,024 patch tokens to 64 by folding each 4 × 4 group of neighbours into one longer vector (pixel shuffle), then maps that vector to the LM's width with one linear layer (the connector). |
| SimplerEnv, ManiSkill | SimplerEnv is the standard simulator test for models trained on the Bridge dataset. The original version runs on the ManiSkill 2 engine; a faster copy of the same robot exists in ManiSkill 3.0.1. |
| Standard tasks | The four SimplerEnv tasks for the Bridge robot: spoon on towel, carrot on plate, green block on yellow block, eggplant into basket. |
| Main comparison set | The 576 fixed starting states on the ManiSkill 3 copy on which every pair of twins is compared [dec]. |
| Practice tasks, dev split | Simulator tasks kept apart from the test tasks. Rollouts for training come only from practice tasks. The dev split is a set of practice layouts used for tuning choices. |
| MC, TD | Monte Carlo value targets (the actual sum of future rewards in a recorded episode) and temporal-difference targets (one step of reward plus the model's own estimate of what follows). |
| Advantage | How much better an action turned out than the judge expected for that situation. |
| Rank | An action's advantage expressed as a percentile among comparable actions, between 0 and 1. |
| Two-hot | A way of writing a number as a probability over fixed bins: the weight is split between the two nearest bins. |
| AUROC | Area under the receiver-operating-characteristic curve: the chance that a randomly chosen success gets a higher score than a randomly chosen failure. 0.5 is chance. |
| Probe | A small model trained on frozen features to test what information those features contain. |
| Teacher forcing | Training a text model by feeding it the true previous tokens and asking for the next one. |
| Greedy decoding | Writing text at test time by always taking the most likely next token. |

### 0.3 Flow-matching convention

The whole project uses the convention of the reference code (`FlowConvention.NOISE_AT_ONE` in LeRobot) [src: LeRobot code]:
- τ = 1 is pure noise and τ = 0 is data.
- The noisy sample is x_τ = τ·ε + (1 − τ)·x, where x is the true action chunk and ε is random noise drawn from a standard normal distribution.
- The network predicts a velocity, and its training target is u = ε − x.
- At run time, start from pure noise at τ = 1 and take K Euler steps of size −1/K down to τ = 0.

The open-pi-zero code uses the opposite convention (τ = 0 is noise) [src: open-pi-zero code]. Any code copied from it must have τ flipped.

---

## 1. The whole model at the end of stage 5

### 1.1 Block diagram

The diagram shows every part that exists by the end of stage 5. Parts marked "training only" are not used when the robot runs.

```mermaid
flowchart LR
  subgraph IN["Inputs at time t"]
    IMG["Camera image_0, 256 px,<br/>resized to 512 px"]
    PR["Prompt: Task + instruction"]
    ST["Robot state, 7 numbers,<br/>q01/q99 normalised"]
  end

  subgraph BRAIN["Brain: SmolVLM2-500M, first 16 LM layers, about 352M"]
    EYES["Eyes: SigLIP-B/16-512, 86M<br/>+ pixel-shuffle connector: 64 tokens"]
    LM["LM layers 1-16, width 960"]
    HEAD["LM output head (separate, not tied)<br/>writes the subtask text"]
    FASTH["FAST head, 1,025 classes<br/>coarse action tokens, training only"]
  end

  CACHE[("Per-layer keys and values of the brain.<br/>Each reader gets its own fresh copy,<br/>detached under KI")]

  subgraph HANDS["Hands: action expert, about 100M, 16 layers, width 720"]
    ACT["8 noisy action tokens<br/>+ state input + q and source tag"]
    VID["128 noisy video tokens:<br/>Wan 2.1 latents of t+5 and t+10<br/>training only, stage 3"]
  end

  subgraph JUDGE["Judge, version 1, about 4M, training only"]
    VAL["Small head on stored brain features<br/>image, prompt, state only"]
  end

  IMG --> EYES --> LM
  PR --> LM
  ST --> LM
  LM --> HEAD
  LM --> FASTH
  LM --> CACHE
  CACHE --> ACT
  CACHE --> VID
  ACT -. "video reads actions; actions never read video" .-> VID
  LM -. "stored features of the parent brain" .-> VAL
  VAL -- "rank gives q and weight w, training only" --> ACT
  ACT --> OUT["Velocity for 8 x 7 actions;<br/>10 Euler steps; execute 4"]
```

### 1.2 Parameter budget

The counts below are our arithmetic from the model configuration files [est], except where marked. They correct the earlier draft in three places, all found by reading the SmolVLM2-500M checkpoint [src: SmolVLM2-500M-Video-Instruct `config.json` and weight file]:
- the eyes are 86.4M, not 93M (the larger figure included a pooling head that SmolVLM2 drops);
- the vocabulary is 49,280 tokens, not 49,152;
- the output head is **separate**, not tied to the input embedding (`tie_word_embeddings: false`), so it adds its own 47.3M.

| Part | Shape | Parameters | Trains in | Source |
|---|---|---|---|---|
| Eyes: SigLIP-B/16-512 | 12 layers, width 768, 1,024 patches at 512 px | 86.4M | stage 2 only (lr 1e-5); frozen in every later stage and in the 11 GB fallback | [src: checkpoint] |
| Connector | pixel shuffle ×4, Linear(12,288 → 960) | 11.8M | as the eyes | [src: checkpoint] |
| Word embedding | 49,280 × 960 | 47.3M | never (frozen) [ours] | [src: checkpoint] |
| LM layers 1–16 | width 960, 15 query heads and 5 key-value heads of size 64, feed-forward 2,560; about 9.83M per layer | 157.3M | stages 2 and 4 | [src: checkpoint; 16 layers from SmolVLA code] |
| Final norm | 960 | < 0.01M | stages 2 and 4 | [src: checkpoint] |
| LM output head (separate) | Linear(960 → 49,280) | 47.3M | stages 2 and 4 | [src: checkpoint] |
| State projection into the brain | Linear(32 → 960); the 7 state numbers are padded with zeros to 32, as in the reference code | 0.03M | stages 2 and 4 | [src: SmolVLA code] |
| FAST input embedding and FAST head | Embedding(1,025, 960) and Linear(960 → 1,025) | 2.0M | stages 2 (KI parent only) and 4 | [ours] |
| **Brain subtotal** | | **about 352M** | | [est] |
| Hands: 16 expert layers | width 720, feed-forward 2,048, 15 query and 5 key-value heads of size 64; even layers self-attention, odd layers cross-attention | 98.2M | stages 2, 3, 4, 5 | [src: SmolVLA code, `expert_width_multiplier=0.75`] |
| Action input and output, time network | Linear(32 → 720), Linear(720 → 32), MLP(1,440 → 720 → 720) | 1.6M | stages 2–5 | [src: SmolVLA code] |
| State input into the hands | Linear(32 → 720), added to every action token | 0.02M | stages 2–5 | [ours] |
| **Hands subtotal** | | **about 100M** | | [est] |
| Video input, output, time network and spatial embedding | Linear(256 → 720); RMSNorm + Linear(720 → 256), zero-initialised; MLP(1,440 → 720 → 720); 64 × 720 | 2.0M | stage 3 (training only) | [ours] |
| q and source-tag injection | MLP(3 → 256 → 720), last layer zero-initialised; Embedding(5, 720), zero-initialised | 0.19M | stage 5 | [ours] |
| Judge, version 1 | Linear(960 → 384), 2 transformer layers of width 384, Linear(384 → 201) | about 4M | stage 5 (training only) | [ours] |
| **Total at the end of stage 5** | | **about 458M** | | [est] |
| Of which used when the robot runs | brain + hands + q and tag | **about 452M** | | [est] |

A note on the decisions file. Its model table gives the brain as "about 310M" and the whole model as "about 517M". The 517M total is the count with the separate output head **and** the 65M version-2 judge (458M − 4M + 65M ≈ 519M). The 310M brain figure appears to leave out the separate output head; with it the brain is about 352M. These are arithmetic corrections, not changes of design.

Layers 17–32 of the language model are deleted, as in the reference code. If the text pilot (section 4.5) chooses 32 layers, the brain grows by 157.3M to about 509M and the hands read every second brain layer, which the reference code already supports.

### 1.3 The token sequence for one training sample

The table lists every segment that can appear in a training sample once all stages are built. Not every segment is present in every stage; the last column says when it is.

The "typical" counts for the prompt and the FAST tokens are estimates. The subtask counts were counted on the label files during planning.

| # | Segment | Lives in | Typical | Cap | Present in | Source |
|---|---|---|---|---|---|---|
| 1 | Image tokens (`image_0`, 512 px) | brain | 64 | 64 | stages 2–5 | [src: SmolVLM2 config, `image_seq_len` 64] |
| 2 | Prompt `Task: <instruction>\n` | brain | about 18 | 32 | stages 2–5 | typical [est]; cap [ours] |
| 3 | State token | brain | 1 | 1 | stages 2–5 | [dec] |
| 4 | `Subtask: <text>\n` | brain | about 9 (95th percentile 14) | 16 | stage 4 onward, present in half of training samples | counts from the label files; cap [ours] |
| 5 | FAST tokens, then an end token | brain | about 11–31 | 33 | whenever the brain trains: the KI parent in stage 2 and both stage-4 twins | typical [est]; cap [ours]; measure the 99th percentile after fitting |
| 6 | Action tokens (one noisy chunk of 8 × 7) | hands | 8 | 8 | stages 2–5 | [dec] |
| 7 | Video tokens (2 future latents × 64) | hands | 128 | 128 | stage 3 only | [dec] |

- The brain sequence is about 103 tokens in a typical stage-4 sample with a subtask and FAST tokens, and at most 146 [est].
- The hands' sequence is 8 tokens, or 136 in stage 3.
- The rank label q and the data-source tag are **added to the 8 action tokens** as vectors. They are not extra tokens (section 8.4 explains why).
- The version-1 judge is a separate small network. It reads stored brain features for the image, prompt and state only (section 8).

### 1.4 Attention: who sees whom

Rows are the tokens that look (queries); columns are the tokens being looked at (keys).
- ✓ means the row sees the whole column block.
- c means causal inside the block.
- ✓sg means the row sees the block through a **detached copy** of its keys and values: it receives their content but sends no training signal back. This is Knowledge Insulation. In the plain stage-2 twin these cells are plain ✓.
- ✗ means never visible.
- "—" means the two are in separate passes, so the question does not arise.

| query ↓ / key → | IMG | PROMPT | STATE | SUBTASK | FAST | ACT | VIDEO |
|---|---|---|---|---|---|---|---|
| IMG | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| PROMPT | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| STATE | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| SUBTASK | ✓ | ✓ | ✓ | c | ✗ | ✗ | ✗ |
| FAST | ✓ | ✓ | ✓ | ✓ | c | ✗ | ✗ |
| ACT (hands) | ✓sg | ✓sg | ✓sg | ✓sg | **✗** | ✓ | **✗** |
| VIDEO (hands) | ✓sg | ✓sg | ✓sg | ✓sg | ✗ | **✓** | ✓ |
| Judge (version 1) | stored features | stored features | stored features | **✗** | **✗** | — | — |

The bold cells are the rules that matter most. Each has a unit test (stages 2, 3 and 5):
1. Action tokens never see FAST tokens or video tokens. Both are absent when the robot runs, so if actions learned to rely on them the model would fail at test time.
2. Video tokens see the action tokens. This is the only route by which predicting video can shape the actions.
3. The judge sees neither the subtask text, the FAST tokens nor any action. FAST tokens encode the recorded actions directly, and the subtask labels were written by a labeller that saw the whole episode, so either would leak the answer into the judge.
4. No brain token ever sees a hands token.

How the brain's mask is built [src: SmolVLA code, `att_masks` and `make_att_2d_masks`]:
- Image and prompt form one bidirectional block. The state token starts a new block that sees them, but they cannot see it.
- From the subtask onward the brain is causal.

How the hands attend [src: SmolVLA code, `smolvlm_with_expert.py`]:
- The hands have 16 layers, one paired with each brain layer.
- In **self-attention layers** (even index: 0, 2, …) the hands' queries look at the paired brain layer's keys and values and at the hands' own tokens, in one attention under the mask above.
- In **cross-attention layers** (odd index) the hands' queries look only at the brain's keys and values, after passing them through the hands' own key and value projections (Linear 320 → 320). Hands tokens do not see each other in these layers.

**Position numbers:**
- **Brain:** position = (number of non-padding tokens up to and including this one) − 1, as in the reference code.
- **Hands, self-attention layers:** let P be the number of non-padding brain tokens the hands read (image, prompt, state, and the subtask if present; never FAST). Action k (k = 0 … 7) gets position P + k, as the reference code's rule gives. The video latent for frame t+5 gets position P + 5 and the one for t+10 gets P + 10, so actions and video share one time axis [ours]. All 64 tokens of one latent share that position and are told apart by a learned 8 × 8 spatial embedding.
- **Hands, cross-attention layers:** query positions restart at 0, as in the reference code (action k at k, video at 5 or 10).
- Positions never depend on whether FAST or video tokens are present. They do depend on whether a subtask is present, which is intended: at run time the subtask is written first and the actions follow it.

---

## 2. Pieces shared by all stages

### 2.1 Data

The data choices are fixed in [decisions.md](decisions.md), section 2. In short:
- **Dataset:** BridgeData V2 in the LeRobot-format copy `IPEC-COMMUNITY/bridge_orig_lerobot`: 53,192 episodes, 1,893,026 frames, 5 frames per second [dec]. It is stored in LeRobot dataset format v2.0, which current LeRobot releases cannot read, so this project needs its own loader [src: LeRobot code].
- **Camera:** only the fixed over-the-shoulder camera `image_0`, stored at 256 × 256 [dec].
- **Frames** are decoded once and stored as JPEG at quality 90 [dec], with a check that the average peak signal-to-noise ratio against the decoded original is at least 38 dB [ours]. Quality goes up to 95 only if the check fails.
- **Episodes for stages 1 to 4:** only those with a written instruction, about 1.31 million frames [dec].
- **Validation:** 4% of episodes, plus three whole scenes held out for probes [dec].
- **Statistics** for normalisation and the FAST tokenizer are fitted on the training split only [ours].
- **Aspect ratio:** Bridge was recorded at 640 × 480 and stored at 256 × 256. On day 1, check whether it was squashed or centre-cropped, and process simulator frames the same way [ours]. A wrong guess distorts every test image.

### 2.2 Images

- **Brain (stages 2–5):** take the 256 × 256 frame, resize it to 512 × 512 with **bilinear** interpolation, and scale pixel values to [−1, 1] [dec for 512 px; bilinear is ours, chosen to match the reference code's `resize_with_pad`]. SigLIP-B/16 at 512 px sees 32 × 32 = 1,024 patches, and the ×4 pixel shuffle turns them into **64 tokens** [src: SmolVLM2 config].
- **Why not 384 px:** 384 px gives 24 × 24 = 576 patches, which the fixed connector turns into only 36 tokens [est: arithmetic, not run]. Getting 64 tokens at 384 px would need a new connector and throw away the pretrained one. 384 px is a speed fallback only.
- **Stage 1 and stage 6:** native 256 × 256, no resize.
- **One function** does the resize in the training loader and in the simulator client [dec].

### 2.3 Robot state and actions

- **State:** 7 numbers: x, y, z, roll, pitch, yaw, gripper. The dataset's 8-number state has an unused padding entry, which is dropped [src: open-pi-zero Bridge config, `proprio_dim: 7`]. The first 6 are q01/q99-normalised to [−1, 1] and clipped. In the brain the state is padded to 32 with zeros, as the reference code expects [src: SmolVLA code].
- **Actions:** 7 numbers per step: change in x, y, z, change in roll, pitch, yaw, and the gripper [dec]. The 6 motion numbers are q01/q99-normalised to [−1, 1] and clipped. The gripper stays 0 or 1, with 1 meaning open [src: open-pi-zero].
- **Chunk:** predict 8 actions (1.6 seconds), execute 4, then predict again (every 0.8 seconds) [dec].
- **Episode ends:** if an episode ends before step t+7, the chunk is padded with the last action and the padded steps are left out of the loss, as the reference code does with `actions_is_pad` [src: SmolVLA code].
- **Loss on padding dimensions:** the network works with 32 action numbers (reference-code layout) but the loss covers only the 7 real ones [ours].

### 2.4 Time sampling for flow matching

τ is drawn as 0.999 · Beta(1.5, 1) + 0.001, which favours the noisy end (mean about 0.6) [src: KI paper; π1 reuses this π0 schedule according to its report]. At run time, 10 Euler steps [dec].

### 2.5 Twins and branches

All stages after stage 2 are run as **twins** [dec]: two fine-tunes that start from the same checkpoint and differ only in the idea being tested. Twins share:
- the starting weights;
- the data order (one sampler seed);
- the flow-matching noise and the τ values for the actions (one dedicated random-number generator, so that adding a video branch or a text field does not shift the action noise);
- the number of steps, batch size and learning-rate schedule;
- the code path, except for the switched-off idea.

Any new module is created in **both** twins from its own random-number generator, even in the twin that does not use it, so that creating it does not shift any other random stream [ours].

**Branch fine-tune defaults** for stages 3–5 and 7 [ours]: a fresh AdamW optimiser (β = 0.9, 0.95; weight decay 0; gradient clipping at norm 1.0), a 200-step linear warm-up, then a constant learning rate. The hands train at 1e-4, the same rate the parent ended at, because the parent's schedule is constant after warm-up.

**The honest limit:** a twin pair answers "does adding this idea as a short fine-tune of a trained parent change the model?". π1 trained everything together from the start, which is a different question. An idea added late may matter less, because the parent's internal representation is already formed [est]. A null result here is therefore weaker evidence against an idea than a null result from training with it from the start.

### 2.6 Model forms and hardware

Hardware is described by memory size only: "an 11 GB card" or "a 48 GB card". All throughputs below are estimates [est].

| Form | What it is | What trains | Card |
|---|---|---|---|
| Tiny | The stage-1 policy, about 36M | everything except frozen normalisation statistics in the image encoder | 11 GB, fp16 with loss scaling |
| Parent | Brain (16 LM layers) + hands | everything except the word embedding; the eyes at a lower learning rate | 48 GB, bf16 |
| Parent-11 (fallback) | As Parent, with eyes and connector frozen and run forward in fp16 | LM layers, final norm, output head, FAST parts, hands, in fp32 | 11 GB |
| Branch-E | Parent with the whole brain frozen | hands and the stage's new modules | 11 GB |
| Branch-L | Parent with eyes, connector and word embedding frozen | LM layers 1–16, final norm, output head, FAST parts, hands | 11 GB |

**Memory estimate for the 11 GB forms [est]:** the trainable part of Parent-11 or Branch-L is about 157M (LM layers) + 47M (output head) + 2M (FAST) + 100M (hands) ≈ 306M parameters. Weights, gradients and AdamW state in fp32 take about 16 bytes per parameter, so about 4.9 GB. The frozen eyes in fp16 take about 0.2 GB. Activations at micro-batches of 16–32 with about 110 tokens should fit in the remainder, using gradient accumulation to reach the full batch. An 8-bit optimiser is the backup. Whether this really fits is one of the first measurements [dec, section 6].

**The cost of the 11 GB fallback:** freezing the image encoder is the most damaging of these savings. VLM4VLA ([paper](https://arxiv.org/abs/2601.03309)) reports large relative losses in success when the encoder is frozen. A parent trained on 11 GB cards may score far lower than one trained on a 48 GB card. Branches freeze the eyes in both twins, so their comparisons stay fair.

---

## 3. Stage 1: flow matching, from a toy to a tiny policy

### 3.1 What is added

Two things, both without a language model:
1. **A two-dimensional toy.** A path must go around an obstacle, and half the training examples go left and half go right. A flow-matching model and a plain regression model (trained with MSE) are trained on the same data. The regression model predicts the average path, which goes straight into the obstacle. The flow model produces paths that go one way or the other. This is the reason flow matching is used for actions: real demonstrations often contain several valid ways to do the same thing.
2. **A tiny policy (about 36M parameters) trained on Bridge.** It exercises the data pipeline, normalisation, flow matching, chunking and the simulator client. Its layout is chosen so that the flow-matching code carries over unchanged to stage 2 [ours].

The tiny policy gets a **frozen, precomputed text embedding** of the instruction [ours]. Without any instruction signal it could not tell tasks apart in the shared Bridge scenes. The embedding comes from the text tower of SigLIP2-B/16-256, computed once for each of the 19,974 unique instructions [src: dataset metadata for the count] and cached. No language model runs during training.

### 3.2 Inputs and outputs

**Toy** [ours]: condition = start point [B, 2]; target = 8 waypoints [B, 8, 2]; a 3-layer MLP of width 256 for each model; minutes on a laptop processor [est].

**Tiny policy:**

| Tensor | Shape |
|---|---|
| image | [B, 3, 256, 256], ImageNet-normalised |
| text embedding | [B, 768], frozen, cached |
| state | [B, 7] |
| noisy actions x_τ | [B, 8, 7] |
| τ | [B] |
| output velocity | [B, 8, 7] |

### 3.3 Layers [ours unless marked]

- **Image encoder:** ResNet-18 with ImageNet weights and its batch-normalisation statistics frozen. Its last feature map [B, 512, 8, 8] gives 64 tokens, then Linear(512 → 512) plus a learned 8 × 8 position embedding.
- **Conditioning tokens:** text Linear(768 → 512), one token; state Linear(7 → 512), one token.
- **Action tokens:** Linear(7 → 512), joined with a sinusoidal embedding of τ (size 512, periods from 0.004 to 4.0 [src: SmolVLA code]), then MLP(1,024 → 512 → 512). This is the same code as the reference code's `embed_suffix`.
- **Transformer:** 8 layers, width 512, 8 heads, feed-forward 2,048, normalisation before each block, over 66 + 8 = 74 tokens. The 66 conditioning tokens form one bidirectional block that cannot see the actions; the actions see everything and each other.
- **Output:** RMSNorm + Linear(512 → 7).
- **Size:** about 11M (ResNet-18) + about 25M (transformer) ≈ 36M [est].

### 3.4 Loss

L = mean over valid (k, d) of (v_θ(x_τ, τ, observation)[k, d] − (ε − x)[k, d])², weight 1. Here k runs over the 8 chunk steps, d over the 7 action numbers, and v_θ is the network's predicted velocity.

### 3.5 What trains, and how

- Everything trains, except the ResNet's normalisation statistics.
- Learning rate 1e-4 for the transformer and heads, 1e-5 for the ResNet [ours]; 500-step warm-up then constant [ours].
- AdamW (0.9, 0.95), weight decay 0, clipping 1.0 [copied: SimVLA's Bridge recipe, [paper](https://arxiv.org/abs/2602.18224)].
- **5,000 steps × batch 256** [dec]. fp16 with loss scaling on an 11 GB card.

### 3.6 What it is compared against

Stage 1 has no twin. The toy compares flow matching with plain regression. The tiny policy is compared with two simple baselines on held-out data: "always predict the average action" and "repeat the last true action".

### 3.7 Run time

10 Euler steps from noise, de-normalise, send the first 4 actions.

### 3.8 Wiring checks that must pass

1. **Overfit one batch** of 32 samples: the flow loss falls by at least 95% from its starting value [ours]. (An absolute threshold would be too strict, because the target magnifies small errors at small τ.)
2. **Normalisation round trip:** de-normalise(normalise(a)) = a to within 1e-6, and the gripper means 1 = open in both the dataset and the simulator client.
3. **Time-sampler histogram** matches 0.999 · Beta(1.5, 1) + 0.001, with mean about 0.6.
4. **Pass mark [dec]:** on held-out data, the error of the sampled chunk beats "always predict the average action". It should also beat "repeat the last action" [ours].
5. **Input-use tests:** on validation data, zeroing the image raises the loss by more than 20% [ours], and swapping in another task's text embedding raises it.
6. **Client replay:** feed a training episode's frames through the simulator-client code path, without the simulator, and check that the actions match offline inference bit for bit.
7. **Harness smoke test:** run the four standard tasks once in the original SimplerEnv. There is **no simulator pass mark** [dec]: a policy this small is expected to score near zero. A frozen-feature probe trained on real Bridge data scored 0.0% on all four tasks in a published audit ([paper](https://arxiv.org/abs/2606.04233)).

### 3.9 Later, if wanted

- **A uniform-time twin:** the same tiny policy with τ drawn uniformly. It is not in the plan because both twins are expected to score about zero in the simulator, and offline losses under different τ distributions cannot be compared. The published comparison on a larger model already shows the effect (open-pi-zero: 68.4% average with Beta against 55.7% with uniform [src: open-pi-zero README]).

---

## 4. Before stage 2: three traps in the reference code, and the text pilot

The reference code (LeRobot's SmolVLA) is designed for a different use: it is usually loaded from a finished SmolVLA checkpoint, it never writes text, and it reads its cache once. Three of its behaviours are traps for this project, plus one default about starting weights. None is a bug in SmolVLA. Each has a test that must pass before any long run.

### 4.1 Starting weights (a default, not a trap)

**What the code does.** `configuration_smolvla.py` sets `load_vlm_weights = False`. With that setting the model builds SmolVLM2 from its configuration with **random** weights [src: SmolVLA code].

**What we do.** Load the SmolVLM2-500M weights explicitly [dec].

**Test.** At step 0, assert that the first LM layer's and the last kept LM layer's weights, and the eyes' first layer, equal the Hugging Face checkpoint's.

### 4.2 Trap 1: an embedding scale factor the language model never saw

**What the code does.** Before the language model, SmolVLA multiplies every image embedding and every text embedding by √960 ≈ 31 (`embed_prefix`) [src: SmolVLA code]. This convention comes from the Gemma models used by π0. SmolLM2, the language model inside SmolVLM2, does not scale its embeddings.

**Why it matters.** Every LM layer adds its output to a running sum (the residual stream). If the input to that sum is 31 times larger than in pre-training, each layer's contribution is relatively 31 times smaller, so the pretrained language ability is largely bypassed. SmolVLA never writes text, so this never showed. Our brain must write subtask text (stage 4) and, under KI, learns actions only through FAST tokens, so it matters here. How much harm it does is not known [est].

**What we do.** Set the multiplier to 1 in every training run and at test time, including for tokens generated during decoding [ours, following the technical review]. The scale stays on only for the refactor-equivalence test (stage 2, check 3), which compares our code with unmodified SmolVLA.

**Test.** At step 0, compute the next-token loss on 1,000 Bridge instructions with their images in two ways: with the native SmolVLM2 forward pass from the transformers library, and with our brain wrapper set to keep all 32 layers for this test, multiplier 1. They must agree to within 1e-3 relative. Also record our brain's loss with the multiplier at √960, to show the size of the trap.

### 4.3 Trap 2: a frozen last layer, final norm and output head

**What the code does.** When the language model is not fully frozen, SmolVLA still freezes the last kept LM layer, the final norm (`text_model.norm`) and `lm_head`, to avoid "unused parameter" errors in distributed training. It raises an error if a pattern matches nothing [src: SmolVLA code, `set_requires_grad`].

**Why it matters.** To write text and FAST tokens, all three must train. Unfreezing only the head is not enough.

**What we do.** In every run where the brain trains (stage 2 and stage 4, and the text pilot), layer 16 (index 15), the final norm, the output head and the FAST parts are trainable at the LM learning rate.

**Test.** After building the optimiser, assert that each of these parameters has `requires_grad = True` and sits in a group with a learning rate above zero. After 10 steps, assert that each has changed. In stages 3 and 5, assert the opposite: every brain parameter is bit-identical to the parent's at the end of training.

### 4.4 Trap 3: a cache that is changed in place

**What the code does.** In self-attention layers, `past_key_values.update` appends the hands' keys and values to the cache, and `denoise_step` crops them off again afterwards [src: SmolVLA code].

**Why it matters.** This design has several readers of the brain's cache: the hands' training pass (actions and video together), the subtask decoder at run time, and each of the 10 Euler steps. If two readers share one cache object, the second sees what the first appended.

**What we do.** Every reader gets its **own fresh cache**, built from views of the brain's per-layer key and value tensors, truncated to the first P positions (so FAST columns are never in it) and detached under KI [ours, following the technical review]. Views share memory, so this is cheap.

**Tests.**
1. The cache length equals P before and after every reader.
2. A reader's output is bit-identical whether or not another reader ran first.
3. At run time, inserting one dummy hands pass before the 10 Euler steps leaves the actions bit-identical.

### 4.5 The text pilot: 16 layers or 32, and the brain's learning rate

**Why.** The draft fixed 16 LM layers and made 32 a fallback to be triggered during stage 2. Changing depth after stage 2 would invalidate the parent for every later comparison, so the choice is made first [dec: "a short text-only pilot decides"].

**What it is** [ours, following the technical review]: the brain alone, no hands, eyes frozen, multiplier 1, trained for 2,000 steps at batch 64 on two targets: FAST tokens and subtask text (teacher-forced CE). Four runs: 16 or 32 layers × LM learning rate 1e-5 or 5e-5. One 11 GB card; a few hours in total [est].

**Decision rule** [ours]: keep 16 layers unless 32 layers beats it by at least 5 points of validation subtask exact match, or the 16-layer FAST next-token accuracy is not clearly above the "most common token" baseline. Pick the learning rate with the better validation exact match; on a tie, 1e-5. Both choices are written into the configuration before stage 2 and never changed afterwards.

**Why the learning rate is in question.** The usual 0.1× backbone multiplier was copied from SimVLA, where the backbone also receives the action loss. Under KI the brain learns only from CE losses, so a low rate may starve it.

**Cost of 32 layers:** about +25% compute per step, because the 1,024-patch image encoder dominates [est].

---

## 5. Stage 2: the parent, with Knowledge Insulation, next to a plain twin

### 5.1 What is added

The brain (SmolVLM2-500M, first 16 LM layers) and the hands (a flow-matching action expert in the SmolVLA layout) [dec]. Two models are trained:
- **The KI parent:** the hands read detached brain keys and values, and the brain learns about actions through FAST tokens and a separate FAST head. This is the parent for every later stage.
- **The plain twin:** the hands' training signal flows into the brain, and there are no FAST tokens.

### 5.2 Inputs and outputs

| Tensor | Shape |
|---|---|
| pixel values | [B, 3, 512, 512] |
| prompt token ids | [B, L ≤ 32] |
| state | [B, 32] (7 real numbers, zero-padded) |
| noisy actions | [B, 8, 32] (7 real) |
| action padding mask | [B, 8] |
| FAST token ids (KI parent only) | [B, ≤ 33] (up to 32 codes, then the end token) |
| hands output → action output layer | velocity [B, 8, 32]; the loss uses [:, :, :7] |
| FAST logits (KI parent only) | [B, n_FAST, 1,025] |

### 5.3 How the hands attach

- The brain keeps LM layers 1–16 (`num_vlm_layers = 16`) [src: SmolVLA code]; the hands have 16 layers, one per brain layer. Self-attention and cross-attention layers alternate as described in section 1.4.
- **Two passes** [ours]. Pass 1 runs the brain over image, prompt, state (and FAST tokens in the KI parent), keeping each layer's keys and values after the position rotation. Pass 2 runs the hands, which read a fresh copy of those keys and values truncated to the first P positions: detached in the KI parent, not detached in the plain twin. Because no brain token ever sees a hands token, this gives the same values as the reference code's single joint pass; it only changes where the training signal stops. The reference code already uses this two-pass pattern at run time (`sample_actions`).
- **Action tokens are bidirectional** among themselves (mask `[1] + [0] × 7`) [copied: π0 and open-pi-zero]. The reference code makes them causal (`[1] × chunk_size`).
- **State input into the hands** [ours, following the technical review]. Under KI the brain's state token is trained only through CE losses, so the state might never usefully reach the actions. Linear(32 → 720)(state) is therefore added to each of the 8 action tokens after the action-time network. Both twins have it.
- **FAST parts** [ours, following the technical review]: a FAST input embedding with 1,025 rows (1,024 codes plus an end token) feeds FAST tokens into the brain, and a separate FAST head Linear(960 → 1,025) reads the brain's hidden state wherever the next target is a FAST token. This avoids enlarging the 49,280-word vocabulary and its separate output head. No delimiter tokens are needed. Text keeps the normal output head.
- **FAST tokenizer:** fitted on normalised 8 × 7 chunks from the training split, with a vocabulary of 1,024 [copied: miniVLA on Bridge, [paper](https://arxiv.org/abs/2608.10484)], starting from the public `physical-intelligence/fast` tokenizer. Chunks longer than 32 codes are dropped from the FAST loss and their share is logged; it should be under 0.5% [ours].
- **Reference for KI:** LeRobot ships a Knowledge Insulation implementation, `policies/fineart_vla` (FineART-VLA, built on π0.5 with a PaliGemma backbone). It detaches the VLM keys and values for the action queries' gradients, uses FlexAttention block masks with one mask per query group, and adds FAST and subtask-text CE on the VLM [src: LeRobot code]. We do not use it directly, because it is built for a different backbone, but our mask, detach and gradient tests are checked against it [dec]. Note one difference: its default flow-loss weight is 10, while the KI paper says α = 1 is enough; we use 1.

### 5.4 Losses

- **Plain twin:** L = L_flow (the masked MSE of section 3.4, over 8 × 7).
- **KI parent:** L = CE_FAST + α · L_flow, with **α = 1** [src: KI paper, "we can simply set α = 1"]. CE_FAST is next-token cross-entropy over the FAST codes and the end token, averaged over tokens.

### 5.5 What trains, and how

| Part | Learning rate | Source |
|---|---|---|
| Hands, action input and output, time network, state inputs, FAST parts | 1e-4 | [ours, close to SimVLA's recipe] |
| LM layers 1–16, final norm, output head | 1e-5 or 5e-5, chosen by the text pilot | [ours] |
| Eyes and connector | 1e-5 | [ours; SimVLA used a 0.05× multiplier on Bridge] |
| Word embedding | frozen | [ours] |

- The brain is frozen for the first 1,000 steps [copied: SimVLA code, `FREEZE_STEPS = 1000`]. Those 1,000 steps are **shared**: one run, flow loss only, no FAST, from which both twins branch. During them KI and plain behave identically, because nothing reaches the frozen brain either way.
- Warm-up: 2,000 steps, linear, then constant [copied: SimVLA code]. A constant rate means the parent can later be continued to 20,000 steps with nothing wasted.
- AdamW (0.9, 0.95), weight decay 0, clipping 1.0 [copied: SimVLA].
- **5,000 steps × batch 256 for each twin**, counted from step 0 (so 1,000 shared + 4,000 each), continuable to 20,000 [dec]. Batch 256 is reached by gradient accumulation.
- One 48 GB card in bf16 [dec]; Parent-11 on an 11 GB card if no large card is available.
- Cost: about 20–31 hours on a 48 GB card for both twins, or 22–66 hours on 11 GB cards for the fallback [est].

### 5.6 The twin and what is shared

The two twins share the 1,000-step warm-up checkpoint, the data order, the action noise and τ values, the schedule, the state input into the hands, and all code except two switches: whether the hands' copy of the brain's keys and values is detached, and whether the FAST loss is on.

What the comparison can show: whether, at 5,000 steps and one seed, KI changes simulator success, and whether it protects the brain's language ability. The second part is made visible by measuring the brain's next-token loss on 1,000 Bridge instructions and on a small set of generic image captions, before training and after 5,000 steps, for both twins. If KI works as claimed, the KI brain forgets less.

### 5.7 Run time

1. One brain pass over image, prompt and state (64 + about 18 + 1 tokens).
2. 10 Euler steps of the hands, each reading its own fresh copy of the cache.
3. Execute 4 actions.

FAST tokens are never generated at run time.

### 5.8 Wiring checks that must pass

1. **Starting weights and the three traps:** the tests of section 4.
2. **Text pilot decided** and the choice recorded in the configuration.
3. **Refactor equivalence.** With KI off, FAST off, the state input into the hands set to zero, and the embedding multiplier at √960, our two-pass model and unmodified SmolVLA (with our mask and normalisation edits applied to both, and the SmolVLM2 weights loaded in both) give the same loss on a fixed batch and seed, to within 1e-5.
4. **KI gradient test.** In the KI parent, a backward pass on L_flow alone leaves every brain parameter's gradient `None` or exactly 0, and a backward pass on CE_FAST alone leaves every hands parameter's gradient exactly 0. In the plain twin, L_flow alone gives non-zero gradients in the LM layers.
5. **Mask tests.** Change the FAST token ids at random: the hands' output is bit-identical. Change the noisy action input: the brain's FAST and text logits are bit-identical.
6. **FAST round trip.** decode(encode(chunk)) has a maximum normalised error below 0.02 on 10,000 validation chunks [ours]. Report the token count's median and 99th percentile.
7. **Agreement with `fineart_vla`.** Our attention mask for action queries matches its action-group mask in the configuration both support (actions cannot see FAST tokens; the brain's keys and values are detached for action queries).
8. **Offline.** Validation flow loss and the 10-step chunk error beat stage 1 on the same held-out episodes.
9. **Speed and memory pilot.** Measure samples per second and peak memory over 200 steps. If too slow, fall back in this order: freeze the eyes (Parent-11); 384 px input (36 tokens); SmolVLM2-256M.
10. **Gate for building on the parent [dec].** The parent must score clearly above zero on the standard tasks; we use an average of at least 15% as the working meaning of "clearly" [ours]. If it does not, it is trained for longer before anything is built on it, and how much longer is decided from validation loss and the practice dev split, never from test scores. Below about 15%, twins near zero cannot differ.

### 5.9 Later, if wanted

- **Continue the parent to 20,000 steps** and train two more parent seeds (the "minimum credible comparison" in decisions.md).
- **Partial-KI arms** (stop-gradient only, FAST only): not planned, because the KI paper already answers this.
- **The larger pair:** see stage 6, section 9.9.

---

## 6. Stage 3: predicting future video, next to a no-video twin

### 6.1 What is added

128 noisy video tokens appended to the hands' sequence. They are trained with flow matching to predict the Wan 2.1 VAE latents of frames t+5 and t+10 (1 and 2 seconds ahead) [dec]. Video tokens may look at action tokens; action tokens never look at video tokens [dec]. The video tokens are dropped at run time, so the only way video prediction can help is by changing the hands' weights and the action tokens' internal features during training.

### 6.2 The latent cache (once, before training)

- **VAE:** Wan 2.1 (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, subfolder `vae`, loaded with `AutoencoderKLWan`), frozen [src: Wan config: 16 latent channels, 8× spatial compression; a single frame stays one latent frame].
- **Encoding:** each `image_0` frame is encoded alone as a one-frame clip [1, 3, 1, 256, 256] scaled to [−1, 1]. Take the mean of the latent distribution and normalise each of the 16 channels with the VAE's published mean and standard deviation constants [copied: LeRobot's FastWAM policy].
- **Size:** one frame gives 16 × 32 × 32 numbers, 32,768 bytes in fp16 [src: arithmetic on the Wan config].
- **Subset:** about 300,000 frames, about 10 GB [dec], chosen by whole episode at random, stratified by task [ours]. Both twins train only on this subset.
- **Cost:** benchmark 1,000 frames first; the full subset is expected to take between under 1 and about 21 hours on 11 GB cards [est].

### 6.3 Inputs and outputs (added to the parent)

| Tensor | Shape |
|---|---|
| target latents x_v | [B, 2, 16, 32, 32] for t+5 and t+10, clamped to the last frame at episode end |
| after 4 × 4 patching | [B, 128, 256] (2 latents × 64 patches; 16 channels × 4 × 4 = 256 numbers per patch) |
| σ_v (video noise level) | [B], one per sample |
| video input | Linear(256 → 720) of the noisy patches, joined with a sinusoidal embedding of σ_v, then a video time network MLP(1,440 → 720 → 720), plus the learned 8 × 8 spatial embedding |
| video output | RMSNorm → Linear(720 → 256), zero-initialised, giving [B, 128, 256] |

The video time network is separate from the action time network [ours].

### 6.4 How it attaches

- Video tokens go after the 8 action tokens in the hands' sequence, with the positions of section 1.4.
- In self-attention layers, video tokens see the brain's detached keys and values (without FAST), the action tokens and each other. Action tokens cannot see them.
- In cross-attention layers, video tokens see only the brain.
- Video tokens see the **noisy** action tokens at the action's own τ [ours]. With τ mostly near the noisy end, video often sees heavily noised actions; check 5 measures whether it uses them.

### 6.5 Noise

- σ_v = 5u / (1 + 4u), with u uniform on (0, 1): a "shift of 5", which puts 83% of samples above σ = 0.5 [copied: LeRobot FastWAM code]. π1 says only that its video schedule is "heavily noise-skewed".
- σ_v is drawn from a **separate random-number generator**, so that the action noise is identical in both twins.
- z_σ = σ_v · ε + (1 − σ_v) · x_v, and the target velocity is ε − x_v.

### 6.6 Loss

- **Video twin:** L = L_flow + **0.1** · L_video [dec for 0.1; the published Bridge video papers use weights around 0.1, for example VLAFlow's 0.1 : 1 at fine-tuning, [paper](https://arxiv.org/abs/2607.01586)].
- **No-video twin:** L = L_flow.
- L_video is the mean squared error over all 2 × 16 × 32 × 32 numbers of a sample, computed on the 4 × 4 patches, with no weighting by noise level [ours].
- The weight is fixed at 0.1. There is no weight pilot: a 5,000-step policy compared on a small set cannot tell weights apart.
- Clamped targets at episode ends stay in the loss; log their share (about 14% for t+5 and 28% for t+10 [est from episode lengths]).
- The FAST loss is off in both twins, because the brain, including the FAST head, is frozen.

### 6.7 What trains, and how

- **Branch-E:** the whole brain is frozen. The hands, their action and time layers, the state input and the new video modules train at 1e-4 with the branch defaults (section 2.5).
- **4,000 steps × batch 128 for each twin** [dec], on an 11 GB card [dec].
- The Wan VAE is never loaded during training; only the cached latents are read.
- Cost: about 7–19 hours on 11 GB cards for both twins [est].

### 6.8 The twin and what is shared

Both twins start from the KI parent, train on the same 300,000-frame subset in the same order, with the same action noise, the same frozen brain and the same schedule. The video modules exist in both (created from their own generator); in the no-video twin they are unused. The only difference is the 0.1 · L_video term.

Compute is matched by steps, not by time: the video twin does more arithmetic per step (expected +15–30% [est]).

### 6.9 The extra arm, if a 48 GB card is free [dec]

Under KI the video loss cannot reach the brain. The two positive published results on Bridge used routes that this blocks: VLAFlow (+12 points on the Bridge robot in SimplerEnv) used future-latent prediction in pre-training, and FutureVLA (+9, [paper](https://arxiv.org/abs/2603.10712)) used an alignment loss into the VLM. So a null result for the video twin is the likely outcome [est], and on its own teaches little.

The decisions file therefore allows **one extra arm that lets the video training signal reach the brain**. We specify it as follows [ours]:
- **Open-video arm:** the same as the video twin, except that the LM layers (not the eyes) are trainable at the parent's LM learning rate, and the **video** queries read the brain's keys and values **without** detaching them. Action queries keep their detached copy, and the FAST loss stays off. So the only training signal that reaches the brain is the video loss.
- It is compared with the video twin, from which it differs in exactly one thing: whether the video signal reaches the brain. It is also reported against the no-video twin.
- It needs attention computed separately for the two query groups in each self-attention layer: video queries with the undetached keys and values, action queries with the detached ones. `fineart_vla` already splits attention by query group this way and is the reference.
- It needs a 48 GB card because the LM layers train.
- It is pre-registered: it runs if a 48 GB card is free, whatever the video twin's result.

The technical review proposed instead a 2 × 2 design (KI or plain × video or not) built on the plain stage-2 twin. That needs two extra arms where the decisions file allows one, so it is not used.

### 6.10 Run time

The video tokens are dropped. The code path is identical to the no-video twin's.

### 6.11 Wiring checks that must pass

1. **Weight zero equals the twin.** With the video weight set to 0, the run reproduces the no-video twin's action loss curve exactly over 500 steps, with deterministic kernels [dec]. The same test applies to the open-video arm.
2. **Invariance.** Appending random video tokens leaves the action velocities bit-identical.
3. **Brain unchanged.** Every brain parameter is bit-identical to the parent's at the end of both twins.
4. **VAE reconstruction.** Decode 200 cached latents and report the peak signal-to-noise ratio and structural similarity. Look at the gripper, spoon and carrot: if they are lost, the targets cannot carry what matters.
5. **Does the video branch use the actions?** Report L_video as a curve over buckets of the action noise τ. It must be lower when the actions are clean (small τ). A flat curve means the video branch ignores the actions and cannot shape them.
6. **Beats copying the current frame, in matching units.** For each σ bucket, turn the predicted velocity into an estimate of the clean latent, x̂ = z_σ − σ · v̂, and compare ‖x̂ − x_v‖² with ‖x_t − x_v‖², where x_t is the current frame's latent. (Comparing the raw velocity loss with a latent error would compare different units. Comparing full samples would also mislead, because a sharp sample has roughly twice the error of the average prediction even when correct.)
7. **Decode 16 predicted t+10 latents** at every evaluation, from x̂ at a fixed σ.
8. **Future-position probe.** A linear probe for the gripper position at t+5 and t+10, trained on the action tokens' final features, for both twins.
9. **Step-time overhead** measured.

### 6.12 Later, if wanted

- **Training with video from the start**, which is what π1 did and the question this stage cannot answer.
- A time-matched no-video twin (trained for the video twin's extra compute).
- The full latent cache (about 62 GB for every frame [est]) or the language-labelled frames only.
- A current-frame latent as an extra input to both twins; the video self-flow loss π1 mentions; other noise shifts (3, 10).

---

## 7. Stage 4: writing the next subtask, next to a no-text twin

### 7.1 What is added

One short text field, `Subtask: <text>\n`, between the state token and the FAST tokens. The brain is trained to write it with teacher-forced CE, and at run time it writes it before the actions [dec]. Example: `Subtask: grasp the spoon in the basket`.

### 7.2 Labels

- From `Embodied-CoT/steering_features_bridge`, joined to the dataset episodes as described in decisions.md section 2. Dataset frame j uses label step j + 1 [dec]. Lower-case, with the trailing full stop removed [ours].
- These labels have no stated licence and are used for research only [dec]. They are not committed to this repository.

### 7.3 Inputs and outputs

| Tensor | Shape |
|---|---|
| subtask token ids | [B, ≤ 16], targets shifted by one |
| subtask logits (output head) | [B, ≤ 16, 49,280] |
| everything else | as stage 2 |

### 7.4 How it attaches

- The subtask tokens are causal and see image, prompt and state.
- FAST tokens see the subtask.
- The hands read the subtask tokens' keys and values (detached), so the text conditions the actions through the cache, as in π1.
- **Dropout:** in training the field is present with probability 0.5 and absent otherwise, so the model also works without it [dec for "randomly dropped"; 0.5 is ours, after ECoT-Lite's reasoning dropout, [paper](https://arxiv.org/abs/2505.08243)]. When present, with probability 0.2 the label is replaced by the previous re-plan window's label (from frame t − 4), so that slightly stale text at run time is familiar [ours].
- Video is off in both twins. Latents exist only for the stage-3 subset, and this stage trains on all language-labelled frames [ours].

### 7.5 Loss

- **Text twin:** L = L_flow + CE_FAST + **0.8** · CE_text [copied: EgoLAP's text weight, [paper](https://arxiv.org/abs/2610.08726)]. CE_text is the mean over the subtask tokens that are present.
- **No-text twin:** L = L_flow + CE_FAST.

### 7.6 What trains, and how

- **Branch-L:** eyes, connector and word embedding frozen. LM layers 1–16, final norm, output head and FAST parts train at the LM learning rate chosen by the text pilot. The hands train at 1e-4. Branch defaults otherwise (section 2.5).
- **4,000 steps × batch 128 for each twin** [dec], on an 11 GB card.
- Cost: about 10–28 hours on 11 GB cards for both twins [est].

### 7.7 The twin and what is shared

Both twins start from the stage-3 **video** twin. They share the data (all language-labelled training frames), order, action noise, frozen parts, schedule, and the FAST loss. The only difference is the subtask field and its loss. Because both start from the video model, this stage measures "text, given video fine-tuning", not text alone.

### 7.8 Run time

1. At each re-plan (every 4 steps, every 0.8 seconds [dec]), write the subtask by greedy decoding using the brain's cache (at most 16 new tokens). Generated tokens use the same embedding path as training (multiplier 1) and the positions of section 1.4.
2. Run the 10 Euler steps of the hands on a fresh cache that includes the subtask.
3. Execute 4 actions.

The text twin is also tested with the subtask dropped at run time.

### 7.9 Wiring checks that must pass

1. **Label join** passes the strict rules in decisions.md section 2 before training.
2. **Text quality gate:** greedy subtask exact match on Bridge validation frames of at least 60% [ours]. Agreement with simulator events is reported as a diagnostic only, because nothing defines how a free-text subtask maps onto the simulator's task phases.
3. **No ground-truth text in offline action metrics.** Every offline action error for the text twin is computed with **decoded** subtasks, or with the field dropped. The labels came from a labeller that saw the whole episode, so action errors measured with true labels would flatter the model.
4. **Causality.** Changing the subtask tokens leaves the brain's outputs at image, prompt and state positions bit-identical; changing FAST tokens still leaves the hands' output bit-identical.
5. **Swap test.** Replace the decoded subtask with another episode's: the action chunk must change by more than its spread across different flow-noise draws. If it does not, the hands ignore the text.
6. **No-text run.** The text twin with the field dropped at run time should not fall far below the no-text twin; a large drop means the dropout did not work.
7. **Decoding speed** at one decode per re-plan fits the simulator loop.

What to expect: on a real Bridge robot with a 7B model, ECoT-Lite measured 60.4% with reasoning dropout and no text at test time, against 77.5% with full reasoning at test time. That is a different model size and a real robot, so it is a hint, not a prediction.

### 7.10 Later, if wanted

- **Motion text:** a second field such as `Motion: gripper open; move down 3 cm, close gripper`, computed by rule from the next 5 actions. Because it summarises the target actions, every offline metric would need decoded text, and the field would be dropped from the judge's view.
- A training-only `Why:` field (a rewritten rationale), which needs a language-model rewrite job, an extra mask rule and fixed positions for FAST tokens.
- Training with text from the start.

---

## 8. Stage 5: the judge and rank-conditioned actions

Stage 5 has three parts, run in order:
1. Collect simulator rollouts and check that the data can carry a signal.
2. Train the judge (version 1) and label every training frame with a rank.
3. Fine-tune a policy that is told each action's rank, next to a twin given shuffled ranks.

### 8.1 Data and the pre-spend check

- **Rollouts:** about 2,400 episodes on the 8 practice tasks only, from practice layouts numbered 1100 and up, never with test objects, 60 steps each [dec]. The collector reads the same task registry file as the evaluator [ours]. Half are collected with the stage-4 text twin and half with the parent, so the judge sees two skill levels [ours]. Collection is expected to take 1–3 hours [est].
- **Bridge:** the language-labelled training episodes, treated as successes [ours: Bridge has no failure labels].
- **Scripted Bridge episodes:** not used unless the judge needs more variety [dec].
- **Pre-spend check [dec]:** for each task, compute the spread of episode lengths (standard deviation divided by mean). If the median across tasks is below 0.1, speed differences among Bridge demonstrations are noise and Bridge carries almost no advantage signal [ours for 0.1]. A first count during planning put the median only just above this floor, so expect the Bridge signal to be weak and most of the signal to come from rollouts.

### 8.2 The judge, version 1

**What it is** [dec: "a small head on stored features"; design ours, following the technical review]. The parent's brain is frozen, so its features for a frame never change. Instead of a 65M network, version 1 stores those features once and fits a small head on them. This makes cross-fitting (below) take minutes rather than hours, and lets this work start as soon as the parent exists.

- **Features:** the output of the parent brain's last layer (after the final norm) at the prefix positions only: the 64 image tokens average-pooled 2 × 2 to 16, the mean over the prompt tokens, and the state token. That is 18 vectors of 960 numbers, about 35 KB per frame in fp16 [ours; size est].
- **Which frames:** every 4th Bridge training frame and every rollout frame, about 450,000 frames and about 16 GB [est]. If disk is short, every 8th Bridge frame (about 10 GB) [est]. The cache is temporary and is deleted after labelling.
- **Head:** Linear(960 → 384), a learned source-tag token and a learned value token, 2 transformer layers (width 384, 6 heads, feed-forward 1,536), then RMSNorm and Linear(384 → 201) on the value token. About 4M parameters [ours].
- **Source tag:** one embedding over {bridge_teleop, bridge_scripted, sim_rollout, real_fail, null}; only the first and third are used in this plan [ours].
- **Never seen by the judge:** subtask text, FAST tokens, actions [dec].

| Tensor | Shape |
|---|---|
| stored features | [B, 18, 960] |
| source tag | [B] |
| value logits | [B, 201] over bins spaced evenly on [−1, 0] |

### 8.3 Rewards, targets, advantage and rank

- **Reward:** −1 per step; 0 at a successful last step; −C_fail at a failed last step, with C_fail = 60; no discount [dec for "minus one per step with a penalty for failure"; −1 per step, 0 at success and no discount are from π*0.6, [paper](https://arxiv.org/abs/2511.14759), which gives no number for the penalty; 60 is ours, equal to the 60-step episode limit].
- **Target:** g_t = clip(G_t / 120, −1, 0), where G_t is the sum of future rewards and 120 is the worst possible return (60 steps plus the penalty) [ours]. It is written as a two-hot distribution over 201 bins on [−1, 0] [copied: π*0.6 uses 201 bins with values in (−1, 0); two-hot from RLinf].
- **Loss:** cross-entropy between the head's 201 logits and the two-hot target.
- **Advantage:** A_t = (sum of the next 5 rewards) / 120 + E[V(o_{t+5})] − E[V(o_t)], where E[V] is the mean of the predicted distribution [ours for the horizon of 5. It is often attributed to π*0.6, but this could not be verified in the paper's text; the open `recap-value-function` reimplementation uses it].
- **Rank:** the percentile of A_t among frames of the same source (and, for rollouts, the same task), with ties given the middle rank [ours].
- **Cross-fitting:** the training episodes are split into two halves; a head trained on one half labels the other, so no frame is labelled by a head that trained on it [ours]. A third head trained on everything is used only for the diagnostics. Labelling runs the frozen brain forward once over every policy-training frame (not just the stored ones) and applies both heads [est: a few hours on an 11 GB card].

**Training the judge:** each of the three heads trains for **3,000 steps × batch 128** [dec], 50% Bridge and 50% rollout frames per batch [ours]. AdamW (0.9, 0.95), learning rate 1e-4, weight decay 1e-4, 500-step warm-up, clipping 1.0 [copied: RLinf's value training]. Evaluate every 250 steps and stop after 3 evaluations without improvement [copied: `recap-value-function`].

### 8.4 What is added to the policy

- **q and its weight** [copied: `quac-rl`, an independent reconstruction of quantile advantage conditioning]: with probability 0.25, q = 0 and weight w = 1; otherwise u is drawn uniformly from [0, 1], q = u · r and w = 2r, where r is the frame's rank.
- **Injection into the hands** [ours]: features φ(q) = [q, q², sin(πq)] [copied: `quac-rl`] go through MLP(3 → 256 → 720) whose last layer is zero-initialised. The source tag goes through Embedding(5, 720), zero-initialised, replaced by `null` with probability 0.15 [ours]. Both are **added** to each of the 8 action tokens after the action-time network. Neither enters the brain.

Why in the hands and not in the prompt, as π1 does:
- Under KI, a q in the brain would be learned only through the FAST loss, so it would barely be learned.
- Zero-initialised addition makes the hand-over an exact identity at step 0, which is the strongest wiring test available. An extra token would not be, because even a zero token changes the attention normalisation.
- If version 2 is ever built, one brain pass must serve both the policy (which needs q) and the judge (which must not see q). A q in the prompt would leak into every later brain token.

### 8.5 Loss

L = mean over the batch of w_b · L_flow,b, where L_flow,b is sample b's flow loss reduced to one number before weighting [copied: `quac-rl`]. No other loss: the brain is frozen and video is off.

### 8.6 What trains, and how

- **Branch-E:** the brain is frozen. The hands and the q and tag modules train at 1e-4 with the branch defaults.
- **4,000 steps × batch 128 for each twin** [dec], 70% Bridge and 30% rollout frames per batch [ours], on an 11 GB card.
- The subtask field follows the stage-4 rules where a label exists; rollout frames have no label, so the field is absent for them.
- Cost: about 5–13 hours for the judge's three heads and 5–12 hours for both policy twins on 11 GB cards [est].

### 8.7 The twin and what is shared

Both twins start from the stage-4 **text** twin. The **shuffled twin** gets the same ranks permuted at random among frames of the same source and task, then goes through the same q sampler [dec]. The twins therefore share the data mix, order, noise, the distribution of q and of the weights w, and all modules. The only difference is whether a frame's q carries information about how good its action was.

### 8.8 Run time

- The judge is not used.
- The policy runs with a fixed q, either 0.6 or 0.9, chosen once on the practice dev split (layouts 1000–1099), never on test tasks, and the source tag `bridge_teleop` [ours].
- Everything else as stage 4.

### 8.9 Wiring checks that must pass

1. **Pre-spend check** (section 8.1) before any judge training.
2. **Step-0 identity.** Before the first update, both twins' outputs equal the stage-4 text twin's bit for bit (zero-initialised q and tag).
3. **Judge diagnostics** on held-out episodes, with pass bars [ours]:
   - the predicted value correlates with time-to-go on successes (Spearman correlation above 0.8);
   - success against failure at the half-way point of an episode, per source: AUROC above 0.75;
   - the AUROC gap between training and held-out episodes is below 0.1 (a larger gap means memorisation; one published study found that a large value function trained for several epochs memorised its training episodes, [paper](https://arxiv.org/abs/2611.12676));
   - the share of the value explained by the step number alone (R²) is below 0.95; above that, the judge is only a clock;
   - flipping the source tag alone moves the value by less than 0.1.
4. **Rank spread.** If the ranks' standard deviation within a source is below 0.1, stop and report [ours].
5. **Practice and test kept apart.** The collector asserts layout ≥ 1100, a practice task and no test object for every episode.
6. **q curve.** On the practice dev split, success for q ∈ {0, 0.3, 0.6, 0.9} rises with q and does not fall from 0.6 to 0.9. The shuffled twin should show no such rise.

### 8.10 Later, if wanted

- **Q with temporal-difference training (version 2):** a 65M judge built like the hands (16 layers, width 576, feed-forward 1,536, same head layout) reading a fresh detached copy of the brain cache, with a value token that sees image, prompt, state and tag only, and a Q token that also sees the 4 executed actions. V and Q targets come from each other over 4-step transitions, with slowly averaged copies of the networks; this needs one extra brain pass over the observation 4 steps later. This is closer to π1, which trains V and Q jointly with the policy.
- Classifier-free guidance over q: v = v(q = 0) + β · (v(q) − v(q = 0)), β ∈ {1, 1.5, 2}. It costs one extra hands pass per Euler step.
- Scripted episodes with rule-based success labels; a separate plain-imitation control; a judge that also sees the subtask.

---

## 9. Stage 6: action training for a ready-made image encoder

### 9.1 What is added

A copy of a ready-made image encoder, SigLIP2-B/16-256, is fine-tuned to predict actions, then measured with probes on scenes it never saw [dec]. This is a probe study, not a full VLA: the brain of stages 2–5 keeps its own eyes.

It can show whether action training made the encoder's features better at predicting actions on unseen scenes, and what it cost on a general probe. It cannot say anything about π1's from-scratch encoder [dec].

### 9.2 Inputs and outputs

| Tensor | Shape |
|---|---|
| image | [B, 3, 256, 256] (native size, so no resize) |
| instruction embedding | [B, 768], from the frozen SigLIP2 text tower |
| action chunk | [B, 8, 7], normalised |
| encoder patches | [B, 256, 768] (16 × 16 patches, width 768, 12 layers) |
| image-side embedding, action-side embedding | [B, 512] each |
| regressed actions | [B, 8, 7] |

### 9.3 Heads and losses [ours unless marked]

- **Action contrastive loss** (in the style of CAIP, [paper](https://arxiv.org/abs/2606.17256)): the image side pools the patches with one learned attention query (12 heads), joins the instruction embedding, and maps to 512 with an MLP. The action side is a 4-layer transformer [copied: CAIP] of width 256 with 4 heads over the 8 action steps plus a summary token, then Linear → 512. Matching (image, action) pairs in a batch are pulled together and others pushed apart with SigLIP's pairwise sigmoid loss. Temperature initialised at 1/0.07 and capped at 100, bias initialised at −10 [ours: the attribution of these values to CAIP could not be verified]. Weight 1.0.
- **Action regression:** a second pooling head → MLP → 8 × 7, L1 loss, weight 0.25. (CAIP reports that regression alone gave no useful features, so it is only a helper.)
- **Distillation:** cosine distance between our patch tokens and the frozen original encoder's, weight 1.0. This guards against forgetting, and replaces a caption data set.

### 9.4 What trains, and how

- The encoder at 1e-5; the heads at 1e-4 [ours].
- **3,000 steps** [dec], batch 128–256 [ours], on an 11 GB card in fp32 with gradient checkpointing [ours]. About 4–12 hours [est].
- Training frames only. The three held-out scenes are never used for encoder training.

### 9.5 The twin and what is shared

The twin is the **original SigLIP2-B/16-256**, unchanged. Both share the architecture and starting weights; the only difference is the 3,000 steps of action training. Three more encoders are probed for reference: a randomly initialised ViT-B, DINOv2-B, and SmolVLM2's own eyes (SigLIP-B/16-512).

### 9.6 Probes

- **Action probe:** features are extracted once per encoder; a small attention-pooling head predicts the next 4-step action chunk (L1), trained on about 150,000 training frames and tested on the three held-out scenes [ours]. Three probe seeds per encoder [ours].
- **General probe:** a linear probe on CIFAR-100, chosen because it is small [ours].
- **Simulator probes:** object position and "is the object grasped" on simulator frames [ours].

### 9.7 The downstream pair

The stage-1 tiny policy is trained twice with its ResNet replaced: once by the original SigLIP2 and once by ours, both **frozen**, with features cached as 16 pooled tokens per frame (about 7 GB for 300,000 frames [est]). 5,000 steps × 256 each [ours]. Both are tested on the main comparison set. The frozen setting is where encoder differences are largest, so it gives the idea its best chance. About 3–10 hours [est].

### 9.8 Wiring checks that must pass

1. **Step 0:** cosine similarity to the original encoder is 1.0 and probe results equal the original's.
2. **Action retrieval:** image-to-action top-1 retrieval on held-out scenes beats a shuffled-pair control.
3. **Probe gates** [ours]: our encoder "passes" if its action probe beats the original's by more than the spread across probe seeds and the general probe stays within 2 points; it "fails" if the general probe drops by more than 5 points.
4. **Held-out scenes** never appear in encoder training, checked by episode id.

### 9.9 Later, if wanted

- **A Bridge-pictures twin:** the same 3,000 steps with distillation only. It separates "trained on actions" from "trained on Bridge-like pictures", which the plan cannot do.
- **The from-scratch encoder** (closer to π1): a ViT-B/16 trained from scratch with captioning, action and grounding losses. Expected to lose badly on general probes at our budget.
- **A full VLM build** with the new encoder (for example through nanoVLM) and downstream VLA runs. The often-quoted 35.3 MMStar figure for nanoVLM is for a smaller model (SigLIP-B/16-224 with SmolLM2-135M), not the combination we would build.
- **The larger Qwen pair:** Qwen3-VL-2B against Qwen3-1.7B. Their language models have the same shape (28 layers, width 2,048), but they are not the same weights: Qwen3-VL's language model was trained further, with a different rotary base and context length. A comparison between them is an equal-shape comparison, not an equal-weights one.

---

## 10. Stage 7: the stacked model against a control chain

### 10.1 What is compared

- **The stacked chain:** parent → video twin (stage 3) → text twin (stage 4) → rank-conditioned policy (stage 5).
- **The control chain:** parent → no-video twin (stage 3) → a no-text continuation of it (Branch-L, CE_FAST + L_flow, 4,000 × 128) → a plain continuation (Branch-E, unweighted flow loss on the stage-5 data mix, no q, 4,000 × 128) [dec: "two extra fine-tunes"; their settings are ours, copied from the stacked chain's stages].

Both final models have seen the same number of fine-tuning steps, batch sizes and data sources. The result is reported as a staircase: parent, then each added idea, next to the control chain at the same step counts.

### 10.2 Run time, checks, and what it can show

- Run time is that of stage 5 for the stacked model and stage 2 for the control.
- Checks: both final models pass the stage-2 mask, cache and brain-frozen tests; the step-0 identity at each hand-over.
- It shows whether the stacked additions, each added as a fine-tune, together changed the model, at one seed. It cannot separate interactions between ideas.
- Optionally, both models are tested on the never-trained-on Google Robot; the expected score is near zero and it is reported as a curiosity [dec].

### 10.3 Later, if wanted

- A leave-one-out table (the full stack minus each idea).
- **Joint training from the start:** every idea trained together from step 0, with three seeds, which is π1's setup and the "full research version" in decisions.md.

---

## 11. Hyperparameters

Flags: **from a source** (about this exact setting or model), **copied** (from a different model or setting), **our choice**. "dec" means the value is fixed in decisions.md; the flag then says where it originally came from.

| Stage | Hyperparameter | Value | Source | Flag |
|---|---|---|---|---|
| all | Dataset, camera | `IPEC-COMMUNITY/bridge_orig_lerobot`, `image_0` | dec | from a source |
| all | Control rate | 5 Hz | dataset metadata | from a source |
| 1–4 | Episodes used | with an instruction only, about 1.31M frames | dec | our choice |
| all | Validation | 4% of episodes + 3 held-out scenes | dec | our choice |
| all | Frame storage | JPEG quality 90, check ≥ 38 dB | dec (quality); check ours | our choice |
| all | State | 7 numbers, q01/q99 → [−1, 1] on 6, gripper raw | open-pi-zero Bridge config | from a source |
| all | Actions | 7-number end-effector changes, q01/q99 on 6, gripper {0, 1}, 1 = open | open-pi-zero | from a source |
| all | Chunk predicted / executed | 8 / 4 | dec; open-pi-zero also executes 4 | our choice |
| all | Flow steps at run time | 10 Euler | dec; also open-pi-zero and SmolVLA | copied |
| all | Flow convention | noise at τ = 1 | LeRobot code | copied |
| all | Time sampling | 0.999 · Beta(1.5, 1) + 0.001 | KI paper; π1 report says it reuses π0's Beta schedule | from a source |
| all | Seeds | 1 | dec | our choice |
| all | Optimiser | AdamW (0.9, 0.95), weight decay 0, clip 1.0 | SimVLA Bridge recipe | copied |
| 3–7 | Branch fine-tune | fresh optimiser, 200-step warm-up, constant lr; hands 1e-4 | — | our choice |
| 1 | Tiny policy | ResNet-18 (frozen normalisation statistics), 8 layers × 512, 8 heads, feed-forward 2,048, about 36M | — | our choice |
| 1 | Text conditioning | SigLIP2-B/16-256 text tower, cached | — | our choice |
| 1 | Time embedding periods | 0.004 to 4.0 | SmolVLA code | copied |
| 1 | Learning rates, warm-up | 1e-4 (ResNet 1e-5), 500 steps | — | our choice |
| 1 | Steps × batch | 5,000 × 256 | dec | our choice |
| pilot | Text pilot | 2,000 steps × 64; 16 or 32 layers × lr 1e-5 or 5e-5 | technical review | our choice |
| 2–5 | Embedding multiplier | 1 (reference code uses √960) | — | our choice |
| 2–5 | Brain | SmolVLM2-500M-Video-Instruct, first 16 of 32 LM layers (pending the pilot) | dec; 16 layers from SmolVLA code | copied |
| 2–5 | Image | 256 → 512 px bilinear, 64 tokens | dec (512); SmolVLM2 config (64); SmolVLA code (bilinear) | from a source |
| 2–5 | Hands | 16 layers, width 720, feed-forward 2,048, 15/5 heads × 64, self-attention on even layers | dec; SmolVLA code | copied |
| 2–5 | Action tokens | bidirectional among themselves | π0, open-pi-zero | copied |
| 2–5 | State input into the hands | Linear(32 → 720), added to action tokens | technical review | our choice |
| 2 | Hands learning rate | 1e-4 | close to SimVLA | our choice |
| 2 | LM learning rate | 1e-5 or 5e-5 (pilot) | — | our choice |
| 2 | Eyes learning rate | 1e-5 (SimVLA used 0.05× on Bridge) | — | our choice |
| 2 | Word embedding | frozen | — | our choice |
| 2 | Brain frozen at start | 1,000 steps, shared by both twins | SimVLA code | copied |
| 2 | Warm-up, schedule | 2,000 steps, then constant | SimVLA code | copied |
| 2 | Steps × batch | 5,000 × 256 each, continuable to 20,000 | dec | our choice |
| 2 | Precision | bf16 on a 48 GB card; fp16 frozen parts and fp32 trainable parts on an 11 GB card | — | our choice |
| 2 | KI loss weight α | 1 | KI paper | from a source |
| 2 | FAST vocabulary | 1,024, fitted on the training split | miniVLA on Bridge | copied |
| 2 | FAST cap, head | 32 codes + end token; separate 1,025-way head and embedding | technical review | our choice |
| 2 | Gate before building on the parent | clearly above zero; working value 15% average | dec ("clearly above zero"); 15% ours | our choice |
| 3 | Video VAE | Wan 2.1, single frames, 256 px, 16 × 32 × 32 | dec; FastWAM | copied |
| 3 | Targets | t+5 and t+10, clamped at episode end | dec | our choice |
| 3 | Video tokens | 4 × 4 patches → 128 tokens of 256 numbers | dec (128) | our choice |
| 3 | Video loss weight | 0.1, fixed | dec; Bridge video papers use about 0.1 | copied |
| 3 | Video noise | σ = 5u / (1 + 4u), separate generator | LeRobot FastWAM code | copied |
| 3 | Noise-level weighting of the video loss | none | — | our choice |
| 3 | Latent subset | about 300,000 frames, about 10 GB | dec | our choice |
| 3 | Steps × batch | 4,000 × 128 each | dec | our choice |
| 4 | Subtask labels | steering features; frame j ↔ label step j + 1 | dec | from a source |
| 4 | Subtask cap | 16 tokens | — | our choice |
| 4 | Subtask dropout, staleness | present with p = 0.5; stale with p = 0.2 | after ECoT-Lite | our choice |
| 4 | Text loss weight | 0.8 | EgoLAP | copied |
| 4 | Refresh at run time | every re-plan (4 steps) | dec | our choice |
| 4 | Text quality gate | validation exact match ≥ 60% | — | our choice |
| 4 | Steps × batch | 4,000 × 128 each | dec | our choice |
| 5 | Rollouts | about 2,400, 8 practice tasks, layouts ≥ 1100, 60 steps | dec | our choice |
| 5 | Judge features | parent brain's last layer: 16 pooled image + prompt mean + state | — | our choice |
| 5 | Judge head | 2 layers × 384, about 4M | — | our choice |
| 5 | Bins, target | 201 on [−1, 0], two-hot | π*0.6 (bins), RLinf (two-hot) | copied |
| 5 | Reward, discount | −1 per step, 0 at success, no discount | π*0.6 | copied |
| 5 | Failure penalty, normaliser | 60, 120 | — | our choice |
| 5 | Advantage horizon | 5 steps | not verified in π*0.6; used by `recap-value-function` | our choice |
| 5 | Cross-fitting | 2 halves + 1 full head for diagnostics | — | our choice |
| 5 | Judge training | 3,000 × 128 each; lr 1e-4, weight decay 1e-4, 500 warm-up | dec (steps); RLinf (optimiser settings) | copied |
| 5 | Judge early stop | every 250 steps; stop after 3 without improvement | `recap-value-function` | copied |
| 5 | Batch mix | judge 50% Bridge / 50% rollouts; policy 70% / 30% | — | our choice |
| 5 | q sampler | q = 0, w = 1 with p = 0.25; else q = u · r, w = 2r | `quac-rl` | copied |
| 5 | q features and network | [q, q², sin πq] → MLP(3 → 256 → 720), zero-initialised | `quac-rl` (features); network ours | copied / our choice |
| 5 | Source-tag dropout | 0.15 | — | our choice |
| 5 | Policy steps × batch | 4,000 × 128 each | dec | our choice |
| 5 | q at run time | 0.6 or 0.9, chosen on the practice dev split | — | our choice |
| 6 | Encoder | SigLIP2-B/16-256 at 256 px | — | our choice |
| 6 | Steps × batch | 3,000 × 128–256 | dec (steps) | our choice |
| 6 | Loss weights | contrastive 1.0, L1 0.25, distillation 1.0 | — | our choice |
| 6 | Sigmoid loss initialisation | temperature 1/0.07 capped at 100, bias −10 | attribution unverified | our choice |
| 6 | Action encoder | 4 layers (CAIP), width 256 | CAIP (depth) | copied / our choice |
| 6 | Learning rates | encoder 1e-5, heads 1e-4 | — | our choice |
| 6 | Probes | next 4-step chunk, L1, 3 probe seeds; CIFAR-100 linear | — | our choice |
| 6 | Downstream pair | tiny policy, frozen encoder, 16 pooled tokens, 5,000 × 256 | — | our choice |
| 7 | Control chain | two extra fine-tunes, 4,000 × 128 each | dec (two fine-tunes) | our choice |
| test | Episode length, success rule | 60 steps (120 for eggplant), success at the last step | dec; SimplerEnv | from a source |
| test | Pipeline check | open-pi-zero's own script within 6 points of 68.4%, then our wrapper within 3 points of that | dec | our choice |

---

## 12. What π1 does and what we do

The π1 column follows the π1 technical report, except where marked "reported informally", which means a public comment by a π1 author rather than the report.

| Design element | π1 | This project | Why we differ |
|---|---|---|---|
| Language model | Qwen3-8B, text-only at the start | SmolLM2-360M (first 16 of 32 layers) inside SmolVLM2-500M, already trained on images | Compute. One 48 GB card at most for the parent. |
| Image encoder | ViT-g/16 trained from scratch, variable resolution, with captioning, action and grounding losses | SmolVLM2's ready-made SigLIP-B/16-512 (86M); stage 6 tests action training on a copy of SigLIP2-B with probes only | Training an encoder from scratch at our budget would give far weaker general features; we test the idea where it is cheap. |
| Robot data in the VLM's pre-training | Throughout | None | Budget. |
| Cameras and history | Several cameras; the current view plus 5 earlier ones at 1 Hz | One fixed camera, current frame only | Bridge's fixed view; the simulator test uses one camera. |
| Robot state | In the input sequence | One brain token, plus a projection added to the hands' action tokens | Under KI the brain token alone is trained only through CE losses. |
| Action network | Trained from scratch, separate weights, reads the brain's keys and values | The same pattern at about 100M (SmolVLA layout, alternating self- and cross-attention) | Same idea, small. |
| Knowledge Insulation | Yes | Yes in the parent; a plain twin for comparison | KI is untested at this size, so we measure it. |
| VLM co-training data (captions, questions) during robot training | Yes | None | Budget. This is a known weakness: the KI paper uses co-training to protect the backbone. |
| Coarse action tokens | Yes (tokenizer not stated) | FAST, vocabulary 1,024, with a separate head | Nearest open choice; the separate head avoids changing the vocabulary. |
| Action space and chunk | Not stated | 7-number end-effector changes, predict 8 and execute 4 at 5 Hz | Bridge and the SimplerEnv protocol. |
| Action noise schedule | π0's Beta schedule | Same | — |
| Time conditioning | One shared time projection with zero-initialised per-layer offsets on every normalisation layer | The reference code's time network on each action token | Reuses existing code. |
| Positions | Multi-view rotary positions from a shared time origin | One-dimensional rotary positions with a shared time axis for actions and video, plus an 8 × 8 spatial embedding | One camera. |
| Video compressor | Frozen Wan VAE (version not stated) | Frozen Wan 2.1, single frames at 256 px | Single frames keep the cache simple. |
| Video targets | Future latents (a figure shows two steps) | t+5 and t+10 (1 and 2 seconds), 128 tokens | Bridge runs at 5 frames per second. |
| Video noise | "Heavily noise-skewed" | Shift of 5 | π1 gives no parameters. |
| Video self-flow loss; latents as input | Yes | No | Unreported settings; keeps the twins identical apart from the video loss. |
| Video training signal into the brain | Blocked (follows KI) | Blocked in the video twin; one optional arm lets it through | The published Bridge gains used routes KI blocks, so we test both if hardware allows. |
| Video at run time | Dropped | Dropped | Same. |
| Task-level reasoning | Thinking, grounded scene description, plan check and subtask, every 1–2 seconds | Subtask only, every 0.8 seconds | A 0.36B language model; subtask labels exist for Bridge. |
| Motion-level reasoning | Every about 250 ms | None in the plan (a stretch goal) | No labeller at our budget for the visual form; the rule-based form leaks the target actions. |
| Memory, plans, effort token, faster decoding | Yes | No | Bridge episodes last about 7 seconds; speed is not an issue in simulation. |
| Value model | A separate expert trained with the policy; distributional V and Q with temporal-difference targets | Version 1: a small head on stored features of the frozen parent brain; Monte Carlo targets; cross-fitted offline labels | Cheaper, easier to debug, and less prone to memorising episodes. Version 2 is a stretch goal. |
| What the value model sees | Reportedly the same context as the policy (reported informally) | Image, prompt, state and source tag only | Subtask labels were written with hindsight, and FAST tokens encode the actions. |
| Where the rank enters | In the brain's context, next to the prompt and metadata | Added to the hands' action tokens, zero-initialised | Under KI a brain-side q would barely be learned; exact step-0 identity. |
| Metadata (quality, speed) | Yes | Source tag only | Bridge has no quality labels. |
| Data for learning from experience | Imperfect demonstrations and autonomous rollouts | Bridge demonstrations and about 2,400 simulator rollouts on practice tasks | Keeps the simulator test honest. |
| **Training schedule** | **One joint pre-training run with every part from the start, then fine-tuning** | **One parent trained for 5,000 steps; each later idea added as a short fine-tune next to a twin** | **Budget. This is a different experiment: it asks whether adding an idea late to a trained model changes it, not whether training with it from the start does. A null result here is weaker evidence against an idea than a null result from joint training.** |
| Seeds and claims | — | One seed; each result is "these two trained models differ by this much", meaningful from about 10 points | Budget; repeats are the optional "minimum credible comparison". |
| Evaluation | Real robots, many tasks | SimplerEnv and its ManiSkill 3 copy | No robot. |

---

## 13. What is copied and what is written

Line counts are rough estimates of new or changed lines [est].

| Stage | Copied or adapted from open code | Written new | Lines |
|---|---|---|---|
| Common and stage 0 | LeRobot flow helpers (`make_att_2d_masks`, `sample_time_beta`, `make_flow_matching_inputs` in `policies/common/`); open-pi-zero's Bridge simulator adapter (state frame, rotation conversion, gripper); the LADDER SimplerEnv-Long runner for chained tasks | A loader for the v2.0 dataset; the JPEG store; normalisation statistics; the episode table and label join; the simulator client and server; per-episode result files; the paired statistics script; one committed constants and task-registry file read by training, data, collector and evaluator | about 1,000 |
| 1 | torchvision ResNet-18; the reference code's time network; SigLIP2's text tower through the transformers library | The toy; the tiny policy; the text-embedding cache; offline evaluation | about 400 |
| Traps and pilot | — | Starting-weight check; the native-versus-ours loss test; the parameter-group and "has it changed" tests; the fresh-cache helper and its tests; the text-pilot script | about 300 |
| 2 | LeRobot `smolvla` (existing, about 1,700 lines); `fineart_vla` as the KI reference, and its `fit_fast_tokenizer.py`; the public `physical-intelligence/fast` tokenizer | Two-pass forward with detached fresh caches; the joint mask builder; bidirectional action block; FAST embedding and head; state input into the hands; parameter groups and the freeze schedule; the shared warm-up and branching; the resize function; unit tests | about 700 |
| 3 | LeRobot `fastwam` Wan VAE wrapper and normalisation constants; diffusers `AutoencoderKLWan` | The latent cache job; latent loader with clamping; 4 × 4 patching; video modules; positions; the separate noise generator; the loss; the invariance and weight-zero tests; the clean-latent comparison; the decoder viewer; the probe; for the optional arm, split attention by query group | about 700 |
| 4 | Label-join scripts written during planning (to be added to this repository) | The label table; the collator with dropout and staleness; text CE; the run-time decoding loop with fresh caches; the swap test | about 600 |
| 5 | RLinf return and two-hot code; `quac-rl` rank, sampler and q features; `recap-value-function` as a reference | Feature extraction and cache; the judge head; cross-fitting and labelling; q and tag injection; the weighted flow loss; the rollout collector on the ManiSkill 3 practice tasks; the shuffled-rank twin; the judge diagnostics | about 1,000 |
| 6 | SigLIP2 and DINOv2 weights; open_clip's sigmoid loss | The action encoder and contrastive loss; pooling heads; distillation; feature extraction; the probe suite; the downstream pair | about 700 |
| 7 | — | Control-chain configurations; the staircase plot | about 100 |

---

## 14. Design risks most likely to waste a run

| # | Risk | What it would waste | Cheap early test |
|---|---|---|---|
| 1 | **A trap in the reference code** silently removes the brain's pretrained ability: random starting weights, the √960 embedding scale, or a frozen last layer and head. The run trains, but text and FAST never work. | The parent and everything built on it | The step-0 weight check, the native-versus-ours loss test, and the "has it changed after 10 steps" test (section 4), all before the first long run. |
| 2 | **A mask, position or cache leak.** Actions see FAST or video tokens, the judge sees subtask text, positions shift when optional tokens are dropped, or a shared cache carries one reader's tokens into the next. The model trains well and fails at test time, when those tokens are absent. | Stages 2 to 5 | Perturbation tests on every bold cell of section 1.4; the fresh-cache tests; the weight-zero test in stage 3; the step-0 identity in stage 5. All run in minutes on a small batch. |
| 3 | **A mismatch between training and testing:** gripper polarity, rotation frame, resize function, aspect ratio, normalisation statistics, or the number of executed steps. Scores near zero look like a model failure. | Days of testing and false "no-go" decisions | The two-step pipeline check (open-pi-zero's own script, then our wrapper); the client replay bit for bit; the aspect-ratio check on day 1; replaying a recorded episode in the simulator. |
| 4 | **The parent is too weak**, so every later pair compares two models near zero. Causes: the 11 GB fallback with frozen eyes, KI starving a small cut-down brain, or the short 5,000-step run. A published FAST-only baseline at 0.5B trained on Bridge scored 31.2% in SimplerEnv (the miniVLA and SALT paper), a hint that FAST alone teaches a small brain slowly. | Stages 3 to 7 | The text pilot; the 200-step speed and memory pilot; the main comparison set at 1,000 and 2,500 steps; the KI-against-plain twin; the gate in stage 2, with the rule to train longer, decided from validation loss and the dev split. |
| 5 | **Offline metrics flattered by true labels.** Action errors measured with ground-truth subtask text look good because the labels carry hindsight. | Stage 4's conclusions | All stage-4 offline action metrics use decoded text or no text. |
| 6 | **The judge's labels are noise.** Bridge demonstrations are nearly all successes, so the judge becomes a clock or memorises episodes, and q teaches nothing. | Stage 5 | The episode-length spread check before any judge training; after the first 1,000 judge steps, the memorisation gap, the clock test and the time-to-go correlation; the shuffled twin. |
| 7 | **Practice data leaks test conditions.** Rollouts on layouts, objects or poses used in testing or tuning would make stage-5 gains meaningless. | Stage 5 and 7 | One task-registry file read by both collector and evaluator; the collector asserts layout ≥ 1100, a practice task and no test object for every episode. |
| 8 | **Throughput far below the estimates.** Decoding video in the loader, the 1,024-patch image encoder, or fp32 on 11 GB cards make each run several times longer than planned, and jobs hit their time limit. | Calendar time | The pre-decoded JPEG store; the 200-step pilot per stage form; checkpoints that resume the data loader's position; the fallback ladder in stage 2, check 9. |

---

## 15. Open questions this document cannot settle

- Measured speed and memory for every model form; every figure here is an estimate.
- Whether a 16-layer cut-down SmolLM2 can write usable subtask text. The text pilot decides.
- How much the √960 scale would have hurt; we turn it off either way.
- The Wan 2.1 VAE's reconstruction quality and encoding speed on 256-pixel Bridge frames.
- Whether a video loss that cannot reach the brain changes a 100M action network enough to show on 576 states. A small or zero effect is expected.
- π1's exact advantage formula, reward, discount, and whether its V and Q see q are not public. The advantage horizon of 5 could not be traced to π*0.6.
- Whether Bridge frames were squashed or cropped from 640 × 480.
