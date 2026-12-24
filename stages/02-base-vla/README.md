# Stage 2: the base model

This folder trains the base model of the project and, with `--video`, stage 3: a text-only language model that first connects to a fixed image encoder (stage 2a) and then learns to see and act together on Bridge (stage 2b, the joint run). It follows π1's joint recipe as [docs/decisions.md](../../docs/decisions.md), section 8, sets it out, and [docs/architecture.md](../../docs/architecture.md), sections 1 and 6. Every later stage starts from the checkpoint this folder makes.

**Nothing here has trained at full size yet.** The numbers at the end come from laptop tests on small random models of the same classes and a made-up data root. They show that the code runs and that its parts are wired as the design says, not how well the model does.

## The model

The script builds the model for either of two language models, picked with `--lm`. Both runs use the same script, settings and data. The parameter counts come from `vla.count_parts` on the full-size shapes:

| Part | What it does | `--lm qwen3` | `--lm granite` |
|---|---|---|---|
| Language model layers and final norm | `Qwen/Qwen3-1.7B-Base`: 28 layers, width 2,048, 16 query heads and 8 key-value heads of size 128. `ibm-granite/granite-4.0-1b-base`: 40 attention layers, width 2,048, 16 query heads and 4 key-value heads of size 128. Both are text-only base models, at pinned revisions. | 1,409,410,048 | 1,426,229,248 |
| Word table | Shared with the output head. It never trains. | 311,164,928 | 205,520,896 |
| Vision encoder | `google/siglip2-large-patch16-256` without its pooling head: a 256 × 256 frame gives 256 patch features of width 1,024. It stays fixed in stage 2a; in stage 2b we fine-tune it at a low learning rate. | 303,361,024 | 303,361,024 |
| Projector | The `MergeProjector` of the stage-0 pilot: a LayerNorm over each patch feature, each 2 × 2 group of patches joined into one vector of 4,096 numbers, then Linear(4,096 → 4,096), GELU, Linear(4,096 → 2,048). 64 image tokens per frame. | 25,174,016 | 25,174,016 |
| State token | Linear(7 → 2,048): the robot state as one token after the prompt | 16,384 | 16,384 |
| FAST parts | An input table of 1,025 rows (1,024 codes and an end token) and a head Linear(2,048 → 1,025) on the language model's last layer | 4,199,425 | 4,199,425 |
| Action expert | Flow matching on 8-action chunks. One layer per language-model layer, width 1,024, 16 query heads of size 128, as many key-value heads as the language model, MLP 3,072 (Qwen3) or 1,856 (Granite) so that both stay near 0.44B | 443,645,959 | 441,055,239 |
| ViT action head | Stage 2b. One learned query attends over the 256 patch features (8 heads), then LayerNorm and an MLP(1,024 → 1,024 → 56) predict the normalised 8 × 7 action chunk from the image alone | 5,308,472 | 5,308,472 |
| **Total** | | **2,502,280,256** | **2,410,864,704** |

Stage 2a builds the model without the state token, the FAST parts, the action expert and the ViT action head: 2,049,110,016 parameters with Qwen3 and 1,960,285,184 with Granite.

### How the action expert reads the language model

Each action-expert layer has one attention step. Its queries look at its own keys and values and, side by side, at the keys and values of the language-model layer at the same depth, the layout π0 uses. Forward hooks inside the language model's attention hand those keys and values over: the keys after the key norm (Qwen3 has one, Granite has none) and before the position rotation.

The two language models scale their insides differently. Granite multiplies its input vectors by 12, scales each residual update by 0.22 and uses an attention scale of 1/128 where Qwen3 uses 1/√128, and its keys have no norm. So the action expert normalises what it reads: a learned RMSNorm over the head dimension for the keys and another for the values, in every layer, and then the language model's own rotation at the keys' positions. Its own queries and keys get the same per-head norm. We use this one design for both language models so that the comparison stays fair.

### Knowledge insulation

The action expert reads the language model's keys and values through a stop-gradient (`detach`). So the flow loss trains only the action expert; it never reaches the language model, the projector, the vision encoder, the state token or the FAST parts. The language model learns about actions only from the FAST loss: it predicts the FAST codes of the chunk, one after another, from the state token on. The action expert gets the state from its own input too, Linear(7 → 1,024) added to every action token, because under insulation the state token in the language model learns only from the FAST loss.

### The ViT action head

π1 trains its vision encoder with an ℓ1 action-prediction loss among the encoder's own objectives (π1, section 3.1). The ViT action head is our version: it reads SigLIP's patch features, the same ones the projector reads, and predicts the normalised action chunk with an ℓ1 loss over the valid chunk steps. It sits on the encoder's output rather than the projector's, so the loss shapes the encoder itself and leaves the language model's input alone. Its gradient reaches only the head and the vision encoder, so knowledge insulation between the action expert and the language model is unchanged. Its weight is 0.25 (`--vit-action-loss-weight`; 0 turns it off). One vision pass feeds both the projector and the head. While the vision encoder is still fixed, the head trains on its features without a graph, so it has left its random start before its gradient first reaches the encoder.

Since 21 December the head also reads the instruction (`--vit-head-text`, on by default in 2b). Without it the head cannot know which object a frame's actions go for. The instruction's SigLIP 2 base text embedding, cached by stage 0 (P7, `meta/text_siglip2_base.npy`, one row per instruction; it covers every training and validation episode), goes through Linear(768 → width) and is added to the head's query. A learned null vector takes its place when a frame has no embedding and for 10% of training frames (`--vit-text-dropout`), drawn from the frame's draw number so a resumed run drops the same ones. Both start at zero, so the head starts as the plain one, and an older checkpoint without these weights still loads (`vla.load_weights`). The text enters the head only, not the vision encoder, and the head does not run when the robot acts. Validation logs the head's ℓ1 next to always predicting the average action, and again with the null vector for every frame, to show whether it uses the text.

### The token sequences

```
robot example (2b):      <start> [64 image tokens] <end> Task: <instruction>\n [STATE] [FAST codes]
image-text example:      <start> [64 image tokens] <end> Question: <q>\nAnswer: <a>\n Question: ...
```

`<start>` and `<end>` are `<|vision_start|>` and `<|vision_end|>` for Qwen3. Granite's tokenizer has no image markers, so we use two of its unused special tokens, `<|unused_15|>` and `<|unused_16|>`. Every token, image tokens included, takes the next position number, and the language model is causal throughout. The action expert sees the prefix (image, prompt and state token) and the 8 action tokens, never the FAST tokens, and action k takes position p + 1 + k, with p the last prefix position. The text loss falls only on the answer tokens, including the newline that ends each answer. A record with several questions keeps as many as fit in 384 tokens, in a new random order at each draw.

FAST codes come from `fast_tokens.py`: the public FAST tokenizer's code at a pinned revision, with a new vocabulary of 1,024 codes fitted on normalised chunks of the Bridge training split. A chunk with more than 32 codes gets no FAST tokens and no FAST loss, and the logs report that share. We use scale 10, the π0-FAST default (`--fast-scale 10`, fitted in `derived/fast/scale10-v1024`). Fitted on 30,000 Bridge chunks and checked on 5,000, it gives a largest round-trip error of 0.116 in normalised units (99th percentile 0.096), 22.3 codes per chunk on average (95th percentile 28) and 0.08% of chunks over 32 codes. Scale 25 (largest error 0.047) puts 48.8% of chunks over 32 codes and scale 50 (0.022) 90%. The error of scale 10 is above architecture.md's 0.02 bound, and we accept it: the flow-matching expert makes the real actions, and FAST tokens only train the language model.

## Training

| Setting | Stage 2a ("connect") | Stage 2b (the joint run) |
|---|---|---|
| Data | Image-text records only, drawn with the 2a mix: Bridge grounding 40%, VQA 12%, captions 48% | Every step: a robot batch from the Bridge training split and an image-text batch drawn with the 2b mix: Bridge grounding 40%, other robot and simulated scenes 20%, the small spatial sets VSR and CLEVR 15%, VQA 13%, captions 12% |
| Loss | Answer tokens, weight 1 | CE_FAST + L_flow + 0.25 × the ViT head's ℓ1 + 0.1 × the answer loss (0.3 with `--high-text-weight`) |
| Steps × batch | 2,000 × 256 | 5,000 × 256 for the go/no-go check, counted from the start of 2b; continue with a larger `--steps` |
| Projector | warm-up over 50 steps to 3e-4, then down to 1e-4 over steps 400 to 599 | 1e-4 from step 0 |
| New parts (action expert, state token, FAST parts, ViT action head) | none | 1e-4 from step 0 |
| Language model layers | fixed for 400 steps, then a ramp over 200 steps to 2e-5 | fixed for 200 steps, then a linear ramp over 300 steps to 1e-5 (full rate from step 500) |
| Vision encoder | fixed throughout | fixed for 200 steps, then a ramp over 300 steps to 5e-6 (full rate from step 500) |
| Cool-down | every rate down to 0.1x along a half cosine over the last 15% (`--decay-frac 0.15`) | none (`--decay-frac 0`), so the run can be extended |
| Word table | never trains | never trains |
| Gradient clipping | one clip at 1.0 (`--clip-mode split` is the same here: 2a has no action expert) | two clips at 1.0, one for the backbone (language model, vision encoder, projector, state token, FAST parts, ViT head) and one for the action expert (`--clip-mode joint`: one clip); both norms are logged |
| Evaluation EMA | none | a float32 EMA of the weights (`--eval-ema 0.999`, updated every 10 steps on the CPU), saved in checkpoints and in `final.pt` |
| Shared | AdamW (0.9, 0.95), weight decay 0, float32 weights with bf16 autocast, activations recomputed in the language model and the vision encoder | |

The mixes are one table, `MIXES` in [`imagetext_loader.py`](../00-set-the-table/data/imagetext_loader.py). Each mix gives a share to a bucket of records (a group, and if needed some of its sources); within a bucket every record is drawn equally often. Visual Genome and SAT are in no current mix. Extra Bridge grounding shards (`derived/imagetext/records/d7/*.parquet`, any number, in the record format) join the Bridge grounding bucket; a record id that is already there is skipped. More shards spread the same 40% over more records. `--mix` picks another row of the table and `--d7-glob ''` ignores the shards.

`--recipe old` brings back the schedule of 20 December 2026: in 2a, two passes over every record with the vision encoder joining at step 500 at 1e-5; in 2b, image-text on every other step with the old mix (A 40%, B 20%, C 10%, D 15%, E 15%), the vision encoder ramping with the language model from step 1,000, no ViT head loss, one gradient clip, no evaluation EMA and the old crop (90 to 100% of the area, shape ratio 0.95 to 1.05). Each setting also has its own flag (`--text-every 2`, `--vision-freeze-steps`, `--vision-ramp-steps`, `--lr-vision`, `--mix`, `--vit-action-loss-weight`).

The losses are sums over the whole batch divided by its counts of answer tokens, FAST tokens and valid chunk steps, so splitting a batch into micro-batches changes nothing. For the same reason, train.py sorts each batch's image-text examples by length before it cuts them into micro-batches, so each micro-batch pads only to its own longest example (`--no-length-groups` turns this off). Drawn at random, a micro-batch of 32 pads to about 290 tokens while its examples average about 130; sorted, it pads to about 160 [measured on 10,000 VQAv2, VSR and Localized Narratives records]. This applies to the image-text batches of both stages. The pilot measured 43.5 GB at a micro-batch of 32 and 46.9 GB at 64 on a 48 GB card, so we plan with micro-batches of 64 on the 71 GB GPU slice and 32 on the 48 GB card, both for a batch of 256. A run can move between the two between jobs.

Run it from the repo root with [uv](https://docs.astral.sh/uv/). The data root is the folder named by `OPI_DATA`, as in stage 0.

```
uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --fetch
uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --run-id s2a-qwen3-1
uv run stages/02-base-vla/gate.py --ckpt outputs/stage2/s2a-qwen3-1/final.pt --run-id s2a-qwen3-1
uv run stages/02-base-vla/fast_codes.py build
uv run stages/02-base-vla/train.py --stage 2b --lm qwen3 --run-id s2b-qwen3-1 --init outputs/stage2/s2a-qwen3-1/final.pt
```

`--fetch` downloads the pinned weights and tokenizer and stops, for a machine with internet before jobs on machines without it. We train Qwen3 only; `--lm granite` still builds the Granite model. `fast_codes.py build` writes the FAST codes of every Bridge chunk once, under `derived/fast_codes/`, so 2b does not encode them while loading (without the files it encodes as before). In 2b the robot training frames get a random crop (80 to 100% of the area, shape ratio 0.9 to 1.1, the values of open-pi-zero and Octo; `--crop-scale`, `--crop-ratio`) and a small colour jitter (`--no-image-aug` turns it off); validation, the gate and evaluation see the whole frame as recorded. We checked the gripper actions on two chunks of the frame store (71,638 frames): all but 4 are exactly 0 or 1, so the loader leaves them as they are. `--compile` compiles each language-model and action-expert layer with `torch.compile`; checkpoints are the same with and without it.

### Watching 2b early

Every validation (`--val-every`, 500 by default; `--val-every 250` for a closer look in the first thousand steps, for example `box/run.sh 2b --to 1000 --val-every 250 --gate-every 2`) logs, besides the losses and the swap check:

- **action accuracy**, open-pi-zero's measure: the share of valid chunk steps whose 7 numbers all lie within 0.05, 0.1, 0.2, 0.3 or 0.5 of the recorded ones (normalised units, prediction clamped);
- **clipped**, the share of predicted numbers outside −1 … 1, which the conversion to metres and radians clips;
- **the ViT head against the average action:** `vit_l1`, `base_l1`, their ratio, and `vit_null_l1` with the null vector for every frame.

Every 100 steps (`--grad-diag-every`; 0 turns it off) a `[grad N]` line gives the gradient norm reaching the vision encoder from the FAST loss, the ViT-head loss and the image-text loss, each with its training weight, on 8 examples each (`--grad-diag-samples`). It reads the gradients with `torch.autograd.grad`, puts the flow generator back and forks the random state, so training is the same with and without it. The step lines also show the backbone's and the action expert's gradient norms before their clips.

The simulator eval (`sim_client.py`) records SimplerEnv's own progress flags per episode (source object grasped, grasp held for 5 steps, right or wrong object moved, ever and at the last step) and sums them per task in `results.json`. It cannot run on practice layouts of the four standard tasks, because SimplerEnv takes their layout number modulo 24 (layout 1000 is layout 16), so it refuses layouts above 23 there. Practice layouts live on our own practice tasks instead (next section). `sim_server.py --ema` (and `box/run.sh eval 2b:N --ema`) serves the EMA weights instead of the raw ones; which of the two goes forward is decided on practice layouts only, before any test score. A test (`test_stage2.py`, parity) runs 32 validation frames through the server's inference path and through validation at the same noise and finds the same chunks.

### Practice tasks and the grasp probe

The four test tasks have only their 24 test layouts, so tuning, the early grasp check and the stage-5 practice runs happen on practice tasks of our own (docs/evaluation.md, section 4.7). There are 8 practice tasks and 2 value-check tasks, in the same simulator, scene, background photo, robot pose, camera, control mode and step limit as the carrot, spoon and block tasks, with YCB objects that no test task uses: a strawberry, a marker, a pink Duplo brick and a golf ball, put in a red bowl, a purple or a blue cup, or on a sponge, plus "pick up the strawberry". Each layout has at most one distractor (a Sprite, Fanta or Red Bull can or SimplerEnv's grey sponge).

| File | What it does |
|---|---|
| `practice_tasks.py` | The registry (TEST, PRACTICE, VALUE-CHECK), the layout generator (seeded on task name and layout id only), the id rules and the probe preset. Plain Python and numpy. |
| `practice_envs.py` | Builds a registry task in the simulator: SimplerEnv's flat-table WidowX environment with our objects, layout and success check (on, in, lift) and the test tasks' grasp flags. |
| `practice_check.py` | A contact sheet of first frames, and a scripted expert that reads the true poses, to show each task can be solved and each success check fires. |
| `test_practice.py` | Laptop tests, no simulator: the registry rules, no overlap with the test tasks, repeatable layouts, the id ranges and `sim_client.py`'s refusals. |
| `practice_sheet.jpg` | First frames of all 10 tasks on dev layout 1000. |

Layout ids 1000 to 1099 are the dev split (tuning and the probe), 1100 and up are for practice runs; the practice suite refuses ids below 1000 and the test tasks, and the test suite refuses the practice tasks. The YCB pack (26 MB, pinned by sha256) comes with `pipeline-check/setup.sh --steps ycb`, which `sim_eval.sh --setup` and the box's background build now include.

```bash
# the grasp probe: pick up the strawberry, strawberry in the bowl, marker in the bowl x dev layouts 1000-1023, 1 seed (72 episodes)
bash stages/02-base-vla/sim_eval.sh CKPT --suite practice --probe
bash stages/02-base-vla/box/run.sh eval 2b:1000 --probe            # on the box, key eval-2b-1000-probe
# the practice dev set: the 8 practice tasks x layouts 1000-1023, seed 0 (192 episodes); --ema for the EMA weights
bash stages/02-base-vla/sim_eval.sh CKPT --suite practice --layouts 24 --seed 0
bash stages/02-base-vla/box/run.sh eval 2b:5000 --practice --layouts 24 --seed 0
# laptop tests, and the scene check in the simulator environment
uv run stages/02-base-vla/test_practice.py
$PY stages/02-base-vla/practice_check.py --sheet stages/02-base-vla/practice_sheet.jpg --expert 6
```

Practice results go to `outputs/stage2/<run>/sim/step<N>-probe` (or `-practice`), into the box's `evals.jsonl` with kind `probe` or `practice`, and never onto the run page, which shows test scores only. The rollout collector for stage 5 is not written yet (`box/run.sh rollouts` still ends with a note).

### Test-time action ensembling (`--ensemble`)

By default the client executes 4 of each chunk of 8 and then calls again (`--ensemble none`, as every earlier result was made). `--ensemble adaptive` or `--ensemble vote` calls the policy every step instead (or every k steps, `--query-every k`, 1 to 4) and keeps the chunks. The newest chunks each predicted the current step, and `ensemble.py` blends those predictions into the action that is executed. No retraining is needed.

- **adaptive** is CogACT's adaptive ensemble (arXiv 2411.19650, eq. 4-5; code `sim_cogact/adaptive_ensemble.py`). Each candidate gets weight exp(α · cos(candidate, newest)), normalised, over the newest 7 chunks (CogACT's WidowX window, the newest counted), with α = 0.1 (CogACT's default). At α = 0.1 the weights differ by at most 22%, so this is close to a plain mean of the window. `test_ensemble.py` checks it against CogACT's code.
- **vote** is VOTE's ensemble voting (arXiv 2507.05116, eq. 8-10). The candidates split into M (cosine to the newest > τ = 0.5) and N (the rest), and the action is the mean of the larger set. A tie goes to N, as eq. 8 has it. The window is 8 chunks.
- **Cosine.** It is taken on the 6 arm numbers (metres and radians). The papers include the gripper, but its 0 ... 1 opening is about 100 times a step's motion and would make every cosine about 1.
- **Gripper.** It stays a binary decision. Each candidate votes open (> 0.5) or closed, the majority wins, and a tie goes to the newest. There is no unblended "first action of each new chunk" mode, which would be open-loop 1-step replanning. `--ensemble-gripper newest` (tag `-gnewest`) takes the newest prediction's gripper instead of the vote, so a close or a release acts at once.

The setting goes into `results.json` (`ensemble`, `query_every`, `alpha`, `ensemble_horizon`, `vote_tau`, plus `vote_newest_set_won`, the share of steps where the newest prediction's set won). It also goes into the tag (`step005000-quick-ema-adaptive`, and `-q2` for `--query-every 2`) and into the run page's eval line, which sits next to the chunked line rather than replacing it (tools/RUN_FORMAT.md). A call every step is 4 times the calls, so a run takes 1.5 to 2.1 times as long. On the Modal L40S that was 16 s against 10.7 s per practice episode, and 28 against 13 minutes for the official test. The tests are `uv run stages/02-base-vla/test_ensemble.py`.

Results for `s2b-qwen3-1/out/final.pt` (step 5000, EMA), on the Modal L40S with the CPU renderer (`modal/README.md`), 23 Dec. Practice dev set: 8 practice tasks × layouts 1000-1023 × seed 0.

| practice task | none | adaptive | vote |
|---|---|---|---|
| strawberry in bowl | 3/24 | 2/24 | 0/24 |
| marker in bowl | 0/24 | 2/24 | 0/24 |
| strawberry in purple cup | 0/24 | 0/24 | 0/24 |
| strawberry on sponge | 2/24 | 8/24 | 3/24 |
| golf ball in blue cup | 1/24 | 0/24 | 0/24 |
| pick up strawberry | 0/24 | 1/24 | 0/24 |
| lego on sponge | 2/24 | 8/24 | 7/24 |
| golf ball in bowl (choice) | 0/24 | 1/24 | 1/24 |
| **all 192** | **8 (0.042)** | **22 (0.115)** | **11 (0.057)** |
| grasp held 5 steps, ever (mean over tasks) | 0.250 | 0.411 | 0.292 |

Under vote, the newest prediction's set won on only 14% of the steps. The 2b policy's successive chunks mostly disagree on the direction of a step (cosine ≤ 0.5), so vote mostly averages the older, dissenting predictions. Adaptive averages all of them.

Then the official test (4 tasks × 24 layouts × seed 0) with the best setting. The chunked run was repeated in the same container, and it gave the earlier result layout for layout:

| test task | none | adaptive |
|---|---|---|
| spoon on towel | 6/24 | 7/24 |
| carrot on plate | 1/24 | 4/24 |
| stack cube | 0/24 | 3/24 |
| eggplant in basket | 1/24 | 0/24 |
| **mean** | **0.083** | **0.146** |

`--ensemble adaptive` (α 0.1, 7 chunks, a call every step) is the recommended setting for SimplerEnv numbers from here. The default stays `none`, so earlier results reproduce, and a report should always say which was used.

### Other inference-only options

Four more settings change how a trained checkpoint is run, with no retraining. All are off by default, and they combine with each other and with `--ensemble`. We added them on 24 Dec to test two failure patterns of 2b at step 15,000: the predicted wrist turn flips direction between calls on objects turned by 90°, and the gripper opens and closes 5 to 7 times per try on the eggplant. No results yet.

| Option | What it does | Tag |
|---|---|---|
| `--noise episode` | one draw of the flow's starting noise per episode (the draw of call 0), reused on every call. The default, `fresh`, draws again on every call | `-nepisode` |
| `--noise zero` | all-zero starting noise. Every seed is then the same run, so it takes one seed only | `-nzero` |
| `--gripper-hysteresis LO HI`, e.g. `0.4 0.6` | the gripper closes only below LO and opens only above HI, else it keeps its last state | `-gh0.4-0.6` |
| `--center-crop 0.9` | the policy sees the middle 90% of the frame's area, resized back, close to the 80 to 100% training crops | `-crop0.9` |
| `--max-steps N`, e.g. `120` | every task runs N steps, instead of 60 (120 for the eggplant) | `-steps120` |

- **Gripper convention.** The gripper number is an opening, 0 closed and 1 open, in Bridge, in the policy's output and in the simulator's state. Without hysteresis, a step opens the gripper above 0.5 and closes it otherwise. The simulator itself takes +1 for open and -1 for closed.
- **What the hysteresis reads.** Without an ensemble, the opening of the prediction being executed. With `--ensemble-gripper newest`, the newest prediction's opening. With the vote, the share of predictions that vote open. Each episode starts from the opening the simulator reports.
- **The crop belongs to the server.** `sim_eval.sh CKPT --center-crop 0.9` passes it to `sim_server.py` and everything else to the client. The client reads the crop back from the server, so the tag says what the server did.
- **`--max-steps` is not the official protocol.** The published 60-step rule gives the only score we compare. A run with `--max-steps` has `quick-steps120` as its protocol name and never goes on the run page, and `sim_app.py` refuses it with `--publish`. The eggplant's official limit is already 120.

`results.json` always has the four keys `noise`, `gripper_hysteresis`, `center_crop` and `max_steps`. The run page's eval line has only those that are set, and such a run gets its own line and leaves the plain run's line and clips alone. `box/run.sh eval` refuses these options, because its folder and key name only the plain settings. The tests are in `test_ensemble.py`, and `modal/README.md` has the commands for running two settings side by side.

### The gate

`gate.py` decides whether stage 2b may start. It writes greedy answers to held-out questions, one question at a time in the training layout, and measures:

- **VQAv2:** exact match on the held-out VQAv2 slice, after lower-casing and dropping punctuation and the articles a, an and the.
- **Bridge boxes:** the share of held-out Bridge box questions whose predicted box overlaps the labelled one with IoU ≥ 0.5, and the mean IoU. An answer that does not parse as four numbers counts as a miss.
- **Shuffled images:** both again with each question's image swapped for another record's.

At step 400 of stage 2a, when only the projector has trained, `train.py` measures the same things on the same questions and writes them to `gate-baseline.json` next to the checkpoints, with that model's weights in `baseline.pt` (`gate.py --ckpt .../baseline.pt --as-baseline` measures it again). The gate passes if both of these hold:

1. **The model uses the image:** for VQAv2 and for boxes, the real-image score beats the shuffled one by at least max(2 points, 3 standard errors of the difference).
2. **Training the language model added something:** VQAv2 and the box score each rise over the baseline by at least max(5 points, 3 standard errors of the difference).

A standard error here is √(p1(1 − p1)/n1 + p2(1 − p2)/n2) for two shares p1 and p2 on n1 and n2 questions. The gate also reports the absolute numbers and the old bars (VQAv2 ≥ 60%, half of the boxes); `--absolute` makes those the rule again. The held-out questions come from the index alone, so new D7 shards never change them.

It writes `gate-<step>.json` next to the checkpoint with the scores, the baseline, each margin and the margin it needed, eight example answers of each kind and the verdict, and exits with code 1 unless it passes, so a chained stage-2b job can wait for it. During training a shorter version (1,000 questions of each kind, no shuffling) runs at every validation, and during stage 2b its scores show whether the image-text weight should rise to 0.3.

### Saving and resuming

The script writes `outputs/stage2/<run id>/ckpt/latest.pt` every 60 minutes, at the end, and when the job scheduler asks it to stop (SIGTERM or SIGUSR1) or the time budget `--max-hours` runs out. The checkpoint holds the weights, the optimiser, the random state for the flow noise and times, and the step, about 22 GB in stage 2a and 28 GB in stage 2b at full size by our arithmetic. Stage 2a also writes `baseline.pt` (the weights alone, about 8 GB) at step 400. The robot data comes in a fixed random order per pass and the image-text draws are numbered, so the step alone says where the data continues, and running the same command again resumes. A finished run started again exits at once; with a larger `--steps` it continues from where it stopped. With `--eval-ema` (2b) the checkpoint also holds the evaluation EMA, about 9 GB more, and resumes it. At the end the script writes `final.pt` (the weights, the settings and, in 2b, the EMA weights under `ema`, which doubles its size) and gives it a second name, `final-step<N>.pt`, which a later continuation leaves alone, so the 5,000-step checkpoint of the go/no-go check survives a longer run.

### The run page

The script writes the run in the format of [tools/RUN_FORMAT.md](../../tools/RUN_FORMAT.md) through `tools/run_logger.py`: the losses (`text` in 2a; `flow`, `fast`, `text` and the ViT head's `vit` in 2b), the learning rates, the gradient norm, the speed, the FAST and answer token accuracies, the held-out losses, the short gate scores and the projector-only baseline, and in 2b three validation frames per checkpoint with the predicted and recorded chunks. The card appears only by its memory size.

## Stage 3: the 2b run with video (`--video`)

Stage 3 follows π1, section 3.3: it is the stage-2b run again, from the same stage-2a checkpoint, with the same seed, data order and steps, and with video prediction added to the action expert. We compare it with the plain 2b run step for step. [docs/decisions.md](../../docs/decisions.md), section 9, gives every choice and its source; [docs/architecture.md](../../docs/architecture.md), section 7, gives the design.

```
uv run stages/02-base-vla/train.py --stage 2b --video --lm qwen3 --run-id s2b-video-qwen3-1 \
    --init outputs/stage2/s2a-qwen3-1/final.pt
```

What it adds, all in `vla.py`:

- **`VideoParts`** (16.4M parameters at full size): the patch input Linear(256 → 1,024) with a learned 8 × 8 spatial embedding; one shared time projection that gives every RMSNorm of the expert a scale and a shift, plus zero-initialised offsets per layer; the output Linear(1,024 → 256); the self-flow projection head; and the per-channel latent statistics (buffers, saved with the weights). They draw their starting weights from their own seed, so every other part starts bit-identical to plain 2b.
- **The expert's sequence** grows from 8 action tokens to 8 + 64 + 128: the actions, the clean latent of the current frame, then the noisy latents of frames t+5 and t+10. The mask lets video tokens see the actions and never the other way round. The adaptive norms touch only the video rows (`--action-adarms` adds the action rows, as π1 does), so the action rows compute exactly what plain 2b computes.
- **`EmaTeacher`**: the self-flow teacher, an EMA copy of the expert and the video parts, never trained by the optimiser.
- **Data:** `RobotSamples(..., latents=LatentCache)` adds the latents of frames j, j+5 and j+10 to every sample whose episode is in the P8 cache, and zeros with `has_video` False to the others. The sampler is plain 2b's, so the data order is too.
- **Random numbers:** the action noise and times come from plain 2b's generator in the same order; the video noise, video times and self-flow tokens from a second one, saved in the checkpoint.

| Flag | Default | What it sets |
|---|---|---|
| `--video` | off | video prediction in the action expert (stage 2b only) |
| `--video-weight` | 0.1 | weight of L_video + γ · L_self-flow against the action loss |
| `--self-flow-weight` | 0.8 | γ; 0 turns self-flow and its teacher off |
| `--video-shift` | 3.0 | the video schedule, τ_v = sigmoid(N(0, 1) + ln shift) |
| `--video-mask-ratio` | 0.1 | share of video tokens at self-flow's second time |
| `--ema-decay` | 0.9999 | the teacher's decay, warmed up as min(decay, (1 + n) / (10 + n)) |
| `--no-video-context` | | leave out the clean current-frame tokens |
| `--action-adarms` | off | adaptive norms on the action tokens too (changes the action path) |
| `--no-expert-checkpointing` | | keep the expert's activations instead of recomputing them |
| `--latent-stats-frames` | 4,096 | training frames for the per-channel latent statistics |
| `--val-video-samples` | 1,024 | held-out frames of cached validation episodes for the video checks |
| `--video-debug-from` | | a short debug run on top of a finished 2b checkpoint; not the comparison run |

The run page adds the losses `video` and `selfflow`, `grad_norm_video_parts` (the video parts' gradient norm before the clip, which all losses share), `video_by_action_noise` (the video loss in four bins of the action noise τ: 0–0.25, 0.25–0.5, 0.5–0.75, 0.75–1) and `video_share` (the share of robot samples with latents). Each validation adds the held-out video loss, the same with clean and with pure-noise actions, and the one-step estimate of the future against copying the current frame. A checkpoint made without `--video` does not resume with it, and the other way round.

**Cost over plain 2b** [est, not measured]: about 20% more compute per step and about 3 to 5 GB more memory, mostly the teacher (1.8 GB) and the longer expert sequence; with a micro-batch of 32 the 48 GB card is likely too small, so use 16 there or the 71 GB slice at 64.

### What we measured on a laptop

`smoke_test_video.py`, on the same small models and made-up data root as below, with a made-up latent cache of 16 training and 2 validation episodes (the picture, pooled, and a blob where the arm is). It took 147 s for both language models on the CPU.

| Check | Qwen3 | Granite |
|---|---|---|
| Built with video parts: every other weight against a plain 2b model of the same seed | bit-identical | bit-identical |
| At step 0, every adaptive norm against the plain norm; with zero offsets, every layer's modulation | equal; all layers equal, action rows untouched | the same |
| New video latents: action velocity | bit-identical | bit-identical |
| New noisy actions: video output | changes | changes |
| Action velocity with video tokens against without (also with `--action-adarms`) | largest difference 1.5e-7 (1.2e-7) | 1.1e-7 (8.9e-8) |
| Backward pass of the video loss alone, and of the self-flow loss alone | gradient only in the action expert and the video parts; exactly 0 in the language model, projector, vision encoder, state token, FAST parts and ViT head | the same |
| Backward pass of the action flow loss | none in the video parts; the teacher gets no gradient | the same |
| `--video --video-weight 0` against plain 2b, from the same 2a checkpoint, 8 steps | every logged loss equal to every digit; final weights within 2.1e-7 | equal; within 1.7e-7 |
| Stop at step 4, resume to 8, against a run that never stopped | every logged loss equal, video and self-flow included | equal |
| Overfit 4 fixed examples, 150 steps (mean of the first 5 steps against the last 5): flow, video, self-flow, FAST | 1.22 → 0.86, 1.91 → 1.34, 0.99 → 0.050, 6.77 → 0.13 | 1.23 → 0.93, 1.92 → 1.33, 0.88 → 0.055, 6.85 → 0.39 |
| Gradient norm before the clip, steps 1 to 8, against plain 2b | 1.59 to 2.49 against 1.59 to 2.49 (equal to 3 digits); the video parts' own share 0.04 to 0.06 | the video parts' share 0.04 to 0.06 |
| `--video-debug-from` a 2b checkpoint | starts from it, with new video parts | the same |

We also ran plain 2b with the new code and with the code before this change, 8 steps from the same seed: every logged loss and every final weight came out bit-identical, so a plain 2b run is untouched.

## Stage 4: reasoning and the value expert (`--reasoning`, `--value`)

Stage 4 continues a Stage 3 run under a new run id. `--branch-from CKPT` loads the whole Stage 3 checkpoint: the weights, the optimiser, the evaluation average, the video teacher, the random state and the step. The optimiser states and the averages are matched by parameter name. Before the first step the trainer compares the new model with a plain Stage 3 model on the same batch, with reasoning off, and stops unless the predicted chunks agree. `stage4.py` holds the new parts.

- **Reasoning** (`--reasoning DIR`): Bridge frames with a plan, a memory and a subtask learn to write that text before the action. The loader trims plans and memories to the current episode and drops redacted rows. Half the labelled samples keep the full text, a quarter keep only the subtask, and a quarter have no text. At test time reasoning stays off unless asked for.
- **Value expert** (`--value`, `--value-soar DIR`): a separate expert reads the language model with the gradient stopped. It predicts V, the value of the state and instruction, and Q, the value of a state and an action chunk. It trains on Bridge, on wrong instructions, on swapped actions and on SOAR's successes and failures. It changes no other weight.
- **Best of N** (`--best-of N` in the simulator): draw N chunks and keep the one with the highest Q. `value_gates.py` holds the four checks to pass before N goes above 1.
- **Several GPUs** (`ranks.py`): the micro-batches of a step are dealt out to the GPUs and the gradients are added, so the batch, the data order and the noise are those of one GPU. Only the first GPU writes files. A checkpoint moves freely between one GPU and two.

`uv run test_stage4.py` checks all of this on small models on a laptop.

SOAR states no data licence and we use it with the authors' approval, so a run that uses it stays private. Its folder gets a `PRIVATE` marker, and `box/hf_runs.py` refuses to push a marked folder to a public repository.

## What we measured on a laptop

`smoke_test.py` runs every check below on small random models of the same classes (Qwen3 with 3 layers and Granite with 4 attention layers, width 64; a SigLIP vision encoder with 2 layers, width 32; an action expert of width 32 with one layer per language-model layer; a ViT action head of width 32) and the real tokenizers. `smoke_data.py` writes a made-up data root in the real formats, which the real loaders read unchanged: 28 Bridge-like episodes, 184 image-text records in the five groups (the spatial group split over SAT, VSR and CLEVR) and two extra D7 shards of 20 records each, with drawn pictures of one coloured square and answers that are true for the picture. The real FAST code fits its tokenizer on those episodes. In `--smoke` the warm-ups are short: the language model starts at step 2 and, in 2b, the vision encoder at step 3. Everything ran on the CPU in 32-bit floats, in about 4 minutes for both language models.

| Check | Qwen3 | Granite |
|---|---|---|
| Builds at full size (shapes only) and small, for 2a and 2b | yes | yes |
| Stop-gradient: backward pass of the flow loss alone, everything trainable, activations recomputed | gradient only in the action expert; exactly 0 in the language model, projector, vision encoder, state token, FAST parts and ViT head | the same |
| Backward pass of the FAST loss alone | exactly 0 in the action expert and the ViT head | the same |
| Backward pass of the ViT head's ℓ1 loss alone | gradient only in the ViT head and the vision encoder; exactly 0 in the language model, projector, action expert, state token and FAST parts | the same |
| New FAST codes in the batch | action-expert velocity bit-identical | bit-identical |
| New noisy actions | language-model outputs bit-identical | bit-identical |
| Language-model keys and values after the action expert runs | bit-identical | bit-identical |
| A changed prompt token (to show the test above can fail) | velocity changes | changes |
| Stage 2a: vision encoder after 8 steps, against the loaded weights | bit-identical; projector and language model changed | the same |
| Stage 2b: vision encoder at step 3 (warm-up) and step 8, against the stage-2a checkpoint | bit-identical at step 3, changed at step 8 | the same |
| Stage 2b: losses logged at every step | flow, FAST, image-text and ViT head, on all 8 steps | the same |
| Image-text regrouped by length against as drawn (16 examples, micro-batches of 4) | same loss to 7 digits, gradients within 2.3e-7 relative, 1,616 → 1,516 token slots | within 1.1e-7, 1,488 → 1,436 |
| Overfit 4 fixed examples, 150 steps (mean of the first 5 steps against the last 5), 2a answers | 11.47 → 3.75 | 12.03 → 6.46 |
| The same in 2b: FAST, flow, answers, ViT head | 6.79 → 0.073, 1.18 → 0.75, 11.40 → 3.66, 0.218 → 0.017 | 6.83 → 0.31, 1.18 → 0.84, 12.05 → 8.19, 0.224 → 0.030 |
| Stop at step 4, resume to 8, against a run that never stopped (2a and 2b) | every logged loss at steps 1 to 8 equal to every digit | equal |
| A finished run started again; then `--steps 10` | exits at once; continues to step 10 and keeps `final-step000008.pt` | the same |
| End to end: 2a (with its baseline at step 2), the gate on its checkpoint, 2b from that checkpoint | runs; the gate reads `gate-baseline.json`, writes its margins and fails, as it should for a model trained 8 steps | runs |

Two checks do not depend on the language model:

| Check | Result |
|---|---|
| Mix sampler, 200,000 draws per mix | every bucket within 0.2 points of its share in 2a, 2b and 2b-old; Visual Genome and SAT get weight 0 in 2a and 2b; the two D7 shards add 38 records (40 rows, two repeated ids skipped); Bridge grounding keeps its share with and without the shards |
| Gate rule on made-up scores | a clear rise and a clear shuffled drop pass; a small VQAv2 rise, a small box rise, shuffled images not lower, no baseline, and a baseline on other questions all fail; the old absolute rule fails a model under 60% |

For the overfit check the small models train at higher learning rates than the real ones (1e-3), and their word table starts at a larger scale than usual, because at the usual scale an output head that never trains leaves a small random model almost no room to lower its text loss.

## What this cannot show yet

- Whether the full-size model fits and how fast it trains with real data. The pilot measured a stand-in of the same size; the first real job will print the peak memory and the speed.
- The step-0 tests of architecture.md, section 3.5, which need the real weights: strict loading, the language model's text loss through our code against the plain library's, and the vision features against the reference.
- Whether Granite's two unused marker tokens have sensible rows in its word table. They never trained, and the word table stays fixed, so the step-0 tests should look at their size.
- Multi-card training with FSDP. This script trains on one card.
- Whether 2,000 steps of stage 2a pass the new gate, and whether the ViT action head helps. A stage-2b run with `--vit-action-loss-weight 0` is the comparison, for later.
- Stage 3's memory and speed at full size, and whether the video loss falls on real latents. The debug run (`--video-debug-from`) checks the video loss before the real run.
- How long a full gate takes at the projector-only step. Greedy answers without a key-value cache are slow; we expect 10 to 20 minutes on a 71 GB GPU slice.
