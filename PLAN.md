# Plan

**Changed on 20 December 2026:** the brain is now a bigger model, Qwen3-VL-2B, and the whole model is about 2.6 billion parameters in place of about 460 million. Stage 2, the budgets and the table of our choices below have been updated. The reasons and the new cost estimate are in [docs/decisions.md](docs/decisions.md). Some other passages still give hours that were worked out for the smaller design, and each one says so.

This is the plan for the whole project, written after four rounds of research and review. Nothing in it has been run yet. Every hour, size and score in this file is an estimate until the first measurements come in, and it is labelled as one. Where this file and [docs/decisions.md](docs/decisions.md) disagree, the decisions file is right and this file should be fixed.

## What changed since the first draft

The first draft planned to train and test everything in LIBERO, a simulated robot arm with its own recorded demonstrations. Two things changed.

First, the training data is now real. We train on BridgeData V2, a public set of about 53,000 recordings of a small real robot arm doing kitchen-table tasks, each with a camera video, the arm's movements and, for most of them, a written instruction. We test in SimplerEnv, a simulator that rebuilds the same robot and the same kind of table, with a real photo of the lab pasted behind it, so a model trained on real video sees something familiar. This matters because there are ready-made "thinking" labels for this dataset, which stage 4 needs, and because a toy simulator turned out to be too easy to tell models apart.

Second, the way each idea is tested changed. The first draft retrained the whole model from the start for every idea, which the research priced at well over a thousand hours on large graphics cards. Now we train one **parent** model once. Every later idea is added as a short fine-tune, which means a short extra round of training that starts from the parent's weights. Each fine-tune has a **twin**: a second fine-tune that starts from the same parent, sees the same data in the same order, uses the same random noise and runs for the same number of steps, but leaves the idea out. Comparing the twins shows what the idea changed, and the plan needs about fifty times fewer hours on large graphics cards (an estimate).

## What every stage produces

1. **A note** in `notes/` that explains the idea in plain words, says what π1 did, says what we did, and says what we are unsure about.
2. **Code** that runs from one command.
3. **A picture** that shows the idea working or failing.
4. **A number**: usually the difference between the two twins on the fixed test, with a confidence interval, which is the range the difference could plausibly move within just by chance.

A stage is finished when all four exist and the note says plainly what the result cannot show.

## The fixed test

Every model is tested in the same way, so the numbers can be compared.

### What the robot is asked to do

The test happens in a simulator, so no real robot is needed. The core of it is four standard tasks that every published paper on this robot uses: put the spoon on the towel, put the carrot on the plate, stack the green block on the yellow block, and put the eggplant in the basket. Each task starts from 24 fixed layouts of the objects. The robot gets 60 steps, which is 12 seconds at five steps a second (120 steps for the eggplant). It succeeds only if the task is done at the last step.

On top of that we run:

- **The main comparison set:** 576 fixed starting layouts, made of the four standard tasks with the objects placed at random inside the usual area, plus our own tasks. Both twins are run from exactly the same 576 layouts, and we compare them layout by layout. Counting the layouts where one twin succeeds and the other fails is a much more sensitive test than comparing two averages. It can see a difference of about 10 percentage points between two models. It cannot reliably see a difference of 5 (an estimate from the research).
- **Chained tasks:** 14 short chains from the LADDER SimplerEnv-Long suite, such as "put everything on the plate" or "put everything except the eggplant on the plate". We record whether the chain finished and how many of its goals were done.
- **Extra tasks:** about 10 single-step tasks we build from objects the simulator already has, such as putting a new object on a familiar target, or picking the right object out of several.

### Two copies of the simulator, never mixed

There are two versions of this simulator. The four standard tasks run in the original SimplerEnv, because only that version can be compared with published tables. Everything else runs in a newer, faster copy of the same robot built on ManiSkill 3.0.1, which we can extend with new tasks. The two give slightly different numbers for the same model, so their results always go in separate columns and are never averaged together.

### Settings that are fixed before anything is trained

- The model looks at one camera and predicts the next eight small moves, then carries out four of them before looking again.
- Only the final checkpoint of each training run is tested. We never pick the best-looking checkpoint afterwards.
- No decision about training (how long, which setting) is made from test scores. Such decisions use the validation data or the separate practice tasks.
- Every episode's result is published, not just the averages.
- The camera cannot move while the real photo is in the background, because the photo only lines up from one viewpoint. Camera changes are tested only with the photo removed, and those results are labelled as less realistic.

### Practice tasks and test tasks are kept apart

Stage 5 needs the robot to practise in the simulator. Practice happens only on 8 practice tasks, only from layouts numbered 1100 and up, and never with objects that appear in the test. One committed list says which task is which, and the collection code refuses to run on a test task. Without this rule, a model could simply learn the test.

### Checking the test before trusting it

Before any of our models is tested, we check the testing pipeline on someone else's model. The public open-pi-zero model reports an average of 68.4% on the four standard tasks. First, its own testing script, run on our setup, must reproduce that within 6 points. Then our own testing code, run on the same model, must match that result within 3 points. If either step fails, the problem is in our setup, not in our models, and nothing else is tested until it is fixed.

### Why some published scores above 90% are not comparable with ours

Some recent papers report more than 90% on these same four tasks. Most of those use a much easier rule: the robot gets 1,200 steps (four minutes instead of twelve seconds), and an episode counts as a success the first moment the task is done, even if the robot then knocks the carrot off the plate. One small policy scored 94.8% after being trained on simulator demonstrations recorded next to the test itself. Under the standard rule we use, a good model trained only on BridgeData scores about 50 to 70%. So a score of 40% here is not "bad compared with 95%". It is a different test.

## The stages

Hours are given for two kinds of graphics card: a large one with 48 GB of memory, and a small one with 11 GB. All hours are estimates with a low and a high figure. "Steps" means rounds of training, and "batch" means how many examples the model sees in each round, so "5,000 steps at a batch of 256" means about 1.3 million examples.

### Stage 0: data, simulators and the pipeline check

- **What gets built:** the three cluster tests (below, under "What could block the plan"); the data downloaded and stored as ordinary image files; the thinking labels joined to the right recordings; the validation split and three whole scenes held out; both simulators running; a script that replays a recorded demonstration in the simulator; and the open-pi-zero pipeline check.
- **What you learn:** what a robot dataset contains (camera frames five times a second, an instruction, and actions written as small moves of the hand plus open or close), how a photo-backed simulator works, how much the test rules change a score, and why you reproduce someone else's number before trusting your own.
- **Twins:** none. This stage builds the test.
- **Picture:** one recorded demonstration as a strip of frames with its seven action values plotted underneath, next to the first frame the simulator draws.
- **Pass mark:** replaying recorded actions in the simulator follows the recorded hand path with a median error under 2 cm; the open-pi-zero model passes the two-step check above; and the label join matches at least 99.5% of recordings (expected from a sample).
- **Hardware and hours (estimate):** 10 to 30 hours on small cards, plus 3 to 8 hours on a large card for the public model, which is too big for 11 GB.
- **Later, if wanted:** the full sets of controlled changes (lighting, extra objects, reworded instructions, camera moves without the photo) and the long reserve chains, run once at the end.

### Stage 1: turning noise into motion

- **What gets built:** first, a two-dimensional toy that runs in minutes on a laptop: a dot has to get round an obstacle, and there are two equally good ways round. A flow-matching model and a plain "predict the answer" model both learn from examples of both ways. Then a tiny robot policy of about 36 million parameters (a small image network plus a small transformer) trained on BridgeData.
- **What you learn:** an action chunk, which is a short run of future moves predicted all at once; why predicting the average move fails when there are two good options (the average path goes straight into the obstacle); and flow matching, where the network starts from random noise and reshapes it into a sensible motion in about ten small steps.
- **Twins:** none in the usual sense. The toy compares flow matching with plain prediction on the same examples. The tiny policy is compared with the simplest possible baseline, "always predict the average action".
- **Picture:** the flow model's dots going round the obstacle both ways while the plain model's dots go into it, and an action chunk forming out of noise over ten steps on a real BridgeData frame.
- **Pass mark:** the tiny policy's error on held-out recordings beats the "average action" baseline. There is no simulator pass mark, because a policy this small is expected to score near zero in the simulator. Its simulator score is still run once, as a test of the testing code.
- **Hardware and hours (estimate):** 3 to 10 hours on a small card, for 5,000 steps at a batch of 256 plus testing.
- **Later, if wanted:** a second run that picks noise levels evenly instead of favouring the noisy end, to see why the published choice was made.

### Stage 2: the parent, a language model with an action network

- **What gets built:** the parent model. Its "brain" is Qwen3-VL-2B, a ready-made vision-language model of about 2.1 billion parameters, from the same family π1 started from. All 28 of its language layers are kept, so it can already write text. Its "hands" are an action network of about 0.45 billion parameters with one layer for each brain layer, laid out like a published model of the same size (arXiv 2610.19825), that reads the brain's internal state and produces motion by flow matching. With **knowledge insulation**, the action network can read the brain, but its training signal is blocked from flowing back into the brain. The brain still learns about motion, through a small extra output that predicts rough versions of the actions written as text-like symbols (FAST tokens, a published way of doing this). Before any long run, a pilot of a few hundred steps measures whether this fits in a 48 GB card and how fast it trains.
- **What you learn:** how a vision-language-action model is put together, and why you might protect the brain from the rough, noisy training signal of motor control.
- **Twins:** the parent (with knowledge insulation) against a plain twin without it. Both start from one shared 1,000-step warm-up in which the brain is frozen, and then share the data order, the noise and the number of steps.
- **Picture:** the model diagram; the test score after 1,000, 2,500 and 5,000 steps; and how well the brain still predicts ordinary text before and after training, for the plain twin and the insulated one. If insulation works as claimed, the insulated brain forgets less.
- **Pass mark:** the parent must score clearly above zero in the simulator. The working figure is about 15% (our choice), measured on the practice layouts and not on the test tasks, so that the test is not used to make decisions. It should also beat stage 1 on the main comparison set. Two models near zero cannot differ, so everything later depends on this. If it fails, the parent is trained for longer before anything is built on it, and how much longer is decided from validation loss and the practice tasks, never from test scores. This stage is the checkpoint for the whole plan.
- **Hardware and hours (estimate):** about 40 to 60 hours on a large card for each twin (5,000 steps at a batch of 256), so 80 to 120 for both, plus testing. Each run is longer than a single job is allowed to last, so saving and resuming must work first. If the large cards cannot be had for that long, the fallback is the first, smaller design (SmolVLM2-500M, about 460 million parameters in total), which was priced at 20 to 31 hours for both twins.
- **Later, if wanted:** continue the parent to the standard 20,000 steps, which wastes nothing because the learning rate stays constant after warm-up; and train two more parents with different random seeds.

### Stage 3: imagining the future

- **What gets built:** the action network is also trained to predict what the camera will see 1 and 2 seconds ahead. It does not predict raw pictures. A frozen, open video compressor (the Wan 2.1 compressor) squeezes each frame into a small grid of numbers, and the network predicts that grid, cut into 128 pieces. Video pieces may look at action pieces, but action pieces never look at video pieces, so at run time the video part can be switched off and the robot is no slower. The video loss has a fixed weight of 0.1 against the action loss. The brain stays frozen, because under knowledge insulation the video signal could not reach it anyway.
- **What you learn:** what a world model is, what a video compressor does, and how a one-way rule inside the network makes the imagination a teacher only.
- **Twins:** the video twin against a no-video twin. Both start from the parent and share about 300,000 frames that have been pre-compressed, the data order, the noise and 4,000 steps at a batch of 128.
- **Picture:** real future frames next to predicted ones, alongside the lazy guess "the future looks like now"; and the video loss plotted against how noisy the actions were, which shows whether the video part actually uses the actions.
- **Pass mark:** none for the comparison. This is one seed, and the research expects the faithful version to show little or no difference, because the published gains on this data came through a route that π1's design blocks. The checks must pass, though: with the video weight set to zero the result must match the no-video twin exactly, and switching video off at run time must leave the actions unchanged.
- **Hardware and hours (estimate):** **With the bigger brain the training in this stage moves to large cards, at an estimated 10 to 25 hours per fine-tune. The small-card figures that follow were worked out for the first, smaller design.** 9 to 44 hours on small cards (compressing the frames 0.3 to 21, training both twins 7 to 19, testing 2 to 4). If a large card is free, one extra twin lets the video signal reach the brain, because that is the route behind the published gains; its hours are not yet estimated.
- **Later, if wanted:** compress all frames instead of a subset; a no-video twin given the same extra computing time as the video twin, for a fairer comparison; predicting image features instead of compressed pixels.

### Stage 4: saying what you are about to do

- **What gets built:** before acting, the brain writes one short field, `Subtask:`, such as "pick up the spoon". It is refreshed every 4 steps, each time the robot looks again. During training the text is dropped at random half the time, so the same model also works without it. The labels come from the Embodied Chain-of-Thought project, which wrote them for this dataset with another AI model.
- **What you learn:** why writing down the next step might carry over to new situations better than the motion itself; where training labels like these come from and how reliable they are; and how to join two datasets that share no common key, by matching a fingerprint of the arm's motion.
- **Twins:** the text twin against a no-text twin. Both start from the stage-3 video model. The image encoder is frozen and the language layers train, because the brain has to learn to write. They share data, order, noise and 4,000 steps at a batch of 128.
- **Picture:** a simulator run with the model's written subtask under each frame; and bars for text on, text off, and the no-text twin.
- **Pass mark:** the written subtasks must match the held-out labels in at least 60% of cases, which shows the text is real before we ask whether it helps. All offline action measurements use the model's own decoded text, never the true labels, which would let it copy. The comparison itself has no pass mark (one seed). A "swap test", where we hand the model the wrong subtask and see whether it follows, is reported as a diagnostic.
- **Hardware and hours (estimate):** **With the bigger brain the training in this stage moves to large cards, at an estimated 10 to 25 hours per fine-tune. The small-card figures that follow were worked out for the first, smaller design.** 12 to 33 hours on small cards.
- **Later, if wanted:** a second, longer motion field ("move down and close the gripper"), closer to π1's motion-level thoughts.

### Stage 5: learning from good and bad attempts

- **What gets built:** first, about 2,400 practice runs in the simulator, on practice tasks only, keeping both successes and failures. Then a **value model**, the judge, which looks at a moment of a recording and estimates how long it will take to finish from there, with failure counted as very long. In this version it is a small head trained on stored features from the frozen brain, with the data split in two so that each half is scored by a judge that never saw it. From the value model, every action in the data gets a rank from 0 to 1 that says how much better than usual it did. The policy is given that rank as an extra input during training. At run time we ask for a high rank.
- **What you learn:** value ("how well will this go from here"), advantage ("this action did better than expected"), and how a model might end up better than the demonstrations it learned from without new experiments. Also why a judge can memorise whole episodes, and why the judge must never see the thinking text or the rough action tokens (both give away the action it is meant to judge).
- **Twins:** a policy trained with the real ranks against a twin trained with the ranks shuffled at random. Both start from the stage-4 text model and share everything else, including the practice runs.
- **Picture:** the value model's estimate over time for 10 successful and 10 failed runs; and success rate as the requested rank goes from 0 to 0.3, 0.6 and 0.9, with the shuffled twin's line beside it.
- **Pass mark:** a check before any training: the lengths of the recordings must vary enough to carry a signal, because the ranks come from how long things take. The value model must then tell held-out successes from failures better than chance, and must not do much better on runs it trained on than on runs it did not. The comparison has no pass mark (one seed).
- **Hardware and hours (estimate):** **With the bigger brain the training in this stage moves to large cards, at an estimated 10 to 25 hours per fine-tune. The small-card figures that follow were worked out for the first, smaller design.** 14 to 36 hours on small cards (practice runs 1 to 3, value model 5 to 13, policies 5 to 12, testing 3 to 8). The small-head value model may come in under this.
- **Later, if wanted:** the version closer to π1, where the judge learns both "how good is this moment" and "how good is this action" jointly with the policy; and the scripted recordings in BridgeData, if the judge needs more variety.

### Stage 6: eyes trained for acting

- **What gets built:** a ready-made image encoder (SigLIP 2, base size) is given 3,000 steps of extra training to predict robot actions from images, while being held close to its original self so it does not forget everything else. Then we freeze it and ask what its features know. A **probe** is a tiny network trained on top of a frozen encoder to see how well its features predict something, here the next robot moves on three scenes no model has seen. We probe five encoders: a random one, the original SigLIP 2, ours, DINOv2, and the encoder inside our brain. Finally, one small pair of policies tests whether any difference shows up in the simulator.
- **What you learn:** what "action-native" training means, why an encoder trained to match pictures with captions might miss what a hand needs (where things are, how far, which way round), and what a probe can and cannot show.
- **Twins:** the original encoder against the action-trained one, under identical probes; and the stage-1 tiny policy with each of the two encoders frozen inside it, sharing data, order, noise and 5,000 steps.
- **Picture:** a bar chart of probe error for the five encoders, and two bars for the small policies.
- **Pass mark:** none. This stage measures, it does not build on anything. It can show whether action training made the features better at predicting actions on scenes they never saw. It cannot say anything about π1's encoder, which was trained from scratch, and a win may be home advantage from training on pictures like the test ones.
- **Hardware and hours (estimate):** 10 to 29 hours on small cards, or the encoder training on a large card in 2 to 6 hours. It can run alongside stage 5.
- **Later, if wanted:** an encoder trained from scratch, as π1 did, which is expected to lose at our size; and a full model built on our encoder.

### Stage 7: putting it together, honestly

- **What gets built:** no new idea. The last model in the chain (parent, then video, then text, then ranks) is compared against a **control chain**: the parent continued for the same number of fine-tuning steps with nothing added. Optionally, both are also tested on a different simulated robot (the Google Robot) that never appeared in training.
- **What you learn:** how to read a chain of small results, why gains from separate pieces need not add up, why small gains need many test episodes, and how to report the pieces that did not help.
- **Twins:** the final model against the control chain. They share the parent and the total number of fine-tuning steps.
- **Picture:** a staircase from the parent to each added idea, with the control chain beside it and a confidence interval on every step.
- **Pass mark:** none. The result is the write-up. The unseen robot is expected to score near zero; it is reported as a curiosity, along with how often the gripper at least grasped the object.
- **Hardware and hours (estimate):** **With the bigger brain the training in this stage moves to large cards, at an estimated 10 to 25 hours per fine-tune. The small-card figures that follow were worked out for the first, smaller design.** 20 to 56 hours on small cards (8 to 20 training, 12 to 36 testing, including the optional unseen robot).
- **Later, if wanted:** a leave-one-out table, where each idea is removed from the full model in turn; three seeds of the full model; a short fine-tune on the unseen robot's own data.

## The honest limit of this approach

Adding an idea as a short fine-tune to a model that has already learned answers a different question from training with the idea from the start. π1 trained everything together from the beginning. An idea added late may matter less, because the model's way of seeing the world has already formed. So when a fine-tuned idea shows no difference, that is weaker evidence against the idea than a no-difference result from full training would be.

The stages are also chained. The text twins sit on top of the video model, and the rank twins on top of the text model, so each result means "given everything earlier", not "this idea alone".

Finally, each twin is trained once, with one random seed. Training the same model twice with different seeds gives slightly different results, and on this test that spread can be as large as the effects we hope to see. One seed supports the statement "these two trained models differ by this much". It does not support "this idea helps". Every note uses the first wording.

## Three budgets side by side

| | Learning track (the plan) | Minimum credible comparison (optional) | Full research version (not planned) |
|---|---|---|---|
| What it adds | One parent, each idea as a short fine-tune beside a twin, one seed | The parent trained to full length plus two more parents with different seeds, and twins on each for three ideas only: video, text and ranks | Every stage trained from the start, three seeds each, the from-scratch image encoder, a leave-one-out table |
| Hours on a 48 GB card (estimate) | roughly 160 to 330 | not re-priced | not re-priced |
| Hours on an 11 GB card (estimate) | not re-estimated, smaller than before | not re-priced | not re-priced |
| What it lets us claim | "These two trained models differ by this much", with a confidence interval, meaningful from about 10 points. Each idea shown working or failing, with diagnostics. | Effects that have the same sign across three parents, detectable from about 5 points. Still only about "added as a fine-tune". | Claims about each piece of the recipe, at this small size. |

These hours changed on 20 December 2026, when the brain was changed to a bigger one. With the first, smaller design the three tracks were priced at 23 to 45, 138 to 235 and 1,600 to 3,000 hours on a 48 GB card, plus 85 to 255, 320 to 910 and 200 to 1,100 hours on an 11 GB card. How the new figure was worked out is in [docs/decisions.md](docs/decisions.md), section 1.

The learning track is not a detour. Its parent is the first quarter of a full-length run and can be continued later with nothing wasted. Whether to go on to the minimum credible comparison is decided after stage 3. The calendar is likely to be set less by graphics-card hours than by the time it takes to write and debug the code, which the research estimates at about 6,300 new lines across all stages.

## The first eight weeks

Each week should end with a note or a section of one, a picture and a number. No dates are given, because nothing has been measured yet. This is the fast path. On a slow path, with long queues or one debugging loop per stage, each item from week 3 onwards slips by one to three weeks (an estimate).

| Week | Note | Picture | Number |
|---|---|---|---|
| 1 | A "cluster facts" box for the stage-0 note: disk space, downloads, whether the simulator can draw, queue waits | The first frame the simulator draws (carrot on plate, arm over the real photo), or the exact error if it failed | Disk space allowed; can the simulator draw, yes or no; how long a short job waits for a large card; how many recordings the label join matched |
| 2 | Stage-0 note draft, "How do you test a robot brain without a robot?", and the toy section of stage 1 | A demonstration strip with its seven action values; the two-dimensional toy, flow going round the obstacle both ways and plain prediction going into it | Replaying recorded actions in the simulator: median hand-position error (pass under 2 cm) |
| 3 | Stage-1 note, "Turning noise into motion" | An action chunk forming from noise over ten steps on a real frame | The open-pi-zero reproduction against 68.4%; the tiny policy's held-out error against the "average action" baseline |
| 4 | Stage-1 results; stage-2 note draft (how the model is built, and knowledge insulation) | A grid of stage-1 simulator frames, each labelled with how it failed | The tiny policy's score on the four standard tasks (expected 0 to 30%, an estimate); how many examples per second the parent trains at |
| 5 | Stage-2 note, "Giving the robot a language model, and protecting it" | Score against training steps; the brain's text loss before and after, plain against insulated | The parent's score on the four standard tasks; insulated against plain on the main comparison set |
| 6 | Stage-3 note draft: what a video compressor does | BridgeData frames squeezed and rebuilt by the compressor (is the spoon still visible?) | How faithfully 200 frames are rebuilt; how big and how slow the compressed cache is |
| 7 | Stage-3 note, "Imagining the future to act better" | Real against predicted frames 1 and 2 seconds ahead, next to the "looks like now" guess | Video twin against no-video twin on the main comparison set, with its confidence interval |
| 8 | Stage-4 note, "Saying what you are about to do" | A simulator run with the written subtask under each frame | How often the subtask matches the label; how often the model follows a swapped subtask; text on against text off |

After week 8, on the fast path, stage 5 takes about weeks 9 to 11, stage 6 about weeks 11 to 12 (it can run at the same time as stage 5), and stage 7 about weeks 12 to 14. These are estimates, not promises.

## Things the paper does not say, and our choices

Each choice is flagged by where it came from: **from a source** (a published value for this exact setting or data), **copied from a different model** (a published value from a related model), or **our choice**.

| What | What the π1 report says | Our choice | Where it came from |
|---|---|---|---|
| The language model | 8 billion parameters, started from a text-only Qwen3 model | Qwen3-VL-2B, a ready-made vision-language model from the same family, with all 28 language layers kept | Copied from a different model (arXiv 2610.19825, starVLA) |
| The image encoder | Trained from scratch with action goals | The ready-made encoder inside Qwen3-VL-2B; stage 6 tests action training on a copy of SigLIP 2 | Our choice |
| Cameras and memory | Several cameras, plus the last five seconds | One fixed camera, current frame only, at its own 256 pixels | Our choice, forced by the data |
| Size of the action network | Not given | 28 layers, width 1,024, about 0.45 billion parameters | Copied from a different model (arXiv 2610.19825) |
| Length of an action chunk | Not given | Predict 8 moves (1.6 seconds), carry out 4, then look again | Our choice, following published setups for this robot |
| Flow steps when running | Not given | 10 | Copied from a different model (open-pi-zero, SmolVLA) |
| The rough action tokens | Used, tokenizer not named | The FAST tokenizer with 1,024 symbols, predicted by a small separate output on the brain | Copied from a different model (FAST), with our own simplification |
| Training data mixed in to protect the brain | The knowledge insulation paper also trains on web image and text data | None: robot data only | Our choice |
| Training length | Not given | The parent: 5,000 steps at a batch of 256. Each twin: 4,000 steps at a batch of 128 | Our choice |
| How far ahead the video prediction looks | A figure suggests about two future steps | Frames 5 and 10 steps ahead (1 and 2 seconds) | Our choice |
| Which video compressor | A frozen Wan compressor, version not given | Wan 2.1, applied to single frames at 256 pixels | Our choice, following a published comparison |
| Weight of the video loss against the action loss | Not given | 0.1, fixed | Copied from a different model (published video-and-action papers on this robot) |
| The video noise schedule | "Heavily skewed towards noise", no numbers | A fixed shift towards high noise | Copied from a different model (an open video-and-action model in LeRobot) |
| Where the thinking text comes from | Not given | Labels from the Embodied Chain-of-Thought project, joined to our recordings by a motion fingerprint | From a source |
| What the thinking text says | A task-level plan every second or two, and a motion-level thought about four times a second | One `Subtask:` field, refreshed every 4 steps | Our choice |
| How often the text is dropped in training | Not given | Half the time | Copied from a different model (ECoT-Lite) |
| The reward for the judge | Not given | Minus one per step, a large penalty for failure, no discounting of the future | Copied from a different model (π\*0.6) |
| What the judge sees | Reportedly the same as the policy | Image, instruction and robot state only; never the thinking text or rough action tokens | Our choice |
| Where the rank goes in | In the model's input, next to the prompt | Added to the action network's inputs, starting at zero so the first step changes nothing | Our choice |
| The rank asked for at run time | A figure shows 0.9 | Tested at 0, 0.3, 0.6 and 0.9; the default is picked on practice tasks only | From a source (the figure), then our choice |
| Loss weights for the image encoder | Not given | Action matching 1, action prediction 0.25, staying close to the original 1 | Our choice |

## What could block the plan

### Three untested facts about the compute cluster

These are tested on day one, before anything large is downloaded.

1. **Can the simulator draw images on machines with no screen?** Both simulators need the same graphics driver, so if this fails, all simulator testing is blocked. Fallbacks, in order: fix the driver configuration by hand; run the simulator inside a container; try the large-card machines, whose drivers may differ; test on a rented graphics card (roughly $10 to $80 for the whole learning track, an estimate from unverified prices); and, last, switch to a different simulator. Switching to LIBERO would lose the real data, its thinking labels and the matching simulator, and would cost a re-plan of two to four weeks (an estimate). While this is being solved, stages 1 and 2 can continue using offline measures.
2. **How much disk space is allowed?** The learning track needs about 60 to 70 GB (an estimate). If less is available, frames are decoded from the compressed videos while training instead of stored, fewer frames are pre-compressed for stage 3, and the stage-6 probes use fewer frames.
3. **Can the graphics-card machines download from the internet?** If not, downloads run on the login machine in pieces. This changes the workflow, not the plan.

### Three early measurements that decide which version of the plan runs

- **How long the queue for large cards is.** If a short test job waits more than about two days, the parent is trained on a smaller share of a large card (slower, two to four extra days, an estimate) or, failing that, the plan falls back to the first, smaller design, which can train on 11 GB cards.
- **Whether the 2.6 billion parameter model trains inside a 48 GB card, and how fast.** Training every weight needs an estimated 35 to 45 GB for the weights and the optimiser alone, so it will need a memory-saving trick, such as recomputing activations or training small adapters on the brain. A pilot of a few hundred steps decides which, and gives the first real speed figure.
- **Whether the model can be run for testing on an 11 GB card.** If not, simulator testing also needs the large cards.

### Other risks

| Problem | Early sign | Fallback |
|---|---|---|
| The parent is too weak to compare against, near zero | Validation loss looks fine but test scores stay low | Work through a debugging checklist (gripper sign, rotation conversion, scaling of actions); train longer. Freezing the image encoder, which the 11 GB fallback needs, is known to cost a large share of the score. If the parent stays under about 10% even after 10,000 steps, later twins are judged on offline measures, and the notes say so. As a last resort, BridgeData could be joined by a second robot dataset, which would cost the unseen-robot test. |
| Traps in the reference code: it builds a randomly started model by default; it multiplies the inputs by a scale the language model was never trained with; it freezes the last layer and output head the brain needs to write text; and it reuses one memory cache that gets changed in place | Each has its own test before any long run | Load the real starting weights and check them at step 0; set the scale to 1; unfreeze the layers needed for text; give each reader its own copy of the cache |
| The cut-down brain cannot write usable text | The text pilot | Keep all 32 layers, at about 25% more computing per step (an estimate) |
| The test is too noisy to see small effects | Confidence intervals wider than the differences | Report "no difference larger than this was detected", never "no difference"; the minimum credible comparison is the remedy |
| Training jobs are cut off by the cluster's time limit, or resuming has a bug | A jump in the loss at the resume step | Save everything, including the data position and random state, every hour or two; test resuming on purpose in stage 1 |
| Loading data is too slow and the card sits idle | The card is busy less than 60% of the time in the pilot | Frames are decoded once and stored as images in advance; use more loading workers |
| The judge memorises episodes | It scores training runs much better than held-out ones | Frozen brain, early stopping, and the two-halves split in which each half is judged by a model that never saw it |
| Practice in the simulator inflates test scores | A jump on the standard tasks after stage 5 that the other test tasks do not show | The strict practice and test split; models that saw simulator data are reported separately |
| The label join goes wrong, so text is attached to the wrong recording | More than 0.5% unmatched, or text changing a frame early or late | Make the join strict: equal lengths, a perfect motion match, each label used once. Unmatched recordings are dropped |
| Licences | Not applicable | The simulator's photos and objects have conflicting licence statements, and one label set has no licence. None of these files is committed here. The repository holds only scripts that download and join them |

## Plan of learning notes

Every note is written for a reader who knows roughly what a language model is and nothing more. Each one has the same four parts: the idea in plain words, what π1 did, what we did, and what we are unsure about.

### Note 0: "The big picture" (written)

What π1 is and why it is built the way it is. See [notes/00-the-big-picture.md](notes/00-the-big-picture.md).

### Note for stage 0: "How do you test a robot brain without a robot?"

- **Ideas:** what a robot dataset holds; how a simulator with a real photo pasted behind it works; why the step limit and the success rule move published scores by tens of points; why a few hundred test episodes can only tell apart models that differ by a lot; why you reproduce someone else's number first.
- **Picture:** a demonstration strip with its action plot, next to a simulator frame.
- **Questions to argue about:** Is a photo-backed simulator a fair test for a model trained on real video, when a simple model trained on real data scored 0% in it? Should anyone report "succeeded at some point", and if so, where?

### Note for stage 1: "Turning noise into motion"

- **Ideas:** action chunks; why predicting the average fails when there are two good options; flow matching as reshaping noise into motion in a few steps; why the noise levels you train on matter; why low error on recordings does not mean success in the simulator.
- **Picture:** the obstacle toy, and a chunk forming from noise over ten steps.
- **Questions to argue about:** Why not just predict the average action? Is error on held-out recordings a useful stand-in for task success?

### Note for stage 2: "Giving the robot a language model, and protecting it"

- **Ideas:** a vision-language model is an image encoder feeding a language model; the action network is a small second network that reads the brain; rough action tokens let the brain learn about motion in its own format; knowledge insulation as a one-way street; why boring training details such as shuffling and scaling can matter more than the design.
- **Picture:** the model diagram, and the brain's text loss before and after training, plain against insulated.
- **Questions to argue about:** If insulation stops the action signal reaching the brain, how does the brain learn anything about robots? Is a half-billion-parameter model's general knowledge worth protecting when we train on one robot dataset?

### Note for stage 3: "Imagining the future to act better"

- **Ideas:** a video compressor squeezes a picture into a small grid of numbers; predicting that grid 1 and 2 seconds ahead; the one-way rule that makes the imagination free at run time; why the video part is trained mostly on noisy inputs, which forces it to use the actions; why a fair comparison would also give the plain twin the same extra computing.
- **Picture:** real against predicted future frames, and the twins' bars.
- **Questions to argue about:** If the actions never see the predicted video, by what route can predicting video change the actions? Would predicting image features be a better target than compressed pixels?

### Note for stage 4: "Saying what you are about to do"

- **Ideas:** subtask text and motion text; where the labels come from (another AI wrote them, and their quality varies); joining two datasets with no shared key by a motion fingerprint; dropping text in training so one model works with or without it; why words might carry over to new situations better than raw motions.
- **Picture:** a simulator run with the written subtask under each frame.
- **Questions to argue about:** Is a label written by a model that sometimes never saw the picture worth learning from? Should thinking help on short pick-and-place tasks at all, or only on chains?

### Note for stage 5: "Learning from good and bad attempts"

- **Ideas:** value as "how long until done from here", with failure counted as very long; advantage as "this action did better than expected"; the rank as a dial you set at run time; a judge can memorise episodes, and splitting the data stops it marking its own homework; practising in the same scenes as the test inflates scores.
- **Picture:** success against the requested rank, with the shuffled twin's line.
- **Questions to argue about:** Can you do better than your demonstrations using only stored data? On data that is almost all successes, is "faster" the same as "better"?

### Note for stage 6: "Eyes trained for acting"

- **Ideas:** an encoder trained on captions may miss where, how far and which way round; contrastive learning, which pulls matching pairs together and pushes others apart, here with images and action chunks as the pairs; probes as a way of asking what frozen features know; published differences between encoders shrink a lot once the encoder is fine-tuned inside a policy; a win on BridgeData pictures may be home advantage.
- **Picture:** the probe bar chart.
- **Questions to argue about:** If fine-tuning erases differences between encoders, does the encoder matter? What result would count as evidence for "action-native" rather than "trained on the same kind of pictures"?

### Note for stage 7: "Putting it together, honestly"

- **Ideas:** reading a chain of fine-tunes against a control chain; paired tests and confidence intervals, with the rules fixed before looking; why small gains need many test episodes; what this track could not show, and what the larger budgets would add; reporting what did not help.
- **Picture:** the staircase plot, with the control chain beside it.
- **Questions to argue about:** Should gains from separate pieces add up when combined? What would convince a sceptic that our numbers are not tuned to the test?

## Open choices

Each has a default, so that work is never blocked.

| Choice | Default |
|---|---|
| Licence for the code | Apache-2.0, the same as LeRobot, which this builds on |
| Add a second robot dataset | No. BridgeData only, which also keeps the Google Robot unseen |
| Go on to the minimum credible comparison after the learning track | Decide after stage 3 |
| Finish on a real arm | Decide after stage 5 |
| Keep 16 language layers or all 32 | 16, unless the text pilot shows they cannot write usable text |
| Keep knowledge insulation on after stage 2 | On, as in π1, even if it costs a few points; the gap is reported |
| Run the extra stage-3 twin that lets video reach the brain | Yes, if a large card is free |
| Test on the unseen Google Robot in stage 7 | Yes, reported as a curiosity |
