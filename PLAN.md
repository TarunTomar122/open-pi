# Plan

**Changed on 24 December 2026:** v1 now has its own stage 4. It continues stage 3 from its full checkpoint at step 20,800 and adds reasoning, the value expert and best-of-N action choice, up to step 30,000. This is an exception to the "no bolt-ons" rule, for v1 only; v2 still trains every piece together from its own stage 2a ([docs/decisions.md](docs/decisions.md), section 18).

**Changed again on 21 December 2026:** no bolt-ons. Stage 4 is now π1's full reasoning stack and stage 5 a value expert trained with the policy, and both join the joint run from the stage-2a checkpoint instead of being fine-tunes. The work runs twice: v1, Bridge only, now; v2, the full π1-style run with broad robot data and visual memory, after the preparation ([docs/decisions.md](docs/decisions.md), sections 10 to 17).

**Changed on 21 December 2026:** stage 3 is the stage-2b run again with video prediction added, as in π1, instead of a fine-tune on top of stage 2 ([docs/decisions.md](docs/decisions.md), section 9).

**Changed on 20 December 2026:** stage 2 is now one base model in which a text-only language model (Qwen3-1.7B-Base) learns to see through a pretrained SigLIP 2 vision encoder and to act through an action expert, about 2.5 billion parameters in all. The old stage 6 is merged into stage 2 and the old stage 7 is now stage 6. Each stage now trains one model, with no control runs for now. Stage 2 aims for the highest score we can reach, and the budgets and the timeline are re-priced in days from the speed measured in the stage-0 pilot, which also showed that testing fits on 11 GB cards. The reasons are in [docs/decisions.md](docs/decisions.md).

This is the plan for the whole project. Only the stage-1 toy and a memory and speed pilot have been run. Every other time, size and score in this file is an estimate until it is measured, and it is labelled as one. Where this file and [docs/decisions.md](docs/decisions.md) disagree, the decisions file is right and this file should be fixed.

## How the plan works

We train on BridgeData V2, a public set of about 53,000 recordings of a small real robot arm doing kitchen-table tasks, each with a camera video, the arm's movements and, for most of them, a written instruction. v2 adds other robots (below). We test in SimplerEnv, a simulator that rebuilds the same robot and the same kind of table, with a real photo of the lab pasted behind it. The "thinking" labels stage 4 needs do not exist in the form π1 uses, so we write our own and publish them.

Stage 2 trains one **base model**. Nothing after it is bolted on: as in π1, each later idea (video, reasoning, the value expert, and in v2 visual memory) trains inside one joint run that starts from the same stage-2a checkpoint. We measure an idea in two ways, as π1 did: by switching it off at test time in the same model (reasoning off, quality level q = 0, history off), or against a run trained without it (plain 2b against 2b plus video).

A switch at test time shows how much the trained model relies on an idea. It cannot show what training with the idea did to the rest of the model; only a separately trained run shows that, and each run is one seed, so small differences stay within chance.

## v1 and v2

We run the recipe twice. In the user's words (spelling tidied): "what if we do this preparation and run our 2b and other stages in parallel, and when prep is done we go back and restart with the lessons?"

- **v1, now: Bridge-only robot data.** Plain 2b, then 2b plus video (stage 3), then stage 4, which continues stage 3 with reasoning and the value expert. It tests the recipe end to end, measures speed and memory, and its checkpoints collect the simulator practice runs that v2's value expert needs.
- **The preparation, in parallel:** our reasoning dataset (stage 4), the chained Bridge sessions and visual memory, the broad robot data, the simulator long demos, and the long-task test.
- **v2, after the preparation:** the full π1-style joint run from the same stage-2a checkpoint, with v1's lessons: broad data, visual memory, video, reasoning and the value expert together from the first step. Stage 2a carries over because it never sees robot actions, and the new history embedding is zero for the current frame, so v2 starts exactly where 2a ended.
- **Gating:** before v2, or any other new big stage, a research round, then a pilot, then the user's go; if the user is asleep, we go ahead after the pilot and report.
- **Cost, honestly:** v2 is several times bigger than every estimate in this file, which priced a single-frame, Bridge-only model. Six frames, reasoning text and a third expert give roughly 4 to 8 times the cost of a 2b step by our arithmetic, unmeasured; the v2 pilot measures it.

The reasons are in [docs/decisions.md](docs/decisions.md), sections 10 to 17.

## What every stage produces

1. **A note** in `notes/` that explains the idea in plain words, says what π1 did, says what we did, and says what we are unsure about.
2. **Code** that runs from one command, in the stage's folder under `stages/`.
3. **A picture** that shows the idea working or failing.
4. **A number**: the new checkpoint's score next to the previous checkpoint's, on the same starting states, with a confidence interval, which is the range the difference could plausibly move within just by chance.

A stage is finished when all four exist and the note says plainly what the result cannot show. The logging every training run must write is listed in [docs/decisions.md](docs/decisions.md), section 4.

## The fixed test

Every model is tested in the same way, so the numbers can be compared. The full rules are in [docs/evaluation.md](docs/evaluation.md).

### What the robot is asked to do

The core of the test is four standard tasks that every published paper on this robot uses: put the spoon on the towel, put the carrot on the plate, stack the green block on the yellow block, and put the eggplant in the basket. Each task starts from 24 fixed layouts of the objects. The robot gets 60 steps, which is 12 seconds at five steps a second (120 steps for the eggplant). It succeeds only if the task is done at the last step.

On top of that we run:

- **The main comparison set:** 576 fixed starting layouts, made of the four standard tasks with the objects placed at random inside the usual area, plus our own tasks. Each new checkpoint and the previous one are run from exactly the same 576 layouts and compared layout by layout. Counting the layouts where one succeeds and the other fails is a much more sensitive test than comparing two averages. It can see a difference of about 10 percentage points. It cannot reliably see a difference of 5 (an estimate from the research).
- **An instruction check:** a few scenes where the same layout is run with different instructions, such as "put the carrot on the plate" and "put the carrot on the towel" with both targets present. It checks that the model follows the words. It is needed because SimVLA 2.0 scores 91.7% on the standard tasks with no language model at all, which suggests that those tasks barely test language.
- **Chained tasks:** 14 short chains from the LADDER SimplerEnv-Long suite, such as "put everything on the plate". We record whether the chain finished and how many of its goals were done.
- **The long-task test:** about 40 longer tasks (chains, memory, recovery, language and distractors) on 24 layouts with 3 seeds each, built for v2, because the standard tasks cannot show what memory, thinking and chains add ([docs/evaluation.md](docs/evaluation.md), section 4.10).
- **Extra tasks:** about 10 single-step tasks we build from objects the simulator already has.

### Two copies of the simulator, never mixed

The four standard tasks run in the original SimplerEnv, because only that version can be compared with published tables. Everything else runs in a newer, faster copy of the same robot built on ManiSkill 3.0.1, which we can extend with new tasks. The two give slightly different numbers for the same model, so their results always go in separate columns and are never averaged together.

### Rules

- The model looks at one camera. How many moves it predicts, how many it carries out before looking again, and whether overlapping predictions are blended are chosen once in stage 2 on practice layouts, then fixed before any test score of our base model is taken.
- No decision about training (how long, which setting, which checkpoint) is made from test scores. Such decisions use the validation data or the separate practice layouts.
- Every episode's result is published, not just the averages.
- The camera cannot move while the real photo is in the background, because the photo only lines up from one viewpoint. Camera changes are tested only with the photo removed, and those results are labelled as less realistic.

### Practice tasks and test tasks are kept apart

Tuning happens only on 8 practice tasks, on layouts numbered 1000 to 1099. Stage 5 collects practice runs only on the same tasks, from layouts numbered 1100 and up, and never with objects that appear in the test. One committed list says which task is which, and the collection code refuses to run on a test task. Without this rule, a model could simply learn the test.

### Checking the test before trusting it

Before any of our models is tested, we check the testing pipeline on someone else's model. The public open-pi-zero model reports an average of 68.4% on the four standard tasks. First, its own testing script, run on our setup, must reproduce that within 6 points. Then our own testing code, run on the same model, must match that result within 3 points. If either step fails, the problem is in our setup, and nothing else is tested until it is fixed.

### Why some published scores above 90% are not comparable with ours

Some papers report more than 90% on these same four tasks. Many use a much easier rule: the robot gets 1,200 steps, and an episode counts as a success the first moment the task is done, even if the robot then knocks the carrot off the plate. SimVLA 2.0 reports 91.7%, but its code patches the simulator, switching the arm to absolute hand positions and moving the camera and robot pose of the eggplant scene. Under the standard rule we use, a good model trained only on BridgeData scores about 50 to 70%.

## The stages

"Steps" means rounds of training, and "batch" means how many examples the model sees in each round, so "5,000 steps at a batch of 256" means about 1.3 million examples. Cards are described by memory: a 48 GB card and an 11 GB card. Times for stage 2 and later are worked out from the pilot's speeds, which were measured on a stand-in of the same size with random data, so real training will be somewhat slower.

### Stage 0: set the table

- **What gets built:** the three cluster tests (below, under "What could block the plan"); the data downloaded and stored as ordinary image files; the thinking labels joined to the right recordings; the validation split and three whole scenes held out; both simulators running; a script that replays a recorded demonstration in the simulator; the open-pi-zero pipeline check; and a memory and speed pilot for the stage-2 model. The pilot has run on a stand-in of the same size: everything trains on one 48 GB card when activations are recomputed, at 15.7 examples a second, and the model can be run for testing on an 11 GB card. Still open: the speed on four cards, an 8-bit optimiser, real data loading, and the new vision encoder.
- **What you learn:** what a robot dataset contains, how a photo-backed simulator works, how much the test rules change a score, and why you reproduce someone else's number before trusting your own.
- **Picture:** one recorded demonstration as a strip of frames with its seven action values plotted underneath, next to the first frame the simulator draws.
- **Pass mark:** replaying recorded actions in the simulator follows the recorded hand path with a median error under 2 cm; the open-pi-zero model passes the two-step check above; and the label join matches at least 99.5% of recordings (expected from a sample).
- **Time (estimate):** 10 to 30 hours on 11 GB cards, plus about half a day on a 48 GB card for the public model, which is too big for 11 GB.

### Stage 1: turning noise into motion

- **What gets built:** first, a two-dimensional toy: a dot has to get round an obstacle, and there are two equally good ways round. A flow-matching model and a plain "predict the answer" model both learn from examples of both ways. This toy is done. Next, a tiny robot policy of about 36 million parameters trained on BridgeData.
- **What you learn:** an action chunk, which is a short run of future moves predicted all at once; why predicting the average move fails when there are two good options; and flow matching, where the network starts from random noise and reshapes it into a sensible motion in about ten small steps.
- **Picture:** the flow model's dots going round the obstacle both ways while the plain model's dots go into it, and an action chunk forming out of noise over ten steps on a real BridgeData frame.
- **Pass mark:** the tiny policy's error on held-out recordings beats the "always predict the average action" baseline. There is no simulator pass mark, because a policy this small is expected to score near zero. Its simulator score is still run once, as a test of the testing code.
- **Time (estimate):** 3 to 10 hours on an 11 GB card, for 5,000 steps at a batch of 256 plus testing.

### Stage 2: the base model, a text-only language model learns to see and act

- **What gets built:** one model with four parts. The **language model** is Qwen3-1.7B-Base, a model of 1.7 billion parameters that has only ever read text. The **vision encoder** is SigLIP 2 (large, 256-pixel version, about 0.3 billion parameters), already trained to match pictures with captions. A new **projector** turns its output into 64 tokens per frame that the language model can read. The **action expert** is a network of about 0.44 billion parameters, with one layer for each language-model layer, that reads the language model's internal state and produces motion by flow matching. With **knowledge insulation**, the action expert can read the language model, but its training signal is stopped from flowing back. The language model still learns about motion, through a small extra output that predicts rough versions of the actions written as text-like symbols (FAST tokens). The vision encoder is fine-tuned with the action losses at a low learning rate, and a small extra head on it predicts the actions straight from the picture, as π1 does: our small version of π1's "action-native" vision. The whole model is about 2.5 billion parameters.
- **Data:** all language-labelled Bridge training episodes, plus about 0.9 million image-and-text examples, so the language model learns to read images and keeps its text ability. About half are grounding questions, whose answer is a place in the picture: 250,000 built from our own Bridge frames (which objects are there, a box around a named object, a point on the gripper, and the path the gripper will take next), a set we are growing to about 2 million, and 200,000 boxes and points on everyday photos from Visual Genome. The rest are spatial questions (SAT, VSR, CLEVR), general picture questions (VQAv2, A-OKVQA, Visual7W) and 200,000 long picture descriptions (Localized Narratives). Since 21 December the training mix leaves out Visual Genome and SAT, and robot scenes make up 60% of the image-text examples in robot training: 40% Bridge grounding and 20% other robot and simulated scenes. Boxes and points are written as ordinary numbers, for example `[371, 609, 465, 762]`. Every model we read about that taught a text-only language model to see used about a million examples or more; 100,000, our first plan, would have been seen about 25 times over.
- **How it trains, in two parts, following π1's joint recipe** ([docs/decisions.md](docs/decisions.md), section 8). π1 has no image-text-only phase: vision and action learn together. We keep one short step first, because our language model and data are small. **Stage 2a, connecting:** 2,000 steps of image-text data alone, with the vision encoder fixed; for the first 400 steps only the projector learns, and then we score the model, so we know what the projector alone can do. Then a gate on questions it never trained on: the model must do clearly worse when the pictures are shuffled, which shows it is really looking, and its VQAv2 answers and its boxes on Bridge objects must both be clearly better than the projector-only scores. **Stage 2b, the joint run:** robot data and image-text data train together from the first step, the image-text at a small weight (0.1) on every step. The vision encoder starts learning after 300 steps, so its first lessons come from actions, and the language model after 1,000, each with a gentle ramp in learning rate. If the 2a scores drop by more than 5 points, the image-text weight goes up to 0.3. Details are in [docs/architecture.md](docs/architecture.md), section 6.
- **The goal:** the highest score we can reach on the standard tasks. The work goes in three steps.
  1. A first run of 5,000 steps of stage 2b. Go/no-go: it should reach about 15% (our choice) on the practice layouts, never the test tasks. If it falls short, we debug and train longer.
  2. The cheap levers, each chosen on the practice layouts: re-planning after every step, blending overlapping chunks, chunk length, image augmentation (random crops and colour changes, for the gap between real and simulated images), and careful action normalisation.
  3. The same run continues to 20,000 to 50,000 steps or more, with practice-layout scores checked along the way. Nothing is wasted, because the learning rate stays constant after the warm-up. The checkpoint that goes forward is chosen from validation loss and practice layouts.
- **What you learn:** how a vision-language-action model is put together; how a language model that has only read text learns to read images; why you might protect it from the rough training signal of motor control; and how much the boring settings matter.
- **Picture:** the model diagram; practice-layout score against training steps; sample frames with the predicted action chunk drawn against the true one; and simulator clips from each saved checkpoint.
- **Pass mark:** the stage-2a gate above, before any robot training, and the go/no-go check.
- **Time:** stage 2a takes about 2.5 to 4.5 hours on a 71 GB GPU slice per language model, at most about 9 hours on one 48 GB card. For stage 2b, on one 48 GB card at the pilot's 15.7 examples a second, about 23 hours of robot training for 5,000 steps, 3.8 days for 20,000, and 9.4 days for 50,000 (measured on a stand-in with random data; real training will be somewhat slower), plus an estimated 30% to 100% for the image-text batch on every step. Four cards have not been measured; if they are about 3.5 times faster, as we guess, 50,000 steps take about 2.7 days. Training uses as many 48 GB cards as we can fairly get, up to four on one machine, with sharded training (FSDP) and chained jobs that resume across the two-day job limit. Our rough guess for the final score is 40 to 60%, unmeasured.

### Stage 3: imagining the future

- **What gets built:** the stage-2b run again, with video prediction added, as π1 does it (section 3.3 of its report). Its action expert also learns to predict what the camera will see 1 and 2 seconds ahead. It does not predict raw pictures: a frozen, open video compressor (the Wan 2.1 compressor) squeezes each frame into a small grid of numbers, and the expert predicts that grid, cut into 128 pieces, in the same pass in which it predicts the actions, by the same flow-matching method. Video pieces may look at action pieces, but action pieces never look at video pieces, so at run time the video part is switched off and the robot is no slower. The video part trains mostly on very noisy pictures, so it has to work out the motion rather than polish a frame, and a second loss from a recent paper (self-flow) keeps its inner features meaningful. The video loss has a fixed weight of 0.1 against the action loss.
- **What stays the same:** the starting checkpoint (the same stage-2a checkpoint), the seed, the data and its order, and the number of steps. Knowledge insulation keeps the video signal out of the language model, so the vision encoder and the language model learn exactly as in plain 2b. In short: the action expert changes, not the brain and the eyes. `--video` is one switch on the 2b run; stage 4 adds reasoning into the same run.
- **What you learn:** what a world model is, what a video compressor does, and how a one-way rule inside the network makes the imagination a teacher only.
- **Compared with:** the plain 2b run, step for step, on the same starting states. The two runs differ only in the video part. For context, π1's own ablation lost 7 points of task progress without video (83% against 76%) and 49.9 against 44.0 successes per hour.
- **Data:** the cached compressed frames cover about 9,000 of about 34,700 training episodes, so about a quarter of the robot samples carry the video loss; both runs still see the same samples in the same order. Compressing the rest (about 40 GB, 3 to 4 hours on 11 GB cards) would put video on every sample, as in π1, and we recommend it before the real run.
- **Picture:** real future frames next to predicted ones, alongside the lazy guess "the future looks like now"; and the video loss plotted against how noisy the actions were, which shows whether the video part actually uses the actions.
- **Checks:** with the video weight set to zero, the run must match plain 2b; switching video off at run time must leave the actions unchanged; the video loss must reach only the action expert; and the predicted future must beat "the future looks like now". A short run on top of a finished 2b checkpoint checks the video loss before the real run, and is never used for the comparison. The research expects little or no difference in score, because the published gains on this data came through a route that π1's design blocks.
- **Time (estimate):** the same as the 2b run plus about 20%, on the 71 GB GPU slice or on a 48 GB card at a smaller micro-batch.
- **Later, if wanted:** a version that lets the video signal reach the language model.

### Stage 4: saying what you are about to do

- **What gets built:** π1's full reasoning, in one sequence. The model sees the image(s), the instruction and its last memory, then writes its thinking about the task, with the positions of the objects it names (for example "the spoon (512, 300) is in the basket"), the next subtask, an updated memory (what just happened, the plan with open and done steps, and the state of each object), and a short thought about the motion of the next second or two. Then come the coarse action tokens, and the action expert reads all of it to make the motion. Task-level thinking comes every 1.6 seconds and motion-level thinking every 0.8 seconds. About half of the training samples drop the text, so one model runs with or without thinking, and an optional effort token switches between short and long thinking.
- **How it trains:** inside the joint run from the stage-2a checkpoint, never as a fine-tune. The language model learns to write the text by next-token loss with the true text in place (teacher forcing); the coarse action tokens and the flow loss train as in stage 2, with knowledge insulation.
- **The data, our own:** no open labels for Bridge cover these fields, and the ones we planned to use have no licence. Qwen 3.5 397B, an open-weight model, labels whole Bridge chains (neighbouring recordings of one session, in recording order), our object detector supplies every coordinate, and we publish the dataset on Hugging Face. The rules follow MEM: one label set per chain, in order; the memory changes only when a subtask succeeds; a failed step stays open; and 10 to 20% of samples get a stale or damaged memory to repair. Automatic checks: the memory never mentions the future, the plan matches the chain's parts one to one, the detector finds every named object, and the memory stays short. We audit 100 chains by hand.
- **What you learn:** how a robot can keep track of a long task in words; where training labels like these come from and how to check them; and why dropping the text in training lets one model run both ways.
- **Compared with:** the same model with reasoning switched off at test time, as in π1's "no reasoning" ablation. π1's numbers: 41.7 successes per hour without reasoning against 49.9 with it on short tasks, and 6.5 against 9.8 on longer ones, with task progress 71% against 79% on the longer ones.
- **Picture:** a simulator run with the model's thinking, subtask and memory under each frame.
- **Pass mark:** the labelled chains pass their checks before any training; the written subtasks agree with held-out labels well enough to show the text is real (the bar is set in the stage's pre-registration file); and a "swap test", where we hand the model another chain's subtask, shows that the actions follow the text.
- **Time:** part of the joint run in v2, where the pilot measures its cost. In v1 it is the run below.
- **In v1 (since 24 December 2026):** run `s4-qwen3-1` started at 23:43 UTC from stage 3's full checkpoint at step 20,800, on 2 H100s. It adds the cleaned Bridge reasoning text (50% full text, 25% subtask only, 25% none; loss weight 0.8; off at test time), the value expert of stage 5 (V and Q(s,a)) and best-of-N action choice, used only if the value checks pass. The value expert warms up from 20,800 to 21,800, everything runs at its peak rate to 25,000, and a cosine brings the rate down to 0.1x at 30,000. We keep the weights and run the simulator test at 22,000, 24,000, 26,000, 28,000 and 30,000. The end is likely around midday on 25 December (about 750 steps an hour).

### Stage 5: learning from good and bad attempts

- **What gets built:** a **value expert**, a third set of weights next to the action expert, that reads the language model's internal state (with knowledge insulation) and trains at the same time as the policy, as in π1. It learns two things together: V, "how well will this go from here", and Q, "how well will it go if the robot does this", with a distributional temporal-difference loss, which learns from one step to the next. From V and Q, every action in training gets an on-the-fly quantile q between 0 and 1: how good this action is compared with others in the same situation. The policy sees q as one token in its input. At run time we ask for q near 1; q = 0 means plain imitation of the data.
- **The data:** the robot demonstrations, counted as successes, plus simulator practice runs, successes and failures, collected with v1's checkpoints on practice tasks only, under the strict practice and test split.
- **What it must never see:** V never sees the thinking text, the coarse action tokens or the action itself, because each gives away the answer. Q sees the action, but no thinking. Neither sees q.
- **What you learn:** value, advantage, and how a model might end up better than the demonstrations it learned from; why a value expert trained on every episode can memorise them; and why the information it reads must be fenced off.
- **Compared with:** the same model at q = 0 at test time, as in π1's "no advantage" ablation. π1's numbers: 44.8 against 49.9 successes per hour on short tasks, and 79% against 83% task progress.
- **Picture:** V over time for 10 successful and 10 failed runs; and success against the requested q.
- **Pass mark:** before any compute, a check that the lengths of the demonstrations vary enough to carry a signal. V must then tell held-out successes from failures better than chance, and must not do much better on episodes it trained on than on held-out ones.
- **Time:** part of the v2 joint run; the practice runs take a few hours on 11 GB cards. v1 trains a first value expert inside its stage 4 (above). There it does not feed q to the policy; it only picks between action chunks.
- **Replaces:** the earlier design, a small head on stored features of a frozen language model, trained separately, then a fine-tune.

### Stage 6: the honest scorecard

- **What gets built:** no new idea. The v1 runs (plain 2b, 2b plus video, and any reasoning run) and the v2 run are tested on the full test and the new long-task test, and the v2 model is also tested with each piece switched off: reasoning off, q = 0 and history off. The controlled changes and the camera test run only here. v1 models are also tested on a different simulated robot (the Google Robot) that never appeared in their training; v2 trains on Google Robot data, so for v2 those tasks are a second benchmark.
- **What you learn:** how to read switch-off results and separately trained runs, what each can and cannot show, why small gains need many test episodes, and how to report the pieces that did not help.
- **Picture:** v1 against v2 on every suite, and the v2 model with each piece switched off, with a confidence interval on every bar.
- **Pass mark:** none. The result is the write-up. The unseen robot is expected to score near zero for v1 models; it is reported as a curiosity, along with how often the gripper at least grasped the object.
- **Time (estimate):** testing only, on 11 GB cards, part of the 2 to 6 testing days in the budget.
- **Later:** more seeds, and separately trained v2 runs without a piece where a switch-off result is not enough.

## The honest limit of this approach

We no longer add ideas as fine-tunes, so the old worry, that an idea added late asks a different question from π1's, is gone. Two limits remain.

A switch-off result says how much the trained v2 model relies on a piece, in a model that trained with it. It does not say what the model would have become without it. Only video gets a separately trained comparison in v1, and v2 itself is compared with v1, which differs in many things at once.

Each run is trained once, with one random seed. That supports "this model scores this much, and with reasoning off it scores that much". It does not support "this idea helps" in general. Every note uses the first wording until more seeds are run.

## Budget

| | Build (the plan) | Ablations (later) | Full research version (not planned) |
|---|---|---|---|
| What it adds | v1: plain 2b and 2b plus video from one stage-2a checkpoint. v2: one joint run with every piece, measured by switching pieces off | A separately trained run without each piece, then more seeds | Every piece left out in its own run, three seeds each, a leave-one-out table |
| 48 GB card-days (estimate) | v1: about 5 to 7 with stage 2 stopped at 20,000 steps; about 11 to 14 at 50,000; plus about 20% for the video run. v2: several times more, measured by its pilot. Testing adds about 2 to 6 days on 11 GB cards, more with the long-task test | not priced | not priced |
| What it lets us claim | Scores on the same starting states with confidence intervals; for video, a matched comparison; for reasoning, advantage and memory, switch-off results. Each idea shown working or failing, with diagnostics. | "These two runs differ only in this idea, and their scores differ by this much." | Claims about each piece of the recipe, at this small size. |

How these figures were worked out is in [docs/decisions.md](docs/decisions.md), section 1. They do not yet include the image-text batch that stage 2b now adds on every step (an estimated 30% to 100% more stage-2b time) or the shorter stage 2a (2,000 steps instead of about 7,000). They start from the pilot's measured speed on a stand-in with random data; the speed on four cards and with real data is not measured yet. The calendar is likely to be set as much by the time it takes to write and debug the code as by card-days.

## The first weeks

Each week should end with a note or a section of one, a picture and a number. This is the fast path. On one 48 GB card, stage 2 to 50,000 steps takes about 9.4 days at the pilot's speed, which fits inside weeks 6 to 8; on four cards it takes about 2.7 days (an estimate). Slow queues or debugging can push every item from week 4 onwards back by one to three weeks (an estimate).

| Week | Note | Picture | Number |
|---|---|---|---|
| 1 | A "cluster facts" box for the stage-0 note | The first frame the simulator draws, or the exact error if it failed | Disk space allowed; can the simulator draw; queue wait for a 48 GB card; the pilot's memory and examples per second (done) |
| 2 | Stage-0 note draft, and the toy section of stage 1 (the toy is done) | A demonstration strip with its seven action values; the obstacle toy | Replaying recorded actions in the simulator: median hand-position error (pass under 2 cm) |
| 3 | Stage-1 note, "Turning noise into motion" | An action chunk forming from noise over ten steps on a real frame | The open-pi-zero reproduction against 68.4%; the tiny policy's held-out error against the average-action baseline |
| 4 | Stage-2 note draft: how a text-only language model learns to see | The model diagram | The step-0 checks; examples per second with real data, on one and on four cards |
| 5 | The first 5,000-step run | Predicted against true action chunks on sample frames | Practice-layout score at 5,000 steps: go or no-go |
| 6 | The levers, chosen on practice layouts | Simulator clips of practice runs | Practice-layout score for each lever setting |
| 7 to 8 | Stage-2 note, "A text-only language model learns to see and act" | Practice-layout score against steps | The chosen checkpoint's score on the four standard tasks; the instruction check |

The video run (stage 3) runs alongside plain 2b. The preparation for v2 (reasoning labels, chained sessions, broad data, simulator demos, the long-task test, the practice runs from v1 checkpoints) runs in parallel with v1. v2 starts only after its research round, its pilot and the user's go, and its length is set by what the pilot measures. These are estimates, not promises.

## Things the report does not say, and our choices

Each choice is flagged by where it came from: **from a source** (a published value for this exact setting or data), **copied from a different model**, or **our choice**.

| What | What the π1 report says | Our choice | Where it came from |
|---|---|---|---|
| The language model | 8 billion parameters, started from a text-only Qwen3 model; it does not say whether the base or the chat version | Qwen3-1.7B-Base, text only, all 28 layers | From a source (text-only Qwen3); the size and the base version are our choice |
| The vision encoder | Trained from scratch, with captioning, action, grounding and depth goals | SigLIP 2 (large, patch 16, 256 pixels), pretrained, fixed while the language model learns to read it, then fine-tuned with the action losses at 0.05 to 0.1 times the base learning rate, plus π1's direct action loss through a small head | The learning rate copied from a different model (SimVLA 2.0); the action head from π1 |
| Joining the two | Not described | A new projector that merges 2 × 2 patches, giving 64 tokens per frame; a short connecting step (2a, 2,000 steps, the first 400 for the projector alone); in the joint run the vision encoder joins at step 300 and the language model at step 1,000 | Copied from different models (Qwen3-VL's merger, Prismatic, SimVLA 2.0's code); the short step is our choice |
| Cameras and memory | Several cameras, plus the last five seconds | v1: one fixed camera, current frame only, at its own 256 pixels. v2: the current frame plus 5 past frames at 1 Hz, as π1, with history dropout | v1 our choice; v2 from a source (π1, MEM) |
| Size of the action expert | Not given | 28 layers, width 1,024, about 0.44 billion parameters | Copied from a different model (arXiv 2610.19825) |
| Length of an action chunk | Not given | Start with 8 moves (1.6 seconds), carry out 4; tuned on practice layouts in stage 2 | Our choice, following published setups for this robot |
| Flow steps when running | Not given | 10 | Copied from a different model (open-pi-zero, SmolVLA) |
| The rough action tokens | Used, tokenizer not named | The FAST tokenizer with 1,024 symbols, predicted by a small separate output on the language model | Copied from a different model (FAST), with our own simplification |
| Image-text data mixed into robot training | A mix of internet data, human video and robot data | Bridge grounding (growing to about 2 million questions), VSR, CLEVR, VQAv2, A-OKVQA, Visual7W, Localized Narratives: alone in a short first part (2a), then on every step at a loss weight of 0.1, 40% of it Bridge grounding and 20% other robot scenes | The weight copied from a different model (NEO-VLA); every step instead of every other one follows ST4VLA's best ratio (1:10); the mix is our choice |
| Training length | Not given | The base model: 5,000 steps at a batch of 256, then continued to 20,000 to 50,000 or more; the video run matches it step for step. v2's length is set after its pilot | Our choice; VLM4VLA trained for 50,000 steps on Bridge |
| How far ahead the video prediction looks | A figure suggests about two future steps | Frames 5 and 10 steps ahead (1 and 2 seconds) | Our choice |
| Which video compressor | A frozen Wan compressor, version not given | Wan 2.1, applied to single frames at 256 pixels | Our choice, following a published comparison |
| Weight of the video loss | Not given | 0.1, fixed, with the self-flow loss at 0.8 inside it | Copied from a different model (published video-and-action papers on this robot); 0.8 from the self-flow paper |
| The video noise schedule | "Heavily noise-skewed", no numbers | A bell curve on the log-odds scale, shifted towards noise by 3, so 86% of draws are more noise than picture | Copied from a different model (the self-flow paper's video setting, 2.95) |
| How video joins training | In the main run, from the start | The stage-2b run again from the same starting checkpoint, with video added; compared with plain 2b step for step | From a source (π1), at our budget |
| Where the thinking text comes from | Not given | Our own: Qwen 3.5 397B (open weights) labels Bridge chains, our detector gives the coordinates, published on Hugging Face | Our choice |
| What the thinking text says | Memory with a plan and object states, task-level thinking every second or two, a subtask, and a motion-level thought about four times a second | The same fields; task level every 1.6 seconds, motion level every 0.8 seconds (our re-plan) | From a source (π1), the rates our choice |
| How often the text is dropped in training | Not given | Half the time | Copied from a different model (ECoT-Lite) |
| The value model | A value expert trained with the policy, V and Q, distributional TD | The same, at about 0.15 billion parameters (open); reward minus one per step, a large penalty for failure, no discounting | From a source (π1); the reward copied from a different model (π\*0.6) |
| What the value model sees | Reportedly the same as the policy | Images, instruction, robot state and the last memory; Q also the action; never the thinking text, rough action tokens or q | Our choice |
| Where the quality level goes in | In the model's input, next to the prompt | One token in the language model's input, after the memory | From a source (π1) |
| The quality level asked for at run time | Near 1; a figure shows 0.9 | Near 1, chosen among 0.6, 0.9 and 1.0 on practice tasks only; q = 0 as the ablation | From a source, then our choice |

## What could block the plan

### Three untested facts about the compute cluster

These are tested on day one, before anything large is downloaded.

1. **Can the simulator draw images on machines with no screen?** Both simulators need the same graphics driver, so if this fails, all simulator testing is blocked. Fallbacks, in order: fix the driver configuration by hand; run the simulator inside a container; try the 48 GB-card machines, whose drivers may differ; test on a rented graphics card; and, last, switch to a different simulator, which would lose the real data, its thinking labels and the matching simulator. While this is being solved, stages 1 and 2 can continue using offline measures.
2. **How much disk space is allowed?** The plan needs about 150 to 160 GB at the peak, about 64 GB of it image-text downloads that are deleted once built (an estimate, from [docs/data.md](docs/data.md)). If less is available, frames are decoded from the compressed videos while training instead of stored, and fewer frames are pre-compressed for stage 3.
3. **Can the graphics-card machines download from the internet?** If not, downloads run on the login machine in pieces. This changes the workflow, not the plan.

### Early measurements that decide how fast the plan runs

- **How long the queue for 48 GB cards is, and how many we can fairly use at once.** This sets whether stage 2 runs on one card or on four.
- **How fast the model trains on four cards, with real data, and with the new vision encoder.** The pilot measured one card on a same-size stand-in with random data: with activations recomputed, everything trains at 15.7 examples a second in 43.5 GB. Four-card speed with sharded training (FSDP), an 8-bit optimiser and real data loading are still to be measured.
- **Testing on 11 GB cards** works: the stand-in ran one action chunk at full precision in 10.4 GB and 272 ms on an 11 GB card (measured).

### Other risks

| Problem | Early sign | What we do |
|---|---|---|
| The language model never learns to read images | Accuracy on held-out image questions is no better than answering without the image; the action-token accuracy stays flat | Check that the image tokens reach the language model; train the projector longer while the rest is frozen; raise the vision encoder's learning rate from 0.05 to 0.1 times the base rate |
| Unfreezing damages the pretrained vision encoder | A jump in the loss when the encoder unfreezes | A lower vision learning rate and a longer ramp |
| The base model stays weak | Validation loss looks fine but practice-layout scores stay low | Work through a debugging checklist (gripper sign, rotation conversion, action scaling, image preparation); turn on the levers; train longer. If it stays under about 10% after 20,000 steps, later stages are judged on offline measures, and the notes say so |
| A before-and-after gain is read as proof that an idea works | Not applicable | Every note uses the before-and-after wording; the ablations come later |
| The test is too noisy to see small effects | Confidence intervals wider than the differences | Report "no difference larger than this was detected", never "no difference" |
| Training jobs are cut off by the two-day limit, or resuming has a bug | A jump in the loss at the resume step | Save everything, including the data position and random state, every hour or two; test resuming on purpose in stage 1 |
| Loading data is too slow and the cards sit idle | The cards are busy less than 60% of the time in the pilot | Frames are decoded once and stored as images in advance; use more loading workers |
| The value expert memorises episodes | It scores training episodes much better than held-out ones | Value checks on held-out episodes from the start of the run; a slower copy for q, or one output head per half of the episodes |
| History makes a copycat (v2) | The policy repeats its last action; success with history no better than without | History dropout; closed-loop tests with, without and with shuffled history; a probe for the previous action |
| The reasoning labels are wrong or mention the future | Checks fail, or the hand audit finds errors | Automatic checks and a 100-chain audit before training |
| v2 is far slower than guessed | The pilot's speed | Gate v2 on its pilot; cut frames, reasoning rate or data before starting |
| Practice in the simulator inflates test scores | A jump on the standard tasks after stage 5 that the other test tasks do not show | The strict practice and test split; models that saw simulator data are reported separately |
| The label join goes wrong | More than 0.5% unmatched, or text changing a frame early or late | Make the join strict: equal lengths, a perfect motion match, each label used once. Unmatched recordings are dropped |
| Licences | Not applicable | The simulator's photos and objects have conflicting licence statements, one label set has no licence, and the COCO images follow Flickr's terms. None of these files is committed here. The repository holds only scripts that download and join them. v2 uses only permissively licensed robot data; whether renders of the simulator assets may train an open model is open |

## Plan of learning notes

Every note is written for a reader who knows roughly what a language model is and nothing more. Each one has the same four parts: the idea in plain words, what π1 did, what we did, and what we are unsure about.

### Note 0: "The big picture" (written)

What π1 is and why it is built the way it is. See [notes/00-the-big-picture.md](notes/00-the-big-picture.md).

### Note for stage 0: "How do you test a robot policy without a robot?"

- **Ideas:** what a robot dataset holds; how a simulator with a real photo pasted behind it works; why the step limit and the success rule move published scores by tens of points; why a few hundred test episodes can only tell apart models that differ by a lot; why you reproduce someone else's number first.
- **Questions to argue about:** Is a photo-backed simulator a fair test for a model trained on real video? Should anyone report "succeeded at some point", and if so, where?

### Note for stage 1: "Turning noise into motion"

- **Ideas:** action chunks; why predicting the average fails when there are two good options; flow matching as reshaping noise into motion in a few steps; why low error on recordings does not mean success in the simulator.
- **Questions to argue about:** Why not just predict the average action? Is error on held-out recordings a useful stand-in for task success?

### Note for stage 2: "A text-only language model learns to see and act"

- **Ideas:** a vision-language-action model is a vision encoder, a projector, a language model and an action expert; how a language model that has only read text learns to read image tokens; why the vision encoder is fine-tuned with the actions, as a small version of π1's "action-native" vision; rough action tokens let the language model learn about motion in its own format; knowledge insulation as a one-way street; why boring settings such as re-planning, augmentation and action scaling can matter more than the design.
- **Questions to argue about:** If insulation stops the action signal reaching the language model, how does it learn anything about robots? How much image-text data does a language model need before it can see well enough to act?

### Note for stage 3: "Imagining the future to act better"

- **Ideas:** a video compressor squeezes a picture into a small grid of numbers; predicting that grid 1 and 2 seconds ahead; the one-way rule that makes the imagination free at run time; why the video part is trained mostly on noisy inputs, which forces it to use the actions.
- **Questions to argue about:** If the actions never see the predicted video, by what route can predicting video change the actions? Would predicting image features be a better target than compressed pixels?

### Note for stage 4: "Saying what you are about to do"

- **Ideas:** memory, task-level and motion-level thinking; making our own labels with a language model and an object detector, and checking them; why the memory changes only when a subtask succeeds; dropping text in training so one model works with or without it.
- **Questions to argue about:** Is a label written by a model from a short, small video worth learning from? Should thinking help on short pick-and-place tasks at all, or only on chains?

### Note for stage 5: "Learning from good and bad attempts"

- **Ideas:** value as "how long until done from here", with failure counted as very long; Q and advantage as "this action is better than expected"; learning value from one step to the next; the quality level as a dial you set at run time; why a value expert trained on every episode may mark its own homework; practising in the same scenes as the test inflates scores.
- **Questions to argue about:** Can you do better than your demonstrations using only stored data? On data that is almost all successes, is "faster" the same as "better"?

### Note for stage 6: "The honest scorecard"

- **Ideas:** reading a chain of before-and-after results; why they cannot show cause, and what the ablations would add; paired tests and confidence intervals, with the rules fixed before looking; reporting what did not help.
- **Questions to argue about:** Should gains from separate pieces add up when combined? What would convince a sceptic that our numbers are not tuned to the test?

## Open choices

Each has a default, so that work is never blocked.

| Choice | Default |
|---|---|
| Licence for the code | Apache-2.0, the same as LeRobot, which this builds on |
| Add a second robot dataset | No in v1, which keeps the Google Robot unseen. Yes in v2: Bridge, Fractal, DROID and SO-100/101 community data, permissive licences only, plus SOAR for the value expert only (used with approval, not redistributed) |
| When to start the ablations | Switch-off tests on every v2 checkpoint; separately trained runs once v2 works |
| Finish on a real arm | Decide after stage 5 |
| Test on the unseen Google Robot in stage 6 | Yes for v1 models, as a curiosity; for v2 it is a second benchmark |
