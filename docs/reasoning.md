# Reasoning data for stage 4 (P13)

> **Draft, 21 December 2026.** This page fixes the text format of π1-style reasoning on BridgeData V2, the way we build it, and what the pilot showed. The numbers in "Pilot" come from 30 chains (69 episodes). We have not run the full labelling.

Stage 4 trains the model to reason the way π1 does ([π1](https://www.pi.website/), section 3.5, "Multi-level embodied reasoning"): it keeps a memory, reasons about the task every second or two, reasons about the motion more often, and conditions its actions on the latest motion text. No public Bridge dataset has this kind of text, so we write our own, label it with an open-weights model, and plan to publish it on Hugging Face.

## 1. The format

### 1.1 What the model reads and writes

π1 keeps three kinds of text, and so do we:

- **Memory** (input and output). A plan section with open and done steps, and a short state per task-relevant object ("fridge: both doors closed" in π1's words). The model reads the last memory and writes an updated one, dropping what no longer matters. The plan has one step per episode of the chain, so plan items map one to one onto segments; finer moves (reach, grasp, lift, release) live in the subtask.
- **Task-level reasoning**, at every task step. It describes the scene in terms of the task, checks whether the last subtask worked with visual evidence, corrects memory and plan, checks the next subtask's preconditions and commits to a short command. An effort token picks a long (`high`) or a short (`low`) version.
- **Motion-level reasoning**, at every motion step. It states the manipulated object's state and contact with the gripper, the goal for the next one or two seconds, and the gripper's motion. The action expert reads the latest motion text.

At a task step of a two-episode chain ("put the spoon on the tray", then "move the cup into the basket") the model writes, in this order:

```
<memory>                      ← input: the memory written at the previous task step
...
</memory>
<effort>high</effort>
<think>The spoon (412, 388) is between the closed fingers and lifted clear of the basket (301, 402), so picking it up worked. The tray (655, 520) is still empty and within reach. Carry the spoon over the tray next.</think>
<subtask>carry the spoon to the tray</subtask>
<memory>                      ← output: the updated memory
Picked up the spoon from the basket.
<plan>
[ ] put the spoon on the tray
[ ] move the cup into the basket
</plan>
spoon: held above the basket
tray: empty
cup: beside the basket
</memory>
<motion>The spoon (412, 388) is held in the closed gripper (420, 301). Goal: bring it over the tray (655, 520). Move up and right.</motion>
```

At a motion step that is not also a task step, the model reads the latest memory and subtask and writes only `<motion>…</motion>`. The first memory of a chain is empty (`<memory>\n</memory>`).

### 1.2 Cadence

Bridge runs at 5 Hz.

| Text | Every | Why |
|---|---|---|
| Task step (effort, think, subtask, memory) | 8 frames, 1.6 s, plus the last frame if it is at least 3 frames after the previous task step | inside π1's 1–2 s |
| Motion step | 4 frames, 0.8 s, and at every task step | our action chunk is re-planned every 0.8 s; π1's 250 ms would be one motion text per frame, which Bridge's short episodes cannot fill with new content |

An episode of 40 frames gets 6 task steps and 11 motion steps. On the pilot, an episode had 10.3 keyframes on average, 5.8 of them task steps.

### 1.3 Limits

Words, with about 1.3 Qwen3 tokens per word; a point adds about 7 tokens. The checker rejects a field only beyond 1.25 times its limit, and the quality report counts every overshoot.

| Field | Limit |
|---|---|
| think, high effort | 70 words |
| think, low effort | 20 words |
| subtask | 12 words; exactly `done` once every plan step of the chain is done |
| motion | 45 words |
| memory event line | 20 words |
| plan | one step per episode (at most 4), each at most 15 words |
| object memory | 6 objects, names of at most 4 words, states of at most 10 |
| chain task | 60 words |

### 1.4 Coordinates

Points appear only in `think` and `motion`, as `name (x, y)` on the 0–1000 grid (x to the right, y down), after the first mention of each object in each field, and the same for the gripper. The subtask, the plan, the object memory and the chain task never carry points, so the memory stays short and stable.

The labelling model never writes a number. It names objects in braces, `{spoon}`, and our code fills in the point:

1. an ECoT box that our OWLv2 check confirms (score at least 0.1, IoU at least 0.5), its centre;
2. otherwise OWLv2 alone, if its best box scores at least 0.3;
3. for `{gripper}`, ECoT's gripper track at that frame;
4. otherwise no point: the bare name.

### 1.5 Rules the checker enforces

- Every task-step and motion-step id appears once, in order; the first step of a chain has high effort.
- No digits outside the braces; every brace name is in the chain's object list; no braces in subtask, plan or memory.
- The plan has one step per episode. The model writes it once per chain; each memory carries only a done flag per step, and our code writes the plan text out, so steps cannot drift or vanish. A done step never reopens.
- The subtask shares an object or a verb with a step that is still open, or with one finished at this or the previous task step (its last move), or is a release or back-away move. Two slips have one right answer, and our code fixes them and logs the fix: `done` while a step is open becomes the next open step, and anything else once every step is done becomes `done`.

## 2. Chains

Bridge episodes are short single tasks, but BridgeData V2 was recorded as continuous play. The raw release keeps each recording session in its own timestamped folder, about 20 trajectories in a row. Step P14 rebuilds the sessions from the public zip with byte-range requests and classifies the link from each trajectory to the next ([pilot report](pilots/2026-12-21-sessions-and-licences.md)):

- **continuous**: same session, and the arm did not move across the gap (under 1 cm and 0.05 rad);
- **arm_jump**: same session, but the arm moved: someone may have reset the scene;
- **end**: the last trajectory of a session.

A chain is a run of episodes joined by continuous links, in recording order, cut at 4 episodes, with an instruction that changes at every step. The image test of P13 (the scene, with the arm masked, must not change between A's last and B's first frame) now only guards against a hand reset while the arm stood still. In our store's training episodes, the strict chains of 2 or more episodes number 6,341 and cover 26,599 episodes (P14 report).

**The first chain rule was wrong.** We first joined episodes with consecutive ids in one ECoT file. The conversion to the numpy release shuffled the trajectories inside each folder, so consecutive ids are rarely neighbours in time. Of 1,582 ECoT training files, 1,483 hold the same multiset of episode lengths as their raw sessions, but only 28 hold them in the same order. On the first pilot, that rule found 83 candidate links and the image test kept 8. On the second pilot, the session order gave 39 links, and all 39 passed the image test (change share at most 0.033, median 0.001). The chain sheet shows the scene carrying over in every one.

## 3. Labeller

**Qwen 3.5 397B** (`Qwen/Qwen3.5-397B-A17B`, FP8 weights; Apache-2.0 on its Hugging Face card, checked 21 December 2026), served behind an OpenAI-compatible chat-completions endpoint.

We do not label with Claude. Anthropic's Usage Policy forbids using outputs "to train an AI model (e.g., 'model scraping' or 'model distillation') without prior authorization from Anthropic" ([AUP](https://www.anthropic.com/legal/aup)), and its Commercial Terms bar using the service "to train competing AI models" (section D.4, [Commercial Terms](https://www.anthropic.com/legal/commercial-terms)). A test request was refused for this reason. An open-weights labeller under Apache-2.0 has no such limit on its outputs.

One request per chain holds:

- a fixed system prompt: π1's description of each text, our rules, a worked example and the reply's JSON schema;
- the chain's instructions and known object names;
- per keyframe, its id, its hints and its 256 × 256 frame.

The hints are:

- ECoT's plan and subtask;
- the steering subtask;
- the move primitives over the next 0.6 s, computed from the arm's joint readings in the robot's own frame;
- the gripper's position, its open or closed state and its path over the next 2 s;
- the detector-checked object points.

The reply is one JSON object: the chain task, the object names, per-episode flags (does the instruction match the video, was the task done at the end), one task step per task keyframe and one motion text per motion keyframe.

Two thinking modes:

| Mode | Request |
|---|---|
| `off` | `chat_template_kwargs.enable_thinking = false` |
| `medium` | thinking on, capped at 2,048 thinking tokens with `thinking_token_budget` (the server rejects `reasoning_effort` for this model) |

**Endpoint behaviour we found:**
- schema-guided decoding (`response_format: json_schema`) loops on whitespace when thinking is off, so we ask for the JSON in the prompt and validate it;
- output runs at about 11 to 12 tokens per second per request, and a reply takes 3 to 6 minutes;
- the usage fields give token counts but no price.

The client:
- runs at most 4 requests at once;
- backs off on rate limits and server errors;
- sends a reply that fails validation back once with its list of problems;
- stops when 8 chains in a row fail, when a third of the chains fail, or at a token cap.

The key and the endpoint are read from local files at run time and never written anywhere.

## 4. Pipeline

All scripts are in `stages/00-set-the-table/data/` and write to `derived/reason/` under the data root.

| Script | Does | Output |
|---|---|---|
| `p13_pilot_fetch.py` | laptop only: fetches a pilot's episodes (`--sessions` picks chains in session order) | episode table, frame store chunks, `pilot.json` |
| `p13_chains.py` | chains from the P14 sessions table (fallback: consecutive ids) | `links.parquet`, `chains.parquet`, `chains.json`, `chains_sheet.png` |
| `p13_keyframes.py` | keyframes and hints | `keyframes.parquet` |
| `p13_detect.py --pass hints` | OWLv2 on every keyframe: checks ECoT boxes, finds names without a box | `detect_hints.parquet` |
| `p13_label.py run --mode off\|medium` | labels every chain, resumable | `label-<mode>/attempts.jsonl`, `replies.jsonl` |
| `p13_detect.py --pass fill` | OWLv2 on the names the labeller added | `detect_fill.parquet` |
| `p13_check.py --run <mode>` | fills the points, writes the dataset, runs the checks, measures cost | `label-<mode>/reasoning.parquet`, `quality.json`, two sheets |
| `p13_compare.py --a off --b medium` | the two runs side by side on the same keyframes | `compare-off-medium.html` |

`reasoning.parquet` has one row per keyframe:

- **Where the row sits:** `chain_id`, `chain_len`, `position`, `episode_index`, `frame`, `step_id`, `is_task`.
- **Episode inputs:** `instruction` and the steering and ECoT subtasks.
- **Chain-level output:** `chain_task`, `objects`, `instruction_matches_video`, `task_done_at_end`.
- **Model and attempt:** `model`, `mode`, `round`, plus `raw_reply` (the full reply, on the chain's first row only).
- **The text fields:** `memory_in`, `effort`, `think`, `subtask`, `memory_out`, `motion`. `think` and `motion` are also kept unfilled (`think_raw`, `motion_raw`), and `points` lists every filled point with its source. The public sets hold neither the unfilled texts nor the raw replies, and their text is the one after `reason_ends.py`.

## 5. Pilot

See [the pilot report](pilots/2026-12-21-reasoning-pilot.md) for the numbers, the side-by-side page and what we saw.

## 6. Licences

| Part | Licence |
|---|---|
| Bridge frames and instructions | CC BY 4.0 |
| ECoT labels (hints) | MIT |
| Steering labels (hints) | none stated on the card (data.md, section 9.3); we publish only our own text, never their labels |
| OWLv2 (detector) | Apache-2.0 |
| Qwen 3.5 397B (labeller) | Apache-2.0 |
| Our code and our text | Apache-2.0 |

The text is model-written: it can be wrong about what the frame shows, and the checks catch form, not truth.

## 7. The v2 robot sets

Run v2 trains reasoning on several robots. On top of the 14.2k Bridge chains, we label 12k more: 5,000 DROID, 4,000 Fractal, a 2,000-episode long-horizon Franka slice (all of Stanford Hydra, about 1,000 FMB multi-stage and about 430 MolmoAct Household and Tabletop episodes), and 1,000 SO-101 episodes (ArmnetBench). The code is `reason_v2.py`; the [v2 pilot report](pilots/2026-12-23-reasoning-v2-pilot.md) has the numbers.

**Same format, other inputs.** The text format, the limits, the reply schema, the validator and the rendering are Bridge's (`reason_format.py`). What changes is what the labeller sees, since the v2 sets have no ECoT features, no steering subtasks and no recording-session table:

- **Chains are single episodes, with a real plan.** A single-part task ("put the marker in the cup", "open the top drawer") gets one plan step; its reach, grasp and release are subtasks. A task with several parts gets 2 to 5 steps, one per part: several actions in sequence ("pick up the marker and put it in the cup", "move the hanger, then cover it with the blanket") or several objects handled one after another. The steps are ticked off in order, and each names its object. The check counts the instruction's parts (an action verb after "and", "then", "after that" or a semicolon) and rejects a one-step plan for a task with two or more; it also rejects `done` flags out of order. Pilot 3 had a one-step plan on all 99 replies, 25 of them for multi-part instructions.
- **Inputs from the packed store.** The robot tag and the instruction come from `meta/episodes.parquet` (DROID has up to three phrasings, all shown to the labeller); the frames come from the main camera at 256 px.
- **Hints from the robot's own readings:**
  - the gripper as the frame shows it: `open`, `closing` (told to close, jaws still open), `closed` or `opening` (told to open, jaws not open yet). It comes from the command in force and the measured jaw opening, since the command leads the frames: after a close command, Fractal's jaws shut a median of 4 rows (1.3 s) later and DROID's 2 rows (0.4 s) later, and the measured opening matches the images. Pilot 3 gave the command alone, so a Fractal keyframe could read "closed" while the fingers were still open. "think" must agree with this hint, and the check rejects a sentence that says the gripper holds, grasps or carries something on an `open` or `closing` keyframe (unless it denies it: "holds nothing", "not yet");
  - on DROID, whose measured jaw opening is reliable, whether the jaws stopped part-way (probably holding something). Fractal's measured opening reads fully shut on a held can too, so it gets no such note. Nothing is said when they shut, since a thin or soft object (a handle, a chips bag) shuts them as far as an empty grip; the first pilot's "holding nothing" note made the labeller call real grasps failed;
  - the arm's motion over the next second in two halves, as words in the robot's own frame (forward, left, up, rotate, tilt, close gripper, stop), with thresholds of 1.5 cm and 0.2 rad for each half of 0.4 s. SO-100/101 sets get joint words. Since 26 December smaller motions count too, marked "slightly" (see "Hold still only where the robot does" below).
- **A prompt per robot.** It describes the robot, its scenes and its camera, and holds a worked example with a two-step plan. Rules added after the first pilot: the episodes are demonstrations marked successful, so a step fails only when the frames show it, never from the gripper hint alone; a closed gripper may hold something thin or push on purpose; no questions, and no searching for an object in view; digits in names are written as words ("seven up can"); every subtask uses the plan step's own words.

**Cadence in seconds.** A motion step every round(0.8 s × rate) rows and a task step every two motion steps, plus the last row when it is at least 0.6 s after the previous task step. DROID (5 rows a second) gets Bridge's 4 and 8 rows. Fractal (3 rows a second) gets 2 and 4 rows, 0.67 s and 1.33 s.

**Picking episodes.** We keep episodes of 4 to 40 s for DROID and 3 to 40 s for Fractal. DROID is a uniform draw with a fixed seed (4,210 distinct instructions in 5,000). Fractal repeats a few hundred templated tasks, so it is drawn round-robin over its instructions (578 distinct, about 7 episodes each). Validation episodes are drawn at their natural share, about 2%.

**No coordinate hints.** These chains are hint-free: every `{name}` stays a bare name, and every row says `hints = "none"`. The Bridge points came from ECoT's boxes checked by OWLv2 on a GPU. The machine that labels v2 has its GPU busy with training, and two CPU cores cannot run OWLv2 on the 190,000 keyframes of DROID and Fractal in any useful time. The pilot text reads well without points (see the report). Bridge already has 24% of mentions without a point, so the model sees both forms.

**Endpoint behaviour.** The labeller is the same model and endpoint as Bridge's, thinking off. At 50 requests at once, the endpoint answered with plain rate-limit errors (HTTP 429, "API rate limit exceeded"). The client backs off, drops to 32 workers when 20 rate limits come within 10 minutes, and stops at once on a quota or budget error.

**The full run** (23 December) labelled 4,815 of 5,000 DROID chains (96.3%) and 3,946 of 4,000 Fractal chains (98.7%) with 93M tokens in and 26M out. Every multi-part instruction got a plan of 2 to 5 steps, and no row says the gripper holds something on an open keyframe. The [pilot report](pilots/2026-12-23-reasoning-v2-pilot.md) has the numbers.

**The long-horizon and SO-101 sets** (23 and 24 December) labelled 2,900 of 2,915 chains (99.5%): 559 of 570 Stanford Hydra, 1,000 of 1,000 FMB, 309 of 310 MolmoAct Household, 117 of 120 MolmoAct Tabletop and 915 of 915 ArmnetBench, with 56M tokens in and 19.5M out. Their operators often do a task's steps in another order than the instruction gives, so the plan follows the video's order and a failed chain can be given a fresh set of tries (`label --retry-failed`). 533 of 559 Hydra plans have 3 to 5 steps from a one-line instruction, and no row says the gripper holds something on an open or closing keyframe.

**No early end** (25 December). In a test with reasoning on, the model wrote "Task complete" too early in 92 of 96 episodes and the arm stopped. The labels taught it: in 23,635 of the 36,870 labelled episodes of the first round (Bridge and the seven v2 sets) they said "done" before the last task step, while the arm was still moving away. Now only the last task step of a successful episode may say it:
- *Old and new labels*: `reason_ends.clean_ends` runs whenever a loader reads a label file; the files stay as they are. On every earlier step the last plan step stays open, the subtask is that step instead of "done", sentences that say the task is over are taken out, and "stop" becomes "hold still". Where the arm moves the text says "let go and move clear of the <object>", and "hold position" only where it is still. With the next two points, 283,864 of the 510,074 rows kept change. `python reason_ends.py <file> ...` prints the counts.
- *Bridge chains*: one plan covered up to four episodes. Each episode now has only its own step, and speaks of no other episode (15,777 episodes, 92,802 rows).
- *Wrong instructions*: the 831 episodes whose instruction does not match their video (657 in Bridge) give no samples of any kind, reasoning or plain.
- *Points*: the (x, y) points in Bridge's text move with the picture's random crop, and one that falls outside is dropped (1.1% of 456,854).
- *Points on the wrong object* (26 December): the detector knows a name, not which of two spoons the task is about. In 100 random points about 6 were on another object of that name, mostly for the object the robot moves; episode 0 is one ("The spoon (578, 586) is held above the tray", with the gripper at (570, 105)). The checked boxes cannot show it, because the points are the centres of those same boxes. `reason_ends.clear_points` takes out the points the text itself contradicts and leaves the bare name: a small object "held in the gripper" more than 250 of 1000 from the gripper's point (both points go), the same object's points before and after it that stay put while the gripper moves, an object "in the pot" more than 250 from the pot, and a gripper track that does not move in a whole episode. In Bridge that is 4.5% of the object points and 1.8% of the gripper's. Run v2's loader and the cleaned export (`load_clean(grip=True)`, `clean_rows`) also take out the gripper's points on the frames that `grip_frozen.py` and `grip_camera.py` list (4,447 more), and no longer judge an object by such a point; run v1's labels stay as they were. It finds about half of the wrong ones [est].
- *At run time*: one early "done" is not acted on (`v2.Reasoner.guard`): it must be at the last step of a plan of several, or be said twice in a row.
- *New prompt*: rule 9 of `reason_v2.RULES`, and the id of the last task step at the end of each request. The checks refuse a reply that ends early. When the object is in place the labels now say what the arm still does ("move the gripper clear of the bowl").

**Hold still only where the robot does** (26 December). 95,573 of the 436,663 v2 motion texts were only "Hold still.", and on about 5 of 6 of those the arm or the jaws move within the action chunk (measured on 34,178 rows of 1,289 episodes):
- *Why*: the hint said "stop" under 1.5 cm or 0.2 rad in 0.4 s, which is what a careful approach is, and it saw the gripper only when the command changed, not while the jaws followed it. In 1 of 9 the hint did name a motion ("stop / then down") and the labeller left it out.
- *The hint now* (`reason_v2.arm_moves`): the same words by the same sizes; below them a motion of at least 8 mm (Google robot 5 mm), 0.05 rad (YAM 0.08) or 3 degrees of a joint over 0.8 s is named with "slightly", in each half that has at least half of that; "close gripper" and "open gripper" also while the measured jaws move, or are about to after a recent command; and where the arm rests for 0.8 s, the first motion up to 1.6 s ("stop / then stop / then down").
- *Turns*: the old hint took the difference of roll, pitch and yaw. Near a vertical pitch these swing while the gripper hardly turns, and Fractal's pitch is above 72 degrees in one row of ten: 379 of its 460 sampled turn hints were for a true turn under 0.2 rad. The hint now uses the rotation from one pose to the other (`yam_fk.turned`).
- *The text* (`reason_motion.repair`): its last clause is the hint in words, so code writes it again, without a request, where it rests and the hint moves, names a turn that did not happen, or names an arm twice; jaws that move and are not named are added. A turn the text names stays when it is a true one of 0.05 rad or more (YAM 0.08), also where the hint leaves it out beside a fast move (`reason_v2.true_turns`). Where the robot does wait, a goal like "close fingers" becomes "prepare to close fingers". `build_rows` does this to new replies, `reason_motion.py repair` to the old tables, and `rehint` puts right the keyframes not labelled yet. `motion_raw` keeps the labeller's own words. `label`, `build` and `publish` refuse keyframes with the old hints; a publish swaps its table in only once the texts are right.
- *Bridge* (`reason_motion_bridge.py`) writes "Stop." where v2 wrote "Hold still.", and `reason_ends.py` turns the one into the other. 34,691 of its 235,580 texts are only that: 15,198 rightly, on an episode's last frame, and in 16,184 of the other 19,493 (83%) the robot moves within the action chunk. Of the "Stop." texts a v2 run trains on, 64% were wrong, since the idle filter drops the frames where the robot does rest. Bridge's table has no hints, so the same rule measures them from the frame store, and `repair` writes those texts again; no other text changes. Run it once on the raw table (`reason_modal.py::motion_bridge --write`), while no label or training run is going (it refuses then, and also a table whose instructions are not the store's); the first version stays beside the file, and `build_mix` warns when the table was not put right.
- *Requests with the sensors' readings* (26 December, `reason_ask.py`; the first audit against frames found 17 to 19% wrong steps on DROID and Fractal, 30 to 50% on SO-100 and about 60% on YAM). SO-100's gripper hint comes from `reason_sensors.py`, which sees jaws stopped on a thick object while their command still counts as open; SO-100 and YAM requests also send the wrist view of each task keyframe, and YAM one more picture between keyframes. YAM, DROID and Fractal get a line that says when the jaws close and open, DROID and Fractal a note where the jaws closed and the arm has not moved up yet, and YAM replies first say what each arm does (`arm_obs`), which the checks compare with the sensors. YAM's two wrist views come from `wrist_left/` and `wrist_right/`, as two labelled pictures, or are cut out of the old stitched `wrist/`; its request also asks to match every closing of the jaws to an object, and refuses "check" and "adjust" steps while a later closing is to come; a run without any wrist picture on SO-100 or YAM stops. The additions of a run are kept with a fingerprint of its keyframes and store, and a restart or a build on others is refused: take a new run name. A reply that calls the jaws open where the sensors are sure they are shut, or says that open jaws hold something, goes back once with the reading; if the next reply still does, or is wrong in another way, the chain is kept and the drop list takes the step. YAM's cloth tasks stay out of the reasoning labels (`--no-cloth` of `label` and of `reason_sensors.py --drops`, tasks by `reason_cloth.py`): three pilots had 27 to 50% of their steps wrong. Their actions and video stay, and the run's folder keeps the choice in `no_cloth.json`. SO-100 requests also say where shut jaws hold nothing, since they have not opened yet or shut on nothing; a reply that calls an object held or lifted there goes back once, and the drop list takes the step if it stays. Jaws that are still moving shut, however slowly, are called closing, not open. After the last release "move clear of the bin" or "wait" is always a valid subtask, and where a repair turns such a step back into an earlier one, the step comes back whole, or is left out (`reason_repair.py`); an episode without a release, such as a push, has no such steps. A text in which a repair changed only the word about the jaws goes back once more; if the rest stays the same, the drop list takes the step. Two sources get a short question first (`reason_look.py`): SO-100, what was moved and where it ended, by the pictures and without the instruction; if the instruction is about something else, by two looks that agree on the object and the place, the episode gets no labels (more than 5% of a source: the run stops and asks) and `mismatched.json` lists it, so the loaders leave out its actions and video too. Chess tasks get no labels, since the labeller cannot read the board. For `yam_molmoact`, which objects of the first picture are there more than once; each gets a name that it keeps through the episode. Each is tested on a pilot before a full run uses it; `--ask plain` sends the request as it was.
- *After the third audit* (27 December, pilots on `c222993`: 29.5% of SO-100's steps wrong and 44.9% of YAM's without cloth, against a bar of 20%). `yam_molmoact` gives no reasoning any more (`reason_ends.NO_REASONING`; its actions and video stay, its share of the reasoning draws goes to `yam_abc`). A plan may have 8 steps from 15 keyframes on and 10 from 30 on, with one object or container per step; a step that puts something somewhere and is ticked while the memory still has it in the gripper ("between the open fingers" is just let go, and right), or while the second of its two objects lies where it was, goes back (`reason_v2.tick_errors`). The check goes by the memory of that very step alone. A second object counts only where "and" or a comma joins it to the first, so the place ("near the bag") is none, and a thing that a later step moves again may be in the gripper already. Over the 8,715 saved replies of DROID and Fractal it finds 15. The request asks for the tools and containers the robot touches and for every repeat of the task. SO-100 and YAM requests say where an arm is still at its starting pose. End steps are also valid where the release fell between two keyframes, or, where SO-100 jaws shut again after it, from where the arm is back at its starting pose (`reason_ask.way_back`): on the way there it may be carrying something thin. Winding up cables counts as cloth (53 of `yam_abc`'s 6,035 chains).
- *Reached too early.* The drop list takes a step (never the whole episode for it) that says "reached", "between the fingers" or "above" of an arm that has not left its starting pose, when its jaws first close well away from there: 10 cm or 30 degrees, for "above" 25 cm or 12 degrees of the base sideways. "Above" alone in the first keyframe only says that the gripper is higher up, and stays. So does "nothing is between the fingers", and what is said of a thing that the jaws hold from the start. One known miss: the distance is to the first thing the arm takes, not to the thing the sentence names, so an arm that starts above the bowl and first takes a cup 40 cm aside loses a true "above the bowl". It costs that one step. Fractal's robot drives, so its arm must have 25 cm to go. For DROID and Fractal this is a rule of the drop list alone; no label is made anew.
- *After the fourth audit* (27 December: DROID 31% and 39% wrong steps in the two runs, Fractal 11% and 22%). *"Empty"*: full boxes and counters were called empty, and the memory repeated it. The loader and the export take the word out of what a text says of an object (`reason_ends.clear_empty`; a memory line that said nothing else goes). It stays where it is said of the gripper, as an act ("empty the cup"), and in episodes that empty, pour or scoop, and after "not" or "no longer". What is left is a whole sentence: "the bowl is empty and sits on the table" becomes "the bowl sits on the table", "the bowl is empty and the gripper is above it" becomes "the gripper is above the bowl", and where neither fits the text stays as it was. *Released too early* (`reason_sensors.released_early`, one arm): think, the memory's event, a new object line or a new tick says that the held thing was released, placed or dropped, and the jaws have let go of nothing since the step before and stay shut for 0.5 s more. "Placed" and ticks do not count within 5 cm (12 degrees) of where the jaws then open, nor where the subtask is to let go. A recap is no release: think, event and object line do not count with "first", "second" or "other" where they name the thing (not the place: "on the second shelf"), nor with "earlier" (unless that is the object's name in the memory), nor for another object than the held one, nor for an object that the memory has as several pieces; think and event not for one whose plan step was ticked before, unless that tick was flagged itself or the text names another place than that step. Where DROID's jaws are as good as shut, the step's own motion must say that they hold something. Two such steps take the whole episode. *Waits that move*: a subtask to wait or stay while the gripper goes more than 5 cm. *Read by a person*: `reason_sensors.READ_WRONG`. The request (since `sensors-12`) no longer has "empty" in its example, and says to tell when something falls, slips or is tried again.
- *Steps left out of training* (`reason_sensors.py --drops`): a task step whose think, subtask, memory or motion the sensors contradict; the whole episode where that is so for two of its steps or a quarter of them (in an episode of more than 20 steps: two that are also a tenth); and a step with Chinese characters or words of the request ("the hint says"). "Lifted" is wrong while the gripper has risen less than 2 cm above its lowest point since it was told to close. A list that would drop more than 30% of a source's episodes whole is not written without `--allow-many`. The list carries the version of its rules (`reason_ends.DROP_RULES`). It also carries the hash of its table, so a list from before the last publish is refused. The loader and the export stop at a list by other rules or for another table, and at one whose sentences are no longer in the labels; a table without any list gets a warning: write the lists of every source anew (`reason_sensors.py --drops`), then rebuild the mix cache. YAM arms are checked one by one.
- *DROID gives no reasoning any more* (27 December, `reason_ends.NO_REASONING`, as `yam_molmoact`). An independent reader found 60 of 237 steps wrong (25.3%) after every rule above, most of them ahead of the video or about another object, which no sensor shows. `plan` and `publish` refuse it, the export writes an empty table, and the loader takes none of its labels, whatever is on the disk. Its actions and video stay, and so do the marks of its episodes with a wrong instruction.
- *YAM gives no reasoning either* (27 December): 59 of `yam_abc`'s 159 steps were wrong in the pilot after these fixes (37%), most of them about another object, or with a memory that never catches up. It is left out as DROID is, and `OPI_V2_YAM_REASONING=1` brings it back.
- *One more try for DROID* (27 December). `OPI_V2_DROID_REASONING=1` brings it back in every part at once: plan, publish, export, the loader and the reasoning shares from before. `=pick` brings back its pick-and-place tasks alone: a second read of the same pilot found 34 of 75 steps wrong where the task opens, closes or presses something, and 6 of 144 elsewhere. An episode whose instruction, plan or objects name such a thing (`reason_articulated.py`: open, close, press, turn on, lid, door, drawer, tap, button and the like) is not asked about and gives no reasoning; its actions and video stay. Only labels of the run `sensors16` count then, none of the older ones. Unset, DROID stays out. Two rules came with it, from the same read. *Jaws that still close* (`reason_sensors.Jaws.closes`, DROID only): the request said "closed" or "stopped part-way (probably holding something)" from the command alone, while the jaws were still open or on their way, and no check looked there, because the rows beside such a keyframe differ. The hint now says "closing", a text that has something held there goes back once, and the drop list takes the step. Jaws that stand still around something thick still count as holding it. *Progress before the arm has moved* (`progress_early`, every robot): a ticked plan step, a told act ("Opened the door."), or an object already "open" that the plan is to open. The reply goes back, and the chain fails if it stays; in finished labels the whole episode goes, since every later step reads that memory. "Close the drawer" with the drawer shut in the first frame is let through: in several videos it is opened first.
- *SO-100 after the read of 27 December* (`so100_v1` 18.3% and `so100_v2` 6.9% wrong with unsure steps left out, `so100_v3` 27%). `so100_v3` gives no reasoning (`OPI_V2_SO100_V3_REASONING=1` brings it back), and its episode 7512 leaves the mix: "lift out of the box", and the video puts the cube in. DROID 7371 leaves it too: its two instructions say to put the lid on and to take it off. *An arm at rest is above nothing* (`reason_sensors.back_at_rest`, SO-100 only): the drop list takes a step that says "above" or "reached" of something while the arm is within 5 degrees of the pose it began in, before it leaves or after it came back. That pose is folded up beside the base. Where the jaws take or let go of something within 12 degrees of it, it is no rest pose, and nothing is said. The same holds while the arm is still far from the first thing it takes: more than 30 degrees away, and more than twice as far as from its start (`far_off`), also for "under the open fingers". DROID's gripper often does start above the object. *Held after the last release* (`done_holding`): once the jaws have shut on nothing for the last time, at the start pose or on the sweep home, nothing is held. The request says so at those keyframes, a reply that still has something held there goes back once, and the drop list takes the step. *Pick-ups ticked in time* (`reason_v2.pickup_spots`, one arm): a plan step that only picks something up is true from the first task step where the object is held or lifted. The request says so, and a reply that ticks it while the jaws have shut on nothing since the last tick, or still has it open two keyframes after the object is held and lifted, goes back once. The plan's last step is left to rule 9. *A robot that drives* (Fractal): "moved closer to the counter" before the arm has moved is no progress of the arm, so it drops nothing.
- *SO-100 after the second read of 27 December* (`so100_v1` 17.9% wrong with unsure steps left out, a pass; `so100_v2` 20.2%, a miss by one step; `so100_v3` 31.8%, so it stays out). *"Done" before the end*: the loader no longer puts the plan step back as the subtask ("place the duck" with the duck in its place); an SO-100 arm then "holds still" or "moves clear of the duck", without "let go" where its jaws are open or shut on nothing, and "holds nothing" stays in the text. *Dropped after the last release* (`reason_sensors.last_release`): "above the bin" of an arm that has gone to rest away from it, also as a subtask ("wait above the bin") or a memory's event; "released", "clear" and "no longer holds" until the arm has moved 15 degrees; and "grasp", "place" or "let go" as what comes next. *Left out*: tasks that draw or pour in one step of their plan (`reason_ends.one_long_step`); their actions and video stay. `so100_v1` now trains on the labels of `sensors15` alone, as Fractal does on its own new ones. After these fixes a fresh pilot of `so100_v2` passed (12.7% wrong with unsure steps left out, 13.7% with them counted wrong), so it trains on its new labels alone too (`sensors16`), and gives no reasoning until they are published.
- *SO-100 after audit #6 of 27 December* (of the relabels while they ran: `so100_v1` 31.4% and `so100_v2` 30.8% wrong steps on 12 chains each, 26.2% and 23.8% weighted to the real mix of tasks). Five rules, drops alone (`drops-7`); actions and video stay. *Tasks* (`reason_ends.so100_left`): to push, sweep or pull a thing, to rotate, flip or align one, to work with a tool, and cloth, by the instruction or a step of the plan; opening or closing a drawer, a button or a switch whatever the verb, and putting a tool somewhere are not among them. *Jaws that never move* in the whole episode (under a tenth of their opening): every step. *"Move clear" of an arm that stays still*: the step goes and is not rewritten; "wait clear of the bin" stays. *A plan step once more after the last release*, whatever it is ("solder the electronic board"), but not what shut jaws can still do ("close the drawer"). *"In the cup"* of a thing while the jaws are as wide as when they held it. *A drawer called shut* (`called_shut`; `so100_v1` 6546, "top drawer: closed" on every step while the cap goes in): the jaws let go of a thing that the memory then has in the drawer, and nothing in the task opens it, so it stood open from the start. Of the steps that were kept before, they take (`so100_v1`, `so100_v2`): 12.2 and 10.1%, 8.2 and 6.6%, 3.4 and 3.2%, 0.1 and 0.4%, 0.4 and 0.5%, 0.2 and 0% (28 steps); together 17.7 and 15.1%. The rules on the jaws and the arm hold for every SO-100 or SO-101 arm, so for `armnetbench` too: there they take 164 of 6,348 kept steps (2.6%), 154 of them a plan step told again ("remove the power cable from cable holder", and it lies on the table); the task rule is for the `so100` sets alone.
- *SO-100 after the read of 27 December, 20:03* (20 fresh chains each with the rules above: `so100_v1` 11.3% wrong steps with unsure ones left out, 12.4% with them counted wrong, a pass; `so100_v2` 25.5 and 27.6%, a miss, 22 of its 53 wrong steps in one chain). `drops-8` adds: *Put down before the jaws open* (`put_down`): a thing that the memory before had in the gripper is "in the box" or "on the table", the jaws have not opened since that step, and they do later. *An arm that goes on* (`goes_on`): the labels say "move clear" or "wait" to the end, and the jaws then take and hold something for a second or more; the plan does not fit the video, so the whole episode goes (`so100_v2` 4255, where the tape and the battery go into drawers, and bins that get one block after another). *Late plan steps*: "place" and "let go" also go where the jaws have been open for 2 seconds since the last release, or close again, though the arm stays; and "move clear" where the arm turns less than 2 degrees until the next step. Together they take 4.2 and 3.8% of the steps kept before (`so100_v1`, `so100_v2`).
- *Fractal after the audit of 27 December* (25 to 34% wrong steps in `sensors9` and `sensors6`; all of this is for Fractal alone, and requests of the other sets are as they were). *Jaws that still close*: its jaws take over a second to shut, and the request called them closed while they were half open. `Jaws.closes` now reads them as DROID's: the request says that they close, and the drop list takes a step that has something held, or the gripper closed, at 45% open or more, also where the jaws creep shut (67522). Jaws that stand still around something thick until they open count as holding it. *In its place too early* (`placed_early`): "in the drawer" of a thing that is held while the hand still has 6 cm or more to go down, also for a counter or a bowl ("touches the counter", "counter: holds the bag"). *At the object too early* (`at_it_early`): "around it", "between the fingers" or "touches" with the hand still 10 cm or more away, "just above it" 8 cm to the side, "beside it" 12 cm, "above it" 16 cm. *A door called shut* (`door_shut`) in a task that closes one, while the picture is far from the last one of the episode. Each of these takes its own step, not the episode. *"The gripper is clear"* after the last release, with the fingers often still around the object: the loader and the export put "holds nothing" for it (`reason_ends.clear_clear`), and an "it" after it gets its name ("rests inside the paper bowl"); "moved clear of the bowl" becomes "opened the gripper", or "let go of the can" where the can was held. *The base*: where the arm is still and the view changes until the next keyframe, the request says that the robot drives, and a rule tells the labeller how to write about that, about doors and about places. *After the pilot `d27-fr24`* (18.6% wrong with unsure steps left out, 22.5% with them counted wrong; it had no place in a drawer, no door and no driving): the limits above are tighter than the first ones; a step that has the thing released while the jaws are under 90% open loses its reasoning (`freed_early`); the request says "opening" until they are open, and "partly closed" where they shut only part of the way for a moment (`Jaws.opens`, `Jaws.partly`); and "released the can" becomes "let go of the can", since the open fingers are often still around it. Not caught: "on the counter" in the last 5 cm, or while the jaws begin to open. The sensors cannot tell it there, since as many such steps were right as wrong.
- *Fractal gives no reasoning in v2* (27 December, decided for good with this labeller: a second pilot, `d27-fr28` on drawers and fridge shelves, had 49.0% wrong steps, 76% where a drawer closes). The pilot `d27-fr26` on drawers and fridge doors had 34.0% wrong steps, and none of its older labels count (`reason_ends.ASKS`), so it is in `NO_REASONING` as DROID is; its actions and video stay. `OPI_V2_FRACTAL_REASONING=1` brings its share back, once a relabel that passed has its rule in `ASKS`. Without it, 6.0% of the draws carry reasoning (7.4% in the cool-down); with it, it would be about 11% (stages/02-base-vla/V2.md, section 5f).
- *Episodes that a person found* (`reason_look.FOUND`): `reason_ends.mismatched` names them to the loader whatever the table and `mismatched.json` say, so their actions, video and value samples stay out too. The loader asks for this list only where the source has a label table on the disk (an export writes an empty one for a source without reasoning): a copy of the data without that folder trains on them. Fractal has five, all of the bottom drawer: 30995's bottle falls beside the counter, and 46961, 75948, 81825 and 84412 end with the drawer empty.
- *DROID and Fractal train on new requests alone* (`reason_ends.NEW_ONLY`; DROID's part holds should it ever come back): `reason_more.py publish` takes only the runs that `reason_ends.ASKS` allows for the source (`so100_v1`: `sensors15`; `so100_v2`: `sensors16`; Fractal, DROID, YAM and `so100_v3`: none until a pilot and its relabel pass, also with their switch on), never the first round or the second round's `label-off`, says how many episodes each run gave, and marks the table with the rules. The loader and the public export refuse a table without a mark, or with a rule that is not allowed for its source, also before any new label is published. So Fractal's `sensors9` and `sensors6` labels count no more, and it gives no reasoning for now: after a relabel that passes, its rule goes into `ASKS`. What the looks of any run found, a refused one or a pilot too, still counts: an episode with another task's instruction leaves the mix. So does the flag of a valid reply (`instruction_matches_video`; Fractal has no looks). `publish` lists these episodes for a source that it takes, and stops, before it writes anything, for a source without labels that count. For the sources that give no reasoning, `reason_more.py finds --write` (`reason_modal.py::finds`) puts them into `mismatched.json`, and beside a table that gives no reasoning that list counts whatever the table's rows say. Episodes whose instruction the first round, or a published label since, found not to fit stay out of the mix, whatever a later reply says, and `plan` does not ask about them again. `reason_more.py plan` gives these two sources the first round's episodes again: they come after the chains that are there, whose keyframes and labels stay. `reason_modal.py::empty --sources fractal,droid --write` replaces the public tables of sources without reasoning by empty ones, an action of its own. The Hub gets the named sources alone, and nothing outside their folders is deleted: the public tables of the others stay as they are, also of those that give no reasoning. On Modal, `plan`, `label` and `publish` need `--sources`, and `label --run sensors16` takes `so100_v2` alone: `so100_v1` has its labels from `sensors15`, and Fractal waits for a pilot that passes (`d27-fr26`, on drawers, doors and driving, had 34.0% wrong steps, 36.5% with unsure ones counted wrong). `sensors15`, `sensors9` and `sensors6` go by older rules (`sensors-16` changed Fractal's requests alone, so `so100_v1`'s labels of `sensors15` count as they are): this code builds and publishes them, and refuses to label under their names, also for a source they have not begun (`reason_ask.ASKED_BY`), and under names with anything but letters, digits, `-` and `_`; `publish` checks that a run's replies are to its own rule; `plan` for another source picks its episodes anew, so its runs cannot go on. Never while an older version of the code labels that source: its run would not start again.

**In training.** `v2_frames.build_mix` reads `derived/reason-v2/<source>/label-off/reasoning.parquet` and gives each labelled source a view of its labelled rows. Reasoning draws take 25% of robot draws by default and split by robot: 47.6% WidowX, 28.2% Franka (Stanford Hydra, FMB and MolmoAct) and 24.2% SO-100/101 (`so100_v1`, `so100_v2` and ArmnetBench), before the limit on repeats (stages/02-base-vla/V2.md, section 2).

| Part (v2 sets) | Licence |
|---|---|
| DROID frames and instructions | CC BY 4.0 |
| Fractal (RT-1) frames and instructions | CC BY 4.0 |
| Qwen 3.5 397B (labeller) | Apache-2.0 |
| Our code and our text | Apache-2.0 |
