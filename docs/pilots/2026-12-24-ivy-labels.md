# Checking and writing labels with Ivy (24 December 2026)

We asked a video-labelling service (Ivy, with its default vision model) to look at a few frames of about 7,400 robot episodes. It wrote missing instructions for Bridge, checked the task texts of the community SO-100 sets, and checked success and failure labels on three other sets. These are machine answers. We looked at almost 50 of them by eye, and say below where that changed how much we trust them.

The tables are on Hugging Face: [tarat122/open-pi-ivy-labels](https://huggingface.co/datasets/tarat122/open-pi-ivy-labels).

| Job | Episodes judged | Headline |
|---|---|---|
| Bridge instructions | 3,920 of 5,858 | A new instruction for 3,881 episodes that had none; about 7 in 10 matched fully in our test |
| SO-100 task texts | 2,012 from 403 sets | 26 sets have a wrong text, 48 more a loose one |
| DROID success | 1,000 | 88% confirmed, 7% "not done", 5% unclear |
| Failure sets | 500 | 77% confirmed as failures, 17% "done", 7% unclear |

## 1. Bridge instructions

**The test first.** Before the batch, we ran the same prompt on 40 teleoperated Bridge episodes that already have an instruction, without showing the model that instruction, and compared the two by hand:

- 29 of 40 matched on both the task and the object.
- 8 of 40 matched in part: usually the right movement with the wrong object name, or a slightly different end point.
- 1 of 40 was wrong.
- In the other 2, the frames suggest that Bridge's own label is wrong. One says "move the silver pot to the upper right of table", while the video shows a green cloth going from a washing machine into a white basket.

That was good enough to go on.

**The batch.** 3,920 of the 5,858 unlabelled teleoperated episodes now have an answer. They are a random draw, so all 11 scene groups are covered roughly in proportion. For 39 of them the model saw no clear task and left the instruction empty.

| Episode | New instruction |
|---|---|
| 49565 | move the yellow object from the front center to the left edge of the table |
| 35976 | move the green can to the right of the blue cup |
| 45981 | move the red strawberry from the left edge to the left of the cup |
| 7451 | put the white bottle inside the washing machine |

We looked at the frames of 14 random answers, and all 14 described what happened.

**Why not all 5,858.** The budget would not have covered every episode. We also stopped the main batch while it was running, and the service had not yet saved about half of the answers it had finished. Those are lost. Later batches filled part of the gap, and 1,938 episodes are still without an answer.

**Before training on these:** the wording is plainer than Bridge's own. Many objects are called "green object" or similar, and about three quarters of the texts start with "move". The model's confidence is high almost everywhere (3,502 of 3,920 at 0.9 or more), so it does not help much to filter by it.

## 2. SO-100 task texts

We took up to 5 episodes from each of the 403 sets and asked whether the stored text fits what the arm does.

| Verdict | Sets | Episodes in them |
|---|---|---|
| Text fits | 319 | 17,918 |
| Text is wrong | 26 | 694 |
| Text is loose: wrong object or place, or too vague to follow | 48 | 1,718 |
| Unclear | 10 | 337 |

A set gets a verdict when more than half of its checked episodes agree.

| Stored text | What the arm does |
|---|---|
| grasp a lego block and put it in the bin | transfer soil from the tray into the bowl |
| test1 | put the wrapped candy from the table into the jar |
| teleoperation | put the red and green ball on the green plate |
| places jar in box | move the jar from the box onto the paper |
| pour a glass of water | put the yellow cup on the yellow ring |

- **The recording tool's default is mostly fine.** "Grasp a lego block and put it in the bin" appears in 39 sets, and it fits in 29 of them. It is wrong in 3, loose in 4 and unclear in 3. The small pilot had suggested that it is usually wrong, so dropping every set with this text would throw away good data.
- **Many wrong texts are placeholders:** "test1", "task desc" and "teleoperation".
- **A few sets list planned mistakes** by episode number instead of a task, such as "0:4 expert test sample, 5:9 bad disposition".

Each set's row holds a description of what the arm does, which could replace the bad text. We looked at 12 answers by eye and agreed with 11. The last one, an orange skewer holder, was hard to call.

**Caveat:** left and right are judged as seen in the image. Some "loose" sets ("push cubes right", where the image shows left) may simply have been written from the other side of the table.

## 3. DROID success

We drew 1,000 random episodes from DROID's successes, all with an instruction, and asked whether the task was done by the last frame and whether the gripper had let go.

- **Done:** 879. In 87 of these the gripper was still holding or touching the object at the end.
- **Not done:** 69.
- **Unclear:** 52, often because the arm or the camera angle hides the object.

| Episode | Instruction | Ivy's reason for "not done" |
|---|---|---|
| 1955 | put the water bottles inside the plastic bag | several bottles remain outside the bag |
| 17787 | move the mouse backwards | the mouse only shifted slightly sideways |
| 50854 | fold the white pair of shorts | the shorts are bunched, not folded |

Of 8 "not done" answers that we looked at, the clear ones were right, such as the bottles and the mouse. Others, such as a microwave door seen from the side, could not be settled from the outside camera, the only one we used here. So at most about 7% of DROID's success labels look doubtful, and the true share is probably lower.

## 4. Failure sets

| Set | Judged | Really failed | "Done" | Unclear |
|---|---|---|---|---|
| RoboArena failures | 300 | 233 (78%) | 44 (15%) | 23 (8%) |
| ArmnetBench failures | 200 | 150 (75%) | 39 (20%) | 11 (6%) |

- **RoboArena:** some of these runs did reach the goal at some point. In one, the pineapple is in the bowl and the arm then carries on; in another, the towel is off the pillow. The "done" answers are more common where the evaluators gave a high partial score: 10 of 21 runs above 0.75, against 6 of 58 at zero.
- **ArmnetBench:** we would trust the original labels here. In one "done" answer the eye drops lie in a clear basket, not on the shelf. In another, a cable called "seated" does not look seated.
- **Other mistakes by the model:** it accepted corn in a purple bowl for "put the corn in the cup".

We looked at 8 of the 83 "done" answers. That is enough to see both kinds of error, but not to say how often each happens.

## What we suggest

1. Drop or rewrite the texts of the 26 wrong SO-100 sets, and look through the 48 loose ones.
2. Keep the SO-100 sets with the recording tool's default text unless their row says otherwise.
3. Use the Bridge instructions as extra data with their own tag, so that a run with and without them can be compared.
4. Leave the DROID and ArmnetBench labels as they are. Take the 44 RoboArena "done" episodes out of the failure set, or check them by hand first.

## How it was done

Each episode was shown as 6 to 10 still frames, from our own 256 x 256 copies. For the success and failure checks, more of the frames came from the end of the episode, and the failure sets also showed the wrist camera. The hand grades and the checks by eye were done by one reader.
