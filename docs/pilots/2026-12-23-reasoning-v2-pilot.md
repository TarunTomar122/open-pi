# Pilot: reasoning labels on DROID and Fractal (23 December 2026)

We labelled 50 DROID and 50 Fractal episodes three times while fixing the prompt, to check the fail rate, the token use and the quality before the full run of 5,000 DROID and 4,000 Fractal chains. The method is in [reasoning.md, section 7](../reasoning.md#7-the-v2-robot-sets); the code is `stages/00-set-the-table/data/reason_v2.py`.

## Setup

- **Episodes.** The first 50 of each source's labelling order: DROID a uniform draw of 4 to 40 s episodes, Fractal round-robin over its instructions. Every chain is one episode. A chain has 21 keyframes on average: about 11 task steps and the rest motion steps.
- **Labeller.** `Qwen/Qwen3.5-397B-A17B-FP8`, thinking off, the same endpoint as the Bridge run, at 40 to 50 requests at once.
- **Hints.**
  - the gripper command;
  - on DROID, whether the jaws stopped part-way;
  - the arm's motion over the next second in words, from the robot's own readings.

  There is no detector and there are no points (hint-free).

## The three runs

| | Pilot 1 | Pilot 2 | Pilot 3 (final prompt) |
|---|---|---|---|
| Valid chains, DROID / Fractal | 47 / 50 | 50 / 50 | 50 / 49 |
| Valid on the first try, DROID / Fractal | 25 / 45 | 45 / 46 | 46 / 47 |
| DROID chains whose think text speaks of failure ("fail", "retry", "search", a question) | 18 of 47 | 8 of 50 | 6 of 50 |
| Fractal chains with such words | 6 of 50 | 5 of 50 | 6 of 49 |
| Episodes done at the end, DROID / Fractal | 41 / 48 | 45 / 49 | 46 / 48 |
| Tokens in / out per chain, DROID (repairs included) | 9,631 / 2,911 | 6,885 / 2,159 | 6,700 / 2,137 |
| Tokens in / out per chain, Fractal | 6,401 / 2,139 | 6,566 / 2,147 | 6,355 / 2,082 |

**What changed between runs:**
- **Pilot 1 to 2.**
  - The request header named the episode by its id, so DROID replies numbered it 41990 instead of 1 (17 first-try errors). Now the header says "episode 1".
  - New prompt rules:
    - the episodes are demonstrations marked successful, so a step fails only when the frames show it;
    - a closed, empty gripper often pushes on purpose;
    - no questions, and no searching for an object that is in view;
    - digits in names are written as words ("seven up can");
    - every subtask uses the plan step's own words.
- **Pilot 2 to 3.** We dropped the DROID hint "jaws fully shut (holding nothing)". Pilot 2 still showed it, because its keyframes were built before the rewording. A chips bag or a thin handle shuts the jaws as far as an empty grip. In one chain the frame showed the bag hanging from the gripper, and the text said "holds nothing; grasp failed". Pilot 3 labels the same chain correctly: grasp, carry, place, release. Now only "jaws stopped part-way (probably holding something)" is said.

**Pilot 3 in numbers (final prompt):**
- **Fail rate: 1 of 100 chains.** The failure is a Fractal subtask, "align gripper for grasp", which names no word of the plan step.
- **The usual first-try problem on Fractal** is a digit in a name ("7up can"). The repair turn fixes it.
- **Motion text names a direction of the move hint:** 97% (DROID) and 96% (Fractal) of keyframes that have one.
- **Motion text says "close" or "open" where the gripper changes:** 96% and 99%.
- **Mean words:** think 17, subtask 4, memory 31 to 33, motion 15 to 16.
- **Mean objects per chain:** 2.8 (DROID) and 3.5 (Fractal).
- **Effort:** high on 38% (DROID) and 35% (Fractal) of task steps.
- **Speed:** median 100 s per reply, and 100 chains took 9 to 14 minutes at 40 requests at once.

## What we saw

We read 10 chains of each run on the contact sheets (5 per source): every task keyframe with its frame, the hints and the text.

- **Fractal is good in every run.**
  - The objects are the ones on the counter: the coke can, the RXBAR, the blue can, the green bag, the white bowl, the drawers, the fridge doors.
  - Reach, grasp, lift or pull, and release follow the frames, and the plan flag flips when the frame shows the goal reached.
  - We found no invented object.
- **DROID is good after the fixes.** Rope into a laundry basket, a pen out of a mug, a hanger moved and covered with a blanket, a chips bag into a sink: right objects, plausible motions, sensible memory ("rope: held above the chair"). We found no invented object. Some names are vague ("clear plastic bowl" for "lunchbox").
- **The remaining weakness is ambiguous outcomes.**
  - In one DROID episode ("open the mini oven"), the 256 px frames do not show clearly whether the door opened.
  - Pilot 2 said it never opened and the task failed. Pilot 3 said it opened at 8 s.
  - On such frames the text follows the prompt's prior, which is now "demonstrations mostly succeed".
- **Points.** Without a detector, objects are bare names. That is how 24% of Bridge's mentions already appear.

## Time and tokens for the full run

| | Chains | Tokens in | Tokens out |
|---|---|---|---|
| DROID | 5,000 | about 34M | about 11M |
| Fractal | 4,000 | about 25M | about 8M |
| Together | 9,000 | about 59M | about 19M |

At 40 to 48 requests at once and about 100 to 120 s per reply, that is about 6 to 10 hours, if the endpoint's rate limit allows it. At 50 requests at once in pilot 1, it answered 30 requests with HTTP 429 in the first minutes, and the client dropped to 32 workers; at 40 it gave 10 to 11 per source in pilot 3.

## Files

All under `derived/reason-v2/` of the data root:
- **Contact sheets.** `pilot3/contact_sheet.jpg` holds all 10 chains, and `pilot3/sheets/<chain>.jpg` holds one chain each. `pilot/` and `pilot2/` keep the earlier runs.
- **Every chain's reply and filled text, and the failed one:** `pilot3/chains.json`.
- **Per source:** `<source>/label-pilot3/` holds `attempts.jsonl`, `replies.jsonl`, `reasoning.parquet`, `quality.json` and `status.json`.
- **Keyframes:** `droid/keyframes-pilot2.parquet` keeps the DROID keyframes with the old jaw hint.

## Next

The user reviews the pilot chains. Then the full run of 5,000 DROID and 4,000 Fractal chains, its sync to Hugging Face, and the 3,000 Stanford Hydra, FMB, MolmoAct and ArmnetBench chains once those sets are packed.
