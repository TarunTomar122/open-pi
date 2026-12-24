# Pilot: reasoning labels on DROID, Fractal and the long-horizon sets (23 and 24 December 2026)

We labelled 50 DROID and 50 Fractal episodes three times while fixing the prompt, to check the fail rate, the token use and the quality before the full run of 5,000 DROID and 4,000 Fractal chains. The method is in [reasoning.md, section 7](../reasoning.md#7-the-v2-robot-sets); the code is `stages/00-set-the-table/data/reason_v2.py`.

## Setup

- **Episodes.** The first 50 of each source's labelling order: DROID a uniform draw of 4 to 40 s episodes, Fractal round-robin over its instructions. Every chain is one episode. A chain has 21 keyframes on average: about 11 task steps and the rest motion steps.
- **Labeller.** `Qwen/Qwen3.5-397B-A17B-FP8`, thinking off, the same endpoint as the Bridge run, at 40 to 50 requests at once.
- **Hints.**
  - the gripper command (pilots 1 to 3; from pilot 4, the gripper as the frame shows it);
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

## Pilots 4 to 6: a real plan, and the gripper as the frame shows it

A review of pilot 3 found two faults.
- **The plan never split.** All 99 replies had a one-step plan, the instruction copied, though 25 instructions have several parts ("move the hanger to the right, then cover the hanger with the blanket").
- **Gripper contradictions.** In 42 of 2,099 rows the gripper hint was "open" but "think" said the gripper held something (droid-44470 e1f16: "the closed gripper holds the pen").

**Is the hint wrong?** The hint was the command in force. The command leads the frames.
- We compared the command at row t with the measured jaw opening at rows t − 2 to t + 3. Agreement rises from 0.71 to 0.94 on Fractal and from 0.85 to 0.955 on DROID.
- After a close command, Fractal's jaws shut a median of 4 rows (1.3 s) later and DROID's 2 rows (0.4 s) later.
- Frame strips around close commands (Fractal episodes 7199 and 6971, DROID 3366 and 3504) show the fingers closing when the measured opening falls, not when the command changes.

So on Fractal the hint said "closed" up to 1.3 s early. But the contradictions in the review were the other way round: the hint said "open", correctly, and the text said "holds". They came from the labeller narrating the close that the move hint announces ("down / close gripper") and that it can see in later keyframes.

**Fixes.**
- **The gripper hint is the gripper in this frame:** `open`, `closing` (told to close, jaws still open), `closed` (with the DROID part-way note) or `opening` (told to open, jaws not open yet). It comes from the command and the measured opening. Fractal's measured opening reads fully shut on a held can, so only DROID gets the part-way note.
- **The prompt says "think" describes the current frame and agrees with the gripper hint.** On an `open` or `closing` keyframe the gripper holds nothing yet, even when the move hint says "close gripper".
- **New check, open-but-holds.** It rejects a "think" sentence that says something is held, grasped or carried on an `open` or `closing` keyframe ("held", "grasped", or "holds" and "carries" with the gripper as subject). On an `open` keyframe it also rejects a sentence saying the jaws are closing, closed, shut or stopped part-way. Sentences that deny it ("holds nothing", "not yet") pass.
- **The plan has 1 to 5 steps, one per part of the task.** The check counts the instruction's parts over all its phrasings (an action verb after "and", "then", "after that" or a semicolon) and rejects a one-step plan for two or more parts. For a single-part task, it rejects a "pick up X" step followed by a step on the same X. It also rejects plan steps that say "it" instead of the object, and `done` flags out of order (a step is done only after every earlier step).
- **The worked example has a two-step plan** for "pick up the marker and put it in the cup".

**Pilot 6** (final code) labelled the same 30 pilot-3 chains, 15 per source. They were chosen to cover both faults: the chains the review named, the multi-part instructions, and single-part controls. Pilots 4 and 5 were steps on the way (the first open-but-holds check also caught "the counter holds a bag"; the model split single-part pick-and-place tasks).

| Same 30 chains | Pilot 3 | Pilot 6 |
|---|---|---|
| Valid chains, DROID / Fractal | 15 / 14 | 13 / 14 |
| Valid on the first try, DROID / Fractal | 13 / 14 | 4 / 10 |
| Plan steps, DROID (1 / 2 / 3) | 15 / 0 / 0 | 6 / 6 / 1 |
| Plan steps, Fractal (1 / 2) | 14 / 0 | 9 / 5 |
| Multi-part instructions with a plan of 2 or more steps | 0 of 12 | 12 of 12 |
| Single-part instructions with a one-step plan | 17 of 17 | 15 of 15 |
| Task rows with `done` out of order | n/a | 0 |
| Open-but-holds task rows (the new check, on the new hint) | 23 | 0 of 187 |
| Rows a looser regex flags ("holds", "held", "carry" on an open row) | 22 | 3, none a claim that the gripper holds |
| Tokens in / out per chain, DROID | 6.7k / 2.1k | 14.2k / 4.1k |
| Tokens in / out per chain, Fractal | 6.4k / 2.1k | 9.8k / 3.0k |

- **The three failures.**
  - droid-52818, "stack the lunchboxes": the repair merged two plan steps but wrote "it". The merge message now asks for a step that names the object.
  - droid-47009: the open fingers push the bin lid open, and the text says they "hold" it.
  - fractal-18737: "the fingers are closing to grasp it" on an `open` keyframe.
- **The cost is the repair turn.** DROID's first replies narrate the coming close on 11 of 15 chains. The repair fixes nearly all of them, but tokens per chain double on DROID. The 3 loose-regex rows are "Carry the ring over the holder and drop it on" (the next subtask, one keyframe early), "Lift the apple once held" and "hold steady".
- **`done` ticks the steps off in order** when each part finishes (droid-73731: pick at 4.8 s, place at 6.4 s, the second toy at 12.8 s).

**Pilot 7** added "(nothing held in this frame)" to the gripper line of every `open` keyframe in the request, on the same 30 chains.
- **Valid:** 30 of 30 (pilot 6: 27).
- **First replies that fail, DROID:** 6 of 15 (pilot 6: 11). Fractal: 7 of 15 (pilot 6: 5), all repaired.
- **Plans:** 12 of 12 multi-part instructions get 2 or more steps. Single-part tasks get one step, except "stack the lunchboxes" (two bowls, two steps).
- **Open-but-holds rows:** 0. The looser regex flags 8 rows, none a claim that the gripper holds something ("Close the gripper to hold it", "the white cup holds the marker", "hold position").
- **Tokens in / out per chain:** DROID 11.1k / 3.3k (pilot 6: 14.2k / 4.1k), Fractal 11.0k / 3.2k (9.8k / 3.0k).

We kept the note for the full run. We also stopped the check from flagging "opened again after closing".

## The full run (23 December)

5,000 DROID and 4,000 Fractal chains with pilot 7's prompt, at 40 to 48 requests at once (rate limits dropped the first start to 32). The first start stopped after 1.5 hours on "too many open files": the frame reader kept one file per shard and thread. It now shares one file per shard. The run resumed from its attempts. We also stopped the check from flagging "No object held", "presses the drawer shut" and "the gripper is opening while holding the can". Restarting re-checked the stored replies and recovered 6 chains. No quota error came.

| | DROID | Fractal |
|---|---|---|
| Valid chains | 4,815 of 5,000 (96.3%) | 3,946 of 4,000 (98.7%) |
| Valid on the first try | 2,663 (53%) | 2,577 (64%) |
| Rows (task steps) | 101,566 (53,798) | 82,832 (43,890) |
| Plan steps 1 / 2 / 3 / 4 / 5 | 2,333 / 2,249 / 157 / 70 / 6 | 3,411 / 532 / 3 / 0 / 0 |
| Multi-part instructions with 2 or more steps | 1,346 of 1,346 | 526 of 526 |
| Task rows with the gripper open or closing | 31,760 | 25,047 |
| Open-but-holds rows (the check) | 0 | 0 |
| Done at the end | 4,672 (97%) | 3,877 (98%) |
| Motion names a hint direction / says close or open | 96% / 94% | 96% / 93% |
| Tokens in / out | 54.5M / 14.9M | 38.6M / 11.0M |
| Tokens in / out per chain | 10.9k / 3.0k | 9.7k / 2.8k |

- **Time:** about 11.3 hours in all, at about 720 chains an hour at 40 requests at once.
- **Failures.**
  - On DROID, most are the open-but-holds check after the repair turn. We read the measured jaws on five of them: fully open at the flagged row every time, so the text was wrong.
  - The rest are the usual format errors: a subtask that shares no word with an open plan step, a `{name}` missing from the objects list, a think of more than 25 words.
- **Plans.**
  - 1,136 DROID chains whose main phrasing has one part got 2 or more steps. Most have another phrasing with two parts ("pick up the cup and put it in the bowl"), so the check counts two.
  - 9 Fractal chains split "place X into the drawer" into a pick-up and a place. Their pick-up step names a place ("from the counter") that the next step lacks, so the merge check missed them.
- **Loose count.** A looser regex ("hold", "carry", "grasped" on an open row, no denial) flags 726 DROID and 714 Fractal rows. In a sample of 30, none says the gripper holds something now: "Close the gripper to hold it", "hold position", "the black bowl holds five rings", or the next subtask ("Carry the apple over to the sponge").

## Hydra, FMB, MolmoAct and ArmnetBench (23 and 24 December)

The last 2,915 chains: all 570 Stanford Hydra episodes, 1,000 FMB multi-stage episodes, 310 MolmoAct Household and 120 MolmoAct Tabletop episodes, and all 915 ArmnetBench SO-101 successes. Same prompt, checks and limits as the DROID and Fractal run, at 40 requests at once.

**What changed for these sets.**
- The gripper is scaled to 0 = closed, 1 = open from each set's `meta/stats.json`: Hydra stores metres and ArmnetBench degrees.
- The SO-101 jaws open only part-way (about 14 of 39 degrees), so they count as open from 0.15 of the range, and the hint is the command alone.
- Hydra chains are long: about 76 keyframes, 13k to 15k tokens in and 6k to 7k out per reply, 4 to 7 minutes a reply. Chains of 40 or more keyframes get up to three repair turns.

**Pilot 8** (6 chains a set) gave 29 of 30 valid chains. Hydra plans followed the task's real steps ("open the toaster oven door", "put the bread inside", "close the door", "turn the knob").

**The first start.** After two hours, 18% of Hydra chains had failed, almost all on `done` flags out of order: the operator did the steps in another order than the plan, and the repair turns sent back the same reply. We changed three things and restarted:
- the prompt asks for the plan in the order the video does the steps;
- the check reports the order fault once and says to reorder the plan;
- a plan of more than five steps is told to merge neighbouring steps.

`label --retry-failed` then gave every failed chain a fresh set of tries. After the main run we ran two such passes, which recovered 84 and then 17 chains.

| | Hydra | FMB | MolmoAct Household | MolmoAct Tabletop | ArmnetBench |
|---|---|---|---|---|---|
| Valid chains | 559 of 570 (98.1%) | 1,000 of 1,000 | 309 of 310 | 117 of 120 | 915 of 915 |
| Valid on the first reply | 103 (18%) | 636 (64%) | 210 (68%) | 75 (63%) | 578 (63%) |
| Rows (task steps) | 44,394 (22,540) | 27,253 (14,262) | 4,214 (2,301) | 1,359 (749) | 16,519 (8,837) |
| Plan steps 1 / 2 / 3 / 4 / 5 | 1 / 25 / 269 / 165 / 99 | 0 / 996 / 3 / 1 / 0 | 176 / 109 / 22 / 0 / 2 | 67 / 35 / 12 / 3 / 0 | 849 / 66 / 0 / 0 / 0 |
| Task rows with the gripper open or closing | 10,883 | 4,649 | 1,090 | 377 | 2,801 |
| Open-but-holds rows (the check) | 0 | 0 | 0 | 0 | 0 |
| Done at the end | 506 (91%) | 964 (96%) | 293 (95%) | 111 (95%) | 858 (94%) |
| Motion names a hint direction / says close or open | 95% / 94% | 95% / 96% | 97% / 88% | 98% / 85% | 89% / 89% |
| Tokens in / out | 32.3M / 12.8M | 11.5M / 3.5M | 2.5M / 0.6M | 1.1M / 0.2M | 8.7M / 2.4M |
| Tokens in / out per chain | 56.6k / 22.5k | 11.5k / 3.5k | 8.2k / 1.9k | 9.0k / 1.8k | 9.5k / 2.6k |

All five sets: 2,900 of 2,915 chains valid (99.5%), 93,739 rows, 56.1M tokens in and 19.5M out.

- **Time:** about 8.8 hours in all, the restart and the two retry passes included. No quota error came. The endpoint gave 34 rate limits, 20 dropped connections (19 of them on long Hydra replies) and one HTTP 503, all retried.
- **Plans.**
  - Hydra has only three instructions ("make a cup of coffee with the keurig machine", "make a piece of toast with the oven", "place dishes in the dish rack"), so the instruction check counts one part. The labeller still writes the steps the video shows: 558 of 559 plans have 2 to 5 steps, such as "put the coffee pod in the keurig machine", "close the lid of the keurig machine", "put the white mug under the spout".
  - All 1,000 FMB instructions have several parts, and all 1,000 plans have 2 or more steps.
  - MolmoAct instructions are free text, and 43% of the plans have 2 or more steps.
  - ArmnetBench repeats a few single-part tasks ("put the eye drops into the basket"), so 93% of its plans have one step.
- **Done flags.** Not one valid row ticks a plan step before an earlier one, so the order check holds on every set.
- **Motion on SO-101.** Its motion is in joint words, which the direction count does not read, so for ArmnetBench both shares count only the rows where the gripper closes or opens.
- **Failures.** 15 chains failed. Of the 11 on Hydra, 4 still tick steps out of order, 4 have a subtask that shares no word with an open plan step (one of them also has a held claim), 2 claim a held object on an open or closing keyframe, and 1 has a plan of more than five steps. A Hydra chain is valid on the first reply only 18% of the time: its 76 keyframes give one reply many chances for a single fault, and most such chains pass after one or two repairs.
- **Loose count.** The looser regex flags 271 Hydra, 79 FMB, 50 MolmoAct Household, 16 MolmoAct Tabletop and 106 ArmnetBench task rows on open or closing keyframes. In a sample of 40, most are a plan ("Close the gripper to hold it"), a denial the regex misses ("no hold yet"), or "holds position". A few on `closing` keyframes read as a claim: "the closed gripper holds the left leg of the shorts again" (MolmoAct Tabletop) and "Hold the towel and prepare to lift".

## Time and tokens for the full run (estimate before it)

| | Chains | Tokens in | Tokens out |
|---|---|---|---|
| DROID | 5,000 | about 34M | about 11M |
| Fractal | 4,000 | about 25M | about 8M |
| Together | 9,000 | about 59M | about 19M |

At 40 to 48 requests at once and about 100 to 120 s per reply, that is about 6 to 10 hours, if the endpoint's rate limit allows it. At 50 requests at once in pilot 1, it answered 30 requests with HTTP 429 in the first minutes, and the client dropped to 32 workers; at 40 it gave 10 to 11 per source in pilot 3.

## Files

All under `derived/reason-v2/` of the data root:
- **Contact sheets.** `pilot3/contact_sheet.jpg` holds all 10 chains, and `pilot3/sheets/<chain>.jpg` holds one chain each. `pilot/` and `pilot2/` keep the earlier runs. `pilot6/` holds all 27 valid chains of pilot 6 (`pilot4/`, `pilot5/` the steps before).
- **Every chain's reply and filled text, and the failed one:** `pilot3/chains.json`.
- **Per source:** `<source>/label-pilot3/` holds `attempts.jsonl`, `replies.jsonl`, `reasoning.parquet`, `quality.json` and `status.json`.
- **Keyframes:** `droid/keyframes-pilot2.parquet` keeps the DROID keyframes with the old jaw hint, and `<source>/keyframes-pilot3.parquet` those with the command-only gripper hint.

## Next

All 11,661 v2 chains are labelled: 4,815 DROID, 3,946 Fractal and the 2,900 above. The labels are on Hugging Face: `open-pi-reasoning-v2` (public) and `open-pi-reasoning-v2-runs` (private). Training reads them from `derived/reason-v2/<source>/label-off/reasoning.parquet`.
