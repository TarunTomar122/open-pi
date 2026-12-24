# Paired wins and failures for the value expert

24 December 2026. Three new value-only sources hold real rollouts of robot policies, always one win and one failure of the same scene. Code: `stages/06-v2-data/paired.py` (selection, pairing, packing, checks) and `paired_modal.py` (the CPU containers). They never train the policy.

| | `robocolosseum_franka` | `robocolosseum_yam` | `roboarena_paired` |
|---|---|---|---|
| Source | RoboColosseum 25K, open track (Apache-2.0) | the same | RoboArena, snapshot of 17 July 2026 (MIT) |
| Pairs / episodes | 758 / 1,516 | 518 / 1,036 | 1,169 / 2,338 |
| Hours | 22.3 | 7.6 | 14.9 |
| Frames at 5 Hz | 401,120 | 137,397 | 269,554 |
| Tasks, scenes | 713, 45 | 512, 44 | 863, 269 lab-days |
| Main + wrist pictures | 8.8 + 6.7 GB | 2.9 + 3.0 GB | 5.7 + 4.7 GB |
| Rows with a wrist view | 100% | 100% | 100% |
| Balance domain, at 50/50 | `robocolosseum_franka_paired` | `robocolosseum_yam_paired` | `roboarena_paired` |
| Statistics borrowed from | `droid` | `yam_molmoact` | `droid` |

The RoboArena task count is that of the plan, before six pairs left (below).

## Which rollouts

- RoboColosseum: only open-weight robot policies. Trials driven by commercial language models are left out (703 Franka, 1,707 YAM).
- No failure scored above 0.75 partial success (276, 214 and 599 left out). In Ivy's check of 300 RoboArena failures, 10 of the 21 above 0.75 looked done, against 34 of 279 below.
- The 44 RoboArena failures whose video shows the task done are never picked, and the loader drops them again (`roboarena_done.csv`).
- Nothing under 4 seconds, no empty instruction, no comparison noted as a test.
- Evaluator ids, notes, sites, places and times are never written. Scenes are numbers.

## How a win gets its failure

By the closest tie there is, each rollout used once:

| Tie | Franka | YAM | RoboArena |
|---|---|---|---|
| same policy, task and scene | 104 | 50 | 39 |
| another policy from the same start, same words | 474 | 369 | 815 |
| same task and scene | 38 | 8 | 11 |
| same policy and scene, another task | 142 | 91 | 310 |

The RoboArena column counts the plan's 1,175 pairs. Every scene is half wins, and both halves of a pair are in the same split.

## Shortcuts V could take

AUROC of guessing the outcome from one fact alone (0.5 is chance):

| Fact | Franka | YAM | RoboArena |
|---|---|---|---|
| which policy drove | 0.77 | 0.80 | 0.64 |
| the scene | 0.50 | 0.50 | 0.50 |
| a shorter episode | 0.50 | 0.51 | 0.58 |

The policy is not an input, but its style of moving is visible. So compare V's AUROC on these domains with the first row, not with 0.5. A policy that rarely wins is the reason (on YAM one policy has 318 of the 518 wins). A later version could add a failure of the winning policy to each pair.

## Checks

- **Labels, by eye.** We looked at 8 pairs of each source, start to end with the wrist view. None of the labels was clearly wrong. A few wins are lenient: one of two apples on the plate counted for "put the apples on the plate".
- **Views.** `paired.view_motion` measures how much each picture changes over an episode. In five RoboArena sessions the main camera shows a blurred cloth, the ceiling or only chairs; their six pairs are left out (`paired.BLIND`). Other still main views are honest failures: the arm never came to the objects.
- **Robots that never move.** In 46 YAM, 7 Franka and 86 RoboArena failures nothing moves in either view (YAM 9% of its failures). Two RoboArena wins are still as well: their task was "do not move". The loader's near-still rule is meant to keep such rows out of the draws; we have not measured how many it takes here.
- **Ranges.** Of the state and action values, 99.1% (Franka), 91.5% (YAM) and 98.3% (RoboArena) fall inside the borrowed statistics.
- **Packing.** No episode failed to pack and no frame is blank. `paired.check_store` passes on all three stores: whole pairs, half and half in every scene, one split per pair, no personal field.
- Some RoboArena failures nobody checked may still show a finished task: Ivy called 34 of the 279 it checked below 0.75 done (12%), and only 300 of about 9,500 failures were checked. Ivy's own mistakes are part of that number.
