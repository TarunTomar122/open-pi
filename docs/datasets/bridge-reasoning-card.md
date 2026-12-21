---
# Draft Hugging Face dataset card. Not published. Numbers marked TBD come from the full run.
license: apache-2.0
language:
- en
task_categories:
- robotics
tags:
- bridgedata-v2
- embodied-reasoning
- vision-language-action
- chain-of-thought
pretty_name: Bridge reasoning (π1-style memory, task and motion reasoning)
size_categories:
- 100K<n<1M
---

# Bridge reasoning

π1-style reasoning text for BridgeData V2: a memory with a plan and object states, task-level reasoning every 1.6 s, and motion-level reasoning every 0.8 s, written for every keyframe of Bridge's teleoperated episodes. Where Bridge recorded several episodes back to back in one scene, we label them together as one chain, so the memory carries across episodes.

We built it for open-π1 (link added at release), an open, small rebuild of Physical Intelligence's π1. We release it so that others can train reasoning vision-language-action models on Bridge without labelling it again.

## What one row holds

One row per keyframe. The frames are not included. Rows point to Bridge episodes by their index in the `IPEC-COMMUNITY/bridge_orig_lerobot` copy and by their ECoT key, and the frame index is at 5 Hz.

| Column | Meaning |
|---|---|
| `chain_id`, `chain_len`, `position` | the chain, its number of episodes, this episode's place in it |
| `episode_index`, `ecot_key`, `frame`, `step_id`, `is_task` | where the keyframe sits; task keyframes also carry task-level text |
| `instruction` | Bridge's crowd-written instruction for the episode |
| `chain_task` | one cleaned instruction for the whole chain |
| `objects` | the task-relevant objects of the chain |
| `instruction_matches_video`, `task_done_at_end` | per-episode flags from the labeller |
| `memory_in`, `memory_out` | the memory before and after the step: an event line, the plan (`[x]` done, `[ ]` open), one state per object |
| `effort` | `high` or `low` |
| `think` | task-level reasoning, with object points `name (x, y)` on a 0–1000 grid |
| `subtask` | the next command |
| `motion` | motion-level reasoning, with points |
| `think_raw`, `motion_raw` | the same text before points were filled, with `{name}` placeholders |
| `points` | every filled point and where it came from |
| `model`, `mode` | the labeller and its thinking mode |

The exact text format, the cadence and the limits are in the project's `docs/reasoning.md`.

## How we made it

1. **Chains.** BridgeData V2 was recorded as continuous play. We rebuilt the recording sessions from the raw release. Episodes are joined when one follows the other in a session, the arm did not move across the gap, and the scene did not change. A chain holds at most 4 episodes; every other episode is a chain of one.
2. **Hints.** For each keyframe we collect:
   - ECoT's plan, subtask and move primitives;
   - the steering subtask;
   - the gripper's position, its state and its path over the next 2 s;
   - object points from ECoT boxes that an OWLv2 detector confirms.
3. **Labelling.** Qwen 3.5 397B (open weights, Apache-2.0) reads every keyframe's frame and hints for a whole chain and writes the text as JSON. It never writes a coordinate: it names objects, and our code fills each point from the detector or the gripper track, or leaves the bare name.
4. **Checks.** Every reply must pass a format check:
   - every id answered;
   - no digits outside the placeholders;
   - word limits;
   - plan steps never dropped or reopened;
   - the subtask belongs to an open plan step.

   A failing reply goes back once with its problems; chains that still fail are dropped.

Quality numbers from the pilot (30 chains): see the project's pilot report. Full-run numbers: TBD.

## Limits

- **Model-written text.** It can be wrong about what the frame shows: a grasp it calls successful may have slipped, or an object state may be stale. The checks test form and consistency, not truth. Check factual claims before relying on them.
- **Points.** A point is the centre of a detector box, not a contact point. Some mentions have no point because the detector found nothing.
- **Directions.** Motion directions come from the robot's own frame, as computed by ECoT, and can look mirrored in the camera image.
- **One robot.** Only WidowX scenes from BridgeData V2: toy kitchens, sinks and tabletops.
- **Instructions.** Bridge's instructions are crowd-written. Some are in other languages, misspelt or wrong. The labeller flags instructions that do not match the video and writes a cleaned chain task.

## Licences and credit

- Our text and code: Apache-2.0.
- BridgeData V2 (frames, instructions): CC BY 4.0. Cite Walke et al., 2023.
- ECoT labels (hints): MIT. Cite Zawalski et al., 2024.
- Steering labels (hints only, not redistributed): no licence stated on their card.
- OWLv2 (detector): Apache-2.0.
- Qwen 3.5 397B (labeller): Apache-2.0. The text was written by this model.
- π1 (the format): Physical Intelligence, 2026.
