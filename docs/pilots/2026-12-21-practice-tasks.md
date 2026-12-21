# Pilot, 21 December 2026: practice tasks of our own

The four standard WidowX tasks have only 24 layouts each, and all of them are test layouts, so we had nowhere clean to tune settings, to check grasping early in stage 2b, or to collect the stage-5 practice runs. Today we built practice tasks with other objects, in the same simulator scene as the test tasks, and wired them into the stage-2 simulator bridge as a separate suite. The rules and the task list are in [evaluation.md](../evaluation.md), section 4.7; the code is in `stages/02-base-vla/` (`practice_tasks.py`, `practice_envs.py`, `practice_check.py`, `test_practice.py`).

![First frames of the 10 tasks, dev layout 1000](../../stages/02-base-vla/practice_sheet.jpg)

## What we built

- **10 tasks:** 8 practice tasks and 2 value-check tasks. YCB scans (strawberry, marker, pink Duplo brick, golf ball, red bowl, purple and blue stacking cups, sponge), with at most one distractor from SimplerEnv's Sprite, Fanta and Red Bull cans and its grey sponge. No object, target or instruction word is shared with the four test tasks.
- **Same scene as the test tasks:** the original SimplerEnv's flat-table WidowX environment (the class behind carrot on plate), with the same background photo, robot pose, camera, control mode, action space and 60 steps. Only the objects, layouts and success checks change, so `sim_client.py` runs them with the same conversions.
- **Layouts:** drawn from a generator seeded on task name and layout id only. Practice ids start at 1000: 1000 to 1099 are the dev split, 1100 and up the rollout split.
- **Suite and probe:** `sim_client.py --suite practice` (with `--layouts N --seed S`), and `--probe`, the stage-2b grasp probe: pick up the strawberry, strawberry in the bowl and marker in the bowl on dev layouts 1000 to 1023 with one seed, 72 episodes. `sim_eval.sh` passes these through, and `box/run.sh eval 2b:N --probe` (or `--practice`) runs them on the box.

## What we ran

The laptop has no NVIDIA GPU, and SAPIEN 2 draws through Vulkan. We ran the simulator in an x86 Linux container with Mesa's software Vulkan driver (lavapipe). Mesa 23 in Ubuntu 22.04 lacks device extensions that SAPIEN 2.2 asks for; Mesa 26.2 has them all. The simulator then ran on the CPU at about 10 seconds per 60-step episode, under x86 emulation. We installed only the packages the simulator and the client need, not the full locked environment, so these runs check the tasks and the wiring, not the pinned environment itself.

1. **Laptop tests** (`uv run stages/02-base-vla/test_practice.py`, no simulator): the registry rules, no overlap with the test tasks, repeatable layouts on 150 ids per task, the id ranges, and the client's refusals. All pass.
2. **Contact sheet** of the first frame of each task on layout 1000 (above).
3. **Scripted expert** (`practice_check.py --expert 10`, dev layouts 1000 to 1009). It reads the true poses and moves the gripper with the same delta-pose actions a policy sends: up above the tallest object, over the source, down, close, up, over the target, down, open.

   | Task | Class | Expert success (10 layouts) | Misses |
   |---|---|---|---|
   | strawberry in the bowl | practice, probe | 10/10 | — |
   | marker in the bowl | practice, probe | 9/10 | 1 grasp missed |
   | strawberry in the purple cup | practice | 9/10 | 1 grasp missed |
   | strawberry on the sponge | practice | 10/10 | — |
   | golf ball in the blue cup | practice | 9/10 | 1 ball slipped after the grasp |
   | pick up the strawberry | practice, probe | 10/10 | — |
   | pink lego on the sponge | practice | 10/10 | — |
   | golf ball in the bowl (strawberry present) | practice | 8/10 | 1 grasp missed, 1 succeeded then fell out by the last step |
   | marker on the sponge | value-check | 8/10 | 2 grasps missed |
   | pink lego in the bowl | value-check | 10/10 | — |

   93 of 100 episodes succeed at the last step. The grasp flags put every miss at the grasp: either the object was never held, or it was held and then slipped or fell out. We watched the first clip of each task, not every episode. Two tasks sit at 80%, under the 90% bar of section 4 and over the 70% line for dropping a task; with 10 layouts each that is within noise of 90%, and we will rerun them on more layouts before we freeze the list.

4. **The policy path in the real simulator:** `sim_server.py --random qwen3 --tiny` (random weights, small laptop config) on the laptop, and `sim_client.py --suite practice` in the container, 2 dev layouts per task for all 10 tasks. All 20 episodes ran to 60 steps with 15 policy calls each; success 0 with random weights, as expected. The grasp and moved-object flags reached `results.json` per task (random actions knocked a wrong object in 3 of the 10 tasks). The episode, the summary (suite, task classes, split, layout ids) and the refusal to touch the run page behaved as designed.
5. **The stand-in path** that `box/run.sh` uses in smoke mode (`--dry-run`, no simulator): the probe preset, 72 episodes, success 0 with random weights, results file and summary fields as expected. The test suite's dry run still works too.
6. **Refusals from the command line:** the test suite refuses layout 1000 and the practice tasks; the practice suite refuses layout 500, the test tasks, and a run from 1090 to 1113 that would cross from dev into rollout; `--probe` without `--suite practice` is refused.

## What we changed on the way

- **The plum is out.** At 5.4 to 5.7 cm it wedges between the WidowX fingers: after the gripper opens, the plum stays and rises with it. The strawberry (4.4 to 4.8 cm) and the golf ball (4.3 cm) do not.
- **The Duplo brick does not fit the stacking cups.** The cups taper, and the 6.6 cm brick rests across the rim. The brick goes on the sponge instead, and the strawberry goes in the purple cup.
- **At most one distractor.** With two upright cans (12 to 13 cm tall) the camera often lost sight of a task object.
- **The expert travels above the tallest object.** A straight path from the start pose knocked over a Red Bull can.
- **The YCB collision meshes are split into their convex pieces** before loading. SAPIEN 2 would otherwise wrap a bowl's pieces in one convex hull and objects would rest on top of a solid lump.
- **"Orange" is not a colour word here.** The orange is a reserved test object, so we use the purple cup, not the orange one.

## Limits

- **No GPU timing.** The probe is 72 episodes. On the CPU the simulator alone took about 10 seconds an episode; with a GPU renderer and the 2.8B model (about 0.1 to 0.25 seconds a call, 15 calls an episode) we expect the probe to take about 10 to 15 minutes. We will replace this with the first measured time.
- **The simulator is the original SimplerEnv, not the ManiSkill 3 port** that section 1 of evaluation.md planned for practice runs. The port is not set up yet; when it is, the registry and the layouts carry over, and `practice_envs.py` needs a port version.
- **The scripted expert is open-loop and simple.** Its misses are mostly round objects slipping at the grasp; a task under 90% may need a better expert rather than a different task.
- **The stage-5 rollout collector is not written.** The rollout split (ids 1100 and up) exists and the client runs it; saving frames, actions and success labels for the value expert is still to do.
