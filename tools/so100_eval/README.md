# Pick-and-place in simulation for the SO-100 / SO-101

It scores a run-v2 checkpoint in a closed loop on a simulated SO-101: `sim_server.py` serves the model as it would serve a real arm, `so100_sim_eval.py` drives the simulated one and counts what was grasped, lifted and placed.

| file | what it is |
|---|---|
| `so100_env.py` | the arm, the table, six tasks with seeded layouts, the success rules, a scripted hand; a second backend without physics for tests |
| `so100_sim_eval.py` | the client of `stages/02-base-vla/sim_server.py`: pictures, history, chunks, `results.json`, `rollouts.mp4` |
| `record_sim_demos.py` | demos of the scripted hand as a LeRobot folder, for `tools/so100_kit/finetune.py` |
| `test_so100_sim_eval.py` | CPU tests against the training code and a real `sim_server.py` |
| `test_record_sim_demos.py` | CPU tests from the demos through `finetune.py` and `sim_server.py` to a score |

None of these files is read by the loader or the mix cache, so they change no cache name.

## Run it

Once, where there is internet (23 MB, every file is checked against its hash). For a node without internet, copy the folder there and set `OPI_SO101_ASSETS`.

```bash
uv run tools/so100_eval/so100_env.py --fetch
```

Is the setup right? The scripted hand needs no model and no GPU for the policy, and should come out at about 100%:

```bash
uv run tools/so100_eval/so100_sim_eval.py --policy expert --layouts 5
```

Score a checkpoint on one GPU (it starts the server, runs 6 tasks x 20 layouts and stops the server):

```bash
uv run tools/so100_eval/so100_sim_eval.py --ckpt <final.pt> --robot-store "$OPI_DATA/datasets/v2/so100_v3"
```

- `--robot-store` is only for a checkpoint that reads the picture's clean latent (`--action-latent 1`); of the store it needs `meta/latent_stats.json` alone. Without that file, add `--server-args="--clean-latent skip"`, which is a different and probably lower score.
- `--ckpt` starts `sim_server.py --robot so101 --so100-arm degrees`. For a server that runs already use `--server http://127.0.0.1:8765`.
- Tested on macOS so far, not yet on a Linux node: run the scripted hand there first. Headless Linux renders with EGL (`MUJOCO_GL=egl` is set when there is no display). On a node without a GPU driver: `MUJOCO_GL=osmesa`, which needs the system's OSMesa library.
- `weights/step<N>.pt` and `ckpt/latest.pt` work as well. Do not serve `ckpt/latest.pt` with `--ema`.
- The simulator takes about 1 second per episode of the scripted hand on a laptop; with a model the time is nearly all policy calls, up to 38 per episode at the default of 4 executed rows.

Settings worth comparing, each on the same layouts: `--exec-steps 2`, `--blend 0.3` (mixes a new chunk with what earlier chunks said of the same moment, in the six joints), `--no-wrist`, `--view side|top`, `--server-args="--reasoning on"`. The output folder's name holds them all, and a folder with results is never overwritten.

## Rehearse the fine-tune

The whole way of section 6 of `tools/so100_kit/README.md`, with the simulated arm in place of a real one: record, fine-tune, score on layouts that were not recorded.

```bash
uv run tools/so100_eval/record_sim_demos.py --out sim_demos --task cube_in_bowl --episodes 12
uv run tools/so100_kit/finetune.py --ckpt final.pt --ema --data sim_demos --out sim_arm
uv run tools/so100_eval/so100_sim_eval.py --ckpt sim_arm/policy.pt --tasks cube_in_bowl --layout-start 100 --layouts 20
```

- Score the model before it on the same layouts: `--ckpt final.pt --server-args="--ema"`. `policy.pt` takes no `--ema`: it has one set of weights.
- `sim_demos/meta/sim_record.json` lists the recorded layouts. An episode in which the scripted hand fails is left out and the next layout is tried.
- Give `--view` and `--units` alike to the recorder and to the evaluator, and `--units` to `finetune.py` too.
- A good score shows that the steps fit together and that a few demos teach this table. It says nothing about a real arm.

## The arm

[MuJoCo Menagerie's `robotstudio_so101`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101) (Apache-2.0), pinned to one commit: the arm maker's own CAD model in LeRobot's present calibration, with a wrist camera and gripper contacts tuned for grasping. The SO-100 has the same joints and nearly the same links; its outside looks a little different.

Also looked at: the maker's repository ([SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101), the source of the model above, whose jaws collide as the convex hull of each whole part instead of shapes made for grasping), Menagerie's `trs_so_arm100` (another zero pose, other joint names and axes, no wrist camera) and ManiSkill 3 (an SO-100 is there, but it brings SAPIEN and needs Vulkan).

### Joint directions against `so100_calib.py`

`so100_env.py --signs` measures this table on the model: each joint moved by +20 from a pose with the gripper pointing down.

| slot | joint | when the number grows (present calibration) | measured for +20 | sign against the simulator | zero | the model's own number |
|---|---|---|---|---|---|---|
| 0 | shoulder_pan | clockwise from above, to the arm's right | tip 5.6 cm to the right | + | straight ahead | same |
| 1 | shoulder_lift | leans forward and down | tip 4.4 cm down, gripper tilts 20 down | + | middle of the range | turned over (`turned_slots [1]`) |
| 2 | elbow_flex | forearm bends down | tip 4.1 cm down, gripper tilts 20 down | + | middle of the range | same |
| 3 | wrist_flex | gripper tips down | gripper tilts 20 down | + | in line with the forearm | same |
| 4 | wrist_roll | anticlockwise from above, gripper down | turns 20 anticlockwise | + | jaws open in the arm's plane | same |
| 5 | not used | | | | | masked |
| 6 | gripper | opens | jaws 29 mm further apart | + (0 ... 100 onto the jaw's -10 ... 100 degrees) | shut | 0 ... 1 |

How it was checked:

- **By the calibration check itself.** The test runs `so100_calib.measure` and `decide` on episodes of the simulated arm. In degrees and in percent the verdict is `flip [1]`, as for the 218 training sets of the robot types `so100_follower` and `so101_follower`; in the old calibration it is `keep`. That settles lift, elbow and wrist flex.
- **By eye against training pictures.** The check above says nothing about pan, roll and the gripper. Recorded joint numbers of `so100_v3/Anybalsmith/pickplacelegocube3` (present calibration, in percent) were put into the simulator and compared with the same video frames (29 December 2026): the arm stands the same way at both ends of the pan and with folded and stretched arm, and at a roll of +63 both jaws show side by side as in the video, while at -63 only one does.
- **By LeRobot's own words.** Its [note on the calibration change](https://huggingface.co/docs/lerobot/en/backwardcomp) gives new lift = -(old lift - 90) and new elbow = old elbow - 90, which is `--units old`, and its kinematics examples use the same maker's model with the arm's degrees as they are.

| units | what it is | server flag |
|---|---|---|
| `degrees` (default) | present calibration, LeRobot's `use_degrees=true` | `--so100-arm degrees` |
| `percent` | the same in -100 ... 100; a unit is `v2_frames.SO100_DEGREES` | `--so100-arm percent` |
| `old` | before June 2025 | `--so100-arm old` |

The evaluator reads `/info` and stops when the server's robot, slots, units or turned joints do not fit the arm.

### What goes over

An `.npz` in the body of `POST /act`, as `sim_client.py` sends it (not JSON; only `/info` is). The robot tag is no part of it: the server has it from `--robot so101`.

- `image`, `wrist_image`: 640 x 480 squashed to 256 x 256 with Pillow's bicubic filter, as the SO-100 stores were packed. The wrist picture goes only to a checkpoint trained with it.
- `past_images`, `past_valid`: the front camera 5, 4, 3, 2 and 1 s ago at 5 Hz, so 25, 20, 15, 10 and 5 steps back.
- `state`: `[pan, lift, elbow, wrist flex, wrist roll, 0, gripper]` in the arm's units.
- back: `chunk_raw`, 8 absolute targets 0.2 s apart. The server has already added the state to the relative targets. Each row is reached at the end of its 0.2 s, in a straight line, because a row of the training data is the last command of its window.

## Tasks

| task | instruction |
|---|---|
| `cube_in_bowl` | pick up the red cube and place it in the white bowl |
| `brick_in_bin` | grasp a lego block and put it in the bin (LeRobot's default text, common in the training sets) |
| `cube_on_plate` | put the green cube on the blue plate |
| `ball_in_bowl` | pick up the orange ball and put it in the bowl |
| `red_not_blue` | pick up the red cube and place it in the white bowl; a blue cube is there too |
| `cube_on_square` | pick up the blue cube and place it on the green square |

Layout `n` of a task is the same on every machine. The scripted hand does all of the first 100 layouts of every task (600 of 600), so a miss is the policy's. An episode ends at success or after 30 s.

- **grasped**: both jaws on the object for 0.2 s
- **lifted**: grasped and 3 cm up
- **placed**: after that, in the place, let go of and still
- **success**: placed for a whole second
- **pushed**: it lies in the place but was never lifted; not a success
- **wrong_grasp**: the other cube was grasped

## Reading the score

- **Use it to rank checkpoints and settings, on the same layouts.** 120 episodes give a 95% interval of about plus or minus 9 points at 50%, 20 of one task about 20 points. `results.json` has the intervals.
- **It is no forecast of a real arm.** Nobody has measured how the two scores go together. The simulator has clean pictures, one camera pose per view, an arm that follows its commands almost exactly (real servos sag and lag), no delay while the model thinks, and bowls that do not move.
- **A low score can be the pictures.** No simulated frame was in the training mix. Look at `nearest_cm`, then grasped, lifted, placed: a policy that goes to the object and misses by a centimetre is a different finding from one that does not move towards it. Then look at `rollouts.mp4`.
- **A checkpoint near 0 here can still work on a real arm**, whose pictures are like the training ones. Do not drop one for this score alone.
- `chunk_jump_deg` is how far a new chunk starts from the last command. If it is large, try `--blend 0.3`. `clipped_steps` counts targets past a joint's limit.

On a real arm: calibrate with LeRobot's present routine, start folded with the jaws just over the table, use a camera opposite the arm, start the server with the same `--so100-arm` that the arm's software counts in, and move one joint at a time by hand first to compare the directions with the table above.

## Tests

```bash
uv run --python 3.12 tools/so100_eval/test_so100_sim_eval.py
uv run --python 3.12 tools/so100_eval/test_record_sim_demos.py
```

They need the Qwen3 tokenizer in the Hugging Face cache, as `test_v2.py` does. Without the arm's files the MuJoCo tests are skipped, and the rest runs on the stub.
