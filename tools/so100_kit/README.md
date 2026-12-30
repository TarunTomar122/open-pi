# Run the policy on your SO-100 or SO-101

> **Not yet tried on a real arm.** This kit has never moved a real SO-100 or SO-101, and it has never run with the real checkpoint. It was tested with made-up arms, made-up cameras and a tiny test model only. Treat your first run as the first test.

You need a calibrated follower arm, a front camera, ideally a wrist camera, [uv](https://docs.astral.sh/uv/), and a computer with an NVIDIA GPU for the model. The arm's computer can be another one. Run everything from the top of this repository.

> **Safety.** Clear the space around the arm and keep a hand on its power switch.
> - The client limits each joint's speed and range, but it does not know where your table is: a slow, allowed move can still touch it.
> - **The arm does not just stop on Ctrl+C.** It holds still for a second, goes slowly **back to where it started**, and then goes **limp**. An error (a lost camera, a server that does not answer) and the end of the time do the same. A second Ctrl+C makes it go limp at once, wherever it is. To stop it on the spot, use the power switch, and hold the arm.
> - **Start in a pose that holds itself up**, best folded at rest. The arm goes limp there at the end. A raised arm falls.
> - If the USB cable comes out, the client cannot switch the motors off. They may go on holding or pushing. Hold the arm and use the power switch. The same after a crash or `kill -9`. Ctrl+Z counts as Ctrl+C here.
> - **Keep fingers out of the jaws.** By default they turn at up to 75 of their 0 to 100 a second, about 90° a second, so they shut fully in little more than a second.
> - Are the motors still on from an earlier run? Hold the arm before you start again, or switch its power off first: it goes limp for a moment while the motors are set up.
> - An object in the jaws comes back with the arm, and drops when the motors go limp.

## 1. Start the model (GPU computer)

```bash
uv run stages/02-base-vla/sim_server.py --ckpt final.pt --ema --port 8000 \
    --robot so101 --so100-arm degrees --robot-store so100_v3
```

- Use `final.pt`. Do not use `--ema` with `ckpt/latest.pt`.
- Keep `--robot so101 --so100-arm degrees` for an SO-100 too, with or without a wrist camera.
- **Must the jaws open well past 44 of 100, say to 60 or more?** By default they cannot: the model opens them as a share of what the training arms used, which ends at about 44. Add `--so100-gripper 0,80` to the command: what the gripper reads shut, and as wide open as your task needs. To find the second number, open the limp jaws by hand around the object, with a little room, and read the gripper's `now` in a dry run (section 4). If you use `--joint-signs` or `--joint-offsets` for the gripper, convert first: with sign 1 it is `now` + offset, with sign -1 it is 100 - `now` + offset; shut is then the smaller number, near 0. Use 0 for shut unless the closed jaws read clearly above it, and never read it with an object between them. Then restart the server. Do not simply give `0,100`: on recordings of 30 new arms the gripper's error was then a third higher than without the option. For smaller openings leave it out.
- `so100_v3` is a folder that holds one small file from us, `so100_v3/meta/latent_stats.json`. Keep the folder's name. The model also reads each picture through the Wan video encoder. Fetch that once with `uv run stages/00-set-the-table/data/p8_latents.py --fetch`. Without the two, replace `--robot-store so100_v3` with `--clean-latent skip`.
- Wait for `serving on http://127.0.0.1:8000`. Several clients can be connected, and the model answers one call at a time. With `--reasoning on` use one arm: a second one would switch its motors on and then get no chunk until the first one disconnects.
- Is the arm on another computer? Run `ssh -N -L 8000:127.0.0.1:8000 <gpu computer>` there and leave it open.

## 2. Calibrate and check the arm

Use LeRobot **0.7.1**, as the commands here do. The client refuses other versions, unless you add `--allow-lerobot-version`: they talk to the motors in other ways.

The model expects LeRobot's present calibration (since June 2025). If yours is older, calibrate again, and move every joint to **both ends** of its range:

```bash
uvx --from "lerobot[feetech]==0.7.1" lerobot-find-port
uvx --from "lerobot[feetech]==0.7.1" lerobot-calibrate --robot.type=so101_follower --robot.port=<port> --robot.id=my_arm
```

Then check it. Nothing moves; you move the limp arm by hand when asked:

```bash
uv run --with "lerobot[feetech]==0.7.1" tools/so100_kit/so100_client.py --port <port> --id my_arm --check-calib
```

| Order | Joint | Folded at rest | The number goes up when |
|---|---|---|---|
| 1 | shoulder_pan | 0 | the arm turns to its own right |
| 2 | shoulder_lift | about -100 | the upper arm leans forward |
| 3 | elbow_flex | about +97 | the elbow folds |
| 4 | wrist_flex | any | the gripper points further down |
| 5 | wrist_roll | about 0 | the gripper rolls anticlockwise, seen from behind |
| 6 | gripper | 0, shut | the jaws open (100 is wide open) |

**WARN?** Calibrate again first. If a joint still counts the other way, the check prints the option that fixes it, such as `--joint-signs=1,-1,1,1,1,1`. Add it to every command below. It changes what goes in and what comes out alike, never the model.

## 3. Cameras

- **Front:** in front of the arm or to its side, looking down at about 45°, with the whole arm, the object and the target in view. Fix it firmly.
- **Wrist:** on the gripper, with the tips of the jaws and what is below them in view. No wrist camera? Add `--no-wrist`.
- Even light, a plain table, 640 x 480. `uvx --from "lerobot[feetech]==0.7.1" lerobot-find-cameras opencv` lists the camera numbers.

## 4. Dry run, then go

```bash
uv run --with "lerobot[feetech]==0.7.1" tools/so100_kit/so100_client.py --port <port> --id my_arm \
    --front-cam 0 --wrist-cam 1 --task "pick up the red cube" --dry-run --preview seen.jpg
```

The arm stays limp and the client prints `now > target` for each joint. Open `seen.jpg`: front on the left, wrist on the right. Move the arm by hand near the object: the targets should lead towards it. Then put the arm in its start pose (one that holds itself up) and run the same command **without** `--dry-run`. It checks the calibrated ranges again, says which camera is which, saves a picture of what they see, and asks before it moves.

**The very first live run: one arm, light and empty, and a hand on the power switch.**

1. Run with `--seconds 5`. Let it finish and go limp.
2. Move the limp arm by hand to another pose that holds itself up, and run the same command again. Watch the moment the motors come on: the arm must **not** jump back to where it was. The client writes the present position to the motors before it switches them on, but nobody has seen this on a real arm yet. If it jumps, switch the power off and tell us.
3. Press Ctrl+C in the middle of a run once, and see that it comes back and goes limp.

**Speed.** A joint moves at most 5° in a step of 0.2 s, which is 25° a second, whatever `--hz` is. Every start, also after a pause, begins at a fifth of that and reaches it after 2.5 s of motion. `--max-step-deg` changes the limit. The jaw has its own limit, `--max-step-gripper` (15 of 0 to 100 a step). No joint and no jaw is commanded faster than 90° a second, in real degrees by your arm's own calibration: `--max-step-deg` above 18 is refused, and a faster jaw is held to 90. The motors get at least 20 commands a second, so the limit holds between steps too. A joint that something pushes or lets go of can still move faster than its commands.

No arm at hand? `uv run tools/so100_kit/so100_client.py --mock-robot --seconds 10` tests the server and the network.

## 5. Test on recordings (optional, no arm)

```bash
uv run tools/so100_kit/replay_check.py --server http://127.0.0.1:8000 --data <your LeRobot dataset folder> --out replay.json
```

It sends recorded episodes through the server and compares the targets with what the person did. Look at the "correlation of the move" of the whole chunks first: it should be clearly above 0. An error below "standing still" is good too, but an error near it says little: it hardly grows when the model is given a wrong position. A joint far below 0 probably counts the other way. A packed store works too, such as `--data datasets/v2/so100_v3`, whose held-out episodes it takes.

## When something is wrong

| What you see | What to do |
|---|---|
| A joint moves the wrong way | Ctrl+C, then `--check-calib` |
| "far outside where the training arms worked" | Usually the calibration. Otherwise start from a more ordinary pose |
| `clamped` on many lines | The model wants to move faster than allowed. In the first seconds that is the slow start. Later, and only if the direction is right and the runs so far were calm, raise `--max-step-deg` in small steps (5 is the default, 18 the most) |
| The arm hesitates, or "slow network" | Answers should take under 0.2 s, and past 1.6 s the arm holds. Add `--compress`, or `--blend-k 0 --exec-steps 4` for fewer requests |
| The jaws do not open wide enough | Start the server with `--so100-gripper` (section 1) |
| Sluggish or late at the grasp | `--blend-k 0` follows the newest chunk alone (see below) |
| Shaky | `--blend-k 0.01` is smoother (see below). More light, a firmer camera |
| "calibration looks wrong, so the arm does not move" | Calibrate again and move each joint to both ends. `--allow-odd-range` only if the range is right for your arm |
| "no policy server" | Is it still loading? After a lost network connection, restart the server |
| The preview is dark, or shows the wrong camera | Swap `--front-cam` and `--wrist-cam`; check the light |

**`--blend-k`** says how overlapping chunks are averaged. Each gets the weight exp(-k × i), and i = 0 is the **oldest**. So:

- below 0, the **newest** chunk counts most. The default is -0.3.
- above 0, the **oldest** counts most, as in ACT. ACT's 0.01 is close to a plain mean: smoother, and slower to react.
- 0 uses the newest chunk alone.

The gripper is never averaged. It follows the newest chunk, so that the jaws do not stop half shut.

Developers: `uv run --python 3.12 tools/so100_kit/test_so100_kit.py` tests all of this without an arm.
