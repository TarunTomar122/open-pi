# The eval suite: four robots, seventeen tasks

One of our checkpoints runs closed loop on four simulated robots, always on the same layouts and seeds (`episodes.json`). Each robot gets one score, and the suite's score is the plain mean of the four.

| Robot | Simulator | Tasks | Episodes |
|---|---|---|---|
| WidowX | SimplerEnv | spoon on towel, carrot on plate, stack cube, eggplant in basket | 288 |
| Google Robot | SimplerEnv | pick coke can, move near, open drawer, close drawer, apple in drawer | 216 |
| Franka | MolmoSpaces v0.2.9 | pick, place, open, close | 200 |
| two-arm YAM | ABC-Sim | handover, mug, rack, bottles | 200 |
| Franka, beside the score | MolmoSpaces v0.2.9 | clear the desk: five objects into a box | 30 |

## The rules

- **Success** is the task's own condition at the last step of the step limit, with no early stop. Published numbers often count success at any moment. We log that too (`success_ever`), but it is never the score.
- **A robot's score** is the plain mean of its tasks. A robot whose list is incomplete gets no score.
- **One folder, one model.** `run.json` names the run, the step, raw or EMA, the server's settings and a digest of the weights in memory, and every episode carries a stamp of them (`identity.py`). `go` refuses a folder that holds another model's episodes and says what differs. `--force` moves those episodes into `old-<time>/` and starts again. If the server changes model halfway, the run stops and that episode is not kept.
- **The code counts too.** The same weights behind other code are another policy, so the server's files and the client's (of the simulators, only a robot's own) are hashed into the stamp. After an edit `go` refuses the folder and names the files. If the change cannot matter to a score, a comment for example, `--force-code` goes on: `run.json` keeps both versions, and every report says how many episodes each one played. The versions of the simulators themselves are not checked.
- **One run at a time in a folder.** `go` holds `run.lock` while it runs. A second one is refused, also with `--force`. The lock of a run that died is taken over: at once on the same machine, after two minutes without a sign of life on another. A worker reads `run.json` again before every line it writes, and stops if the folder is no longer its model's.
- **Every number has a 95% range.** Per task it is Wilson's. The WidowX's three seeds of one layout count as three draws only as far as they differ. `compare` gives each run's difference from the first one with its own range, from redrawing whole layouts, the same ones for both runs. Both runs met the same layouts with the same noise, so that range is usually narrower than the two scores' ranges suggest. A difference counts as clear only if its range excludes 0 and a sign-flip test gives p < 0.05, which takes at least 6 layouts that end otherwise.
- **Broken calls are never silent.** A call with an infinite or missing number is printed as a WARNING and makes the exit code 4. A robot with more than 1 broken call in 1,000 gets no score.
- **Defaults:** reasoning off, quality 0 (behaviour cloning; run v2 never switches its quality token on), one chunk per call, no guidance.
- **Long tasks** (the desk, and the YAM's bottles) also report how many objects were cleared on average and how often all of them were. Their first episodes are saved as MP4 with the clock and the count written on the picture, so two checkpoints can be put side by side.

## Running it

```
uv run suite_server.py --ckpt <final.pt> --ema --model-dir <checkout it was trained from>/stages/02-base-vla --stores <v2 stores>
python run.py go --server http://localhost:8800 --out runs/<name> --envs envs.json
python run.py report --out runs/<name>
python run.py compare runs/<a> runs/<b>          # each against the first, episode by episode
```

Leave `--ema` out for the raw weights. It takes the evaluation EMA of `train.py --eval-ema`, from a `final.pt`, a `weights/step<N>.pt` or a `ckpt/latest.pt`, and nothing else: the self-flow teacher that a `latest.pt` also holds is refused, whatever the code in `--model-dir` does with it.

The server takes each robot's state clip, action clip and action scale from the checkpoint, and `--tags split` is the default. The action scale (`OPI_V2_ACTION_SCALE`, 26 December) says how a chunk goes back to metres and degrees: `symmetric` around no movement, or `range`, the 1st to 99th percentile, which is also what a checkpoint without the setting gets. The server stops at start if the checkpoint was trained with other robot tags, if a robot's clips or scale are not the checkpoint's, or if the code in `--model-dir` does not know its scale.

**An SO-100 or SO-101 of your own.** Add `--so100-arm degrees` (or `percent`, or `old`), and the server also serves the robots `so100` and `so101` to an arm no training set had, with no statistics of its own. Run v2 trains these arms on relative targets with one scale in degrees for everybody, and that scale is in the checkpoint. The option only says how the arm counts its joints: LeRobot's present calibration in degrees, the same in percent of each joint's range, or the calibration from before June 2025. For percent the checkpoint also has to say how many degrees a unit was in its run (`so100_degrees`), or the server stops. It refuses a checkpoint without the scale, and stops if `OPI_V2_SO100_RELATIVE` or `OPI_V2_SO100_SCALE` is set to something else than the checkpoint's (`--allow-mismatch` turns this into a warning; the checkpoint's numbers are used either way). There is no SO-100 simulator in the suite, so these robots have no score here.

Exit codes of `run.py`: 0 done; 1 stopped, with the reason; 2 a wrong command line; 4 done, but with broken calls; 5 episodes are missing, so run it again.

`go` picks up where it stopped. `envs.json` names each simulator's Python and variables. It holds machine paths, so it is not in the repository; the format is at the top of `run.py`.

## Controls: released policies on the same list

We ran one released policy per new simulator (25 Dec 2026), to check the simulators before scoring our own. In percent:

| Policy | Task | Episodes | Last step | Any time | Published |
|---|---|---|---|---|---|
| Fractal (open-pi-zero), Google Robot | pick coke can | 75 | 96.0 | 97.3 | 97.8 |
| | move near | 60 | 76.7 | 85.0 | 78.4 |
| | open drawer | 27 | 37.0 | 44.4 | 51.7 |
| | close drawer | 27 | 81.5 | 81.5 | 74.7 |
| | apple in drawer | 27 | 29.6 | 29.6 | 46.1 |
| | **suite score** | 216 | **64.2 ± 6.4** | | |
| pi0.5-DROID (joint positions), Franka | pick | 50 | 2.0 | 26.0 | 36.4 |
| | place | 50 | 6.0 | 12.0 | 13.6 |
| | open | 50 | 8.0 | 18.0 | 22.7 |
| | close | 50 | 70.0 | 76.0 | 65.1 |
| | **suite score** | 200 | **21.5 ± 4.4** | 33.0 | 34.5 |
| | clear the desk | 30 | 1.87 of 5 cleared, all in 16.7 | | |
| ABC-DiT, two-arm YAM | handover (its finetune) | 50 | 38.0 | 76.0 | 90 (18 of 20, any time) |
| | mug | 50 | 42.0 | 50.0 | none |
| | rack | 50 | 36.0 | 58.0 | none |
| | bottles | 50 | 90.0, 3.62 of 3.8 cleared | 92.0 | none |
| | **suite score** | 200 | **51.5 ± 6.3** | | |

- **The Franka's published numbers fit the any-time rule.** The paper does not say which rule it used. MolmoSpaces' own PI config stops at the first success, and pi0.5 often lifts an object and then lets go. On 16 pick episodes MolmoSpaces' own loop, with the same checkpoint, succeeded on 2.
- **Few episodes per task.** The error range of one task is about ± 13 points at 50 episodes and ± 18 at 27, so compare robots' scores, not single tasks.
- **Our own code against the old client:** the v1 checkpoint at step 5,000 (EMA) scores 8.7 ± 3.4 on the WidowX's 288 episodes; `sim_client.py` gave 8.3 on 96. That ± counted the three seeds of a layout as three layouts, so it may be too narrow; `run.py report` gives the new one.
- **The reference servers** have no weights digest. `go` tells them apart by name and settings only.

## Files

| File | What it is |
|---|---|
| `suite_server.py`, `serving.py` | our checkpoint behind HTTP: any mix of robots in one batch, 7 or 14 numbers, a left and a right wrist picture for two arms |
| `run.py` | the driver, the report and the comparison |
| `identity.py` | which model and which code an episode belongs to |
| `worker.py`, `suite_common.py` | the episode loop and the client |
| `sim_*.py`, `franka_desk.py` | one simulator each, in our data's units |
| `freeze.py`, `episodes.json`, `robots.json` | the frozen list and each robot's conventions |
| `reference_*.py` | released policies behind the same calls, to check the simulators |
| `check_droid_replay.py` | replays real DROID motions through the Franka's inverse kinematics |
| `test_suite.py` | a batch of mixed robots equals one call at a time; every robot gets the checkpoint's scale; a new SO-100 gets its joint targets back |
