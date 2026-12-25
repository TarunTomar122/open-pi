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
- **Defaults:** reasoning off, quality 1, one chunk per call, no guidance.
- **Long tasks** (the desk, and the YAM's bottles) also report how many objects were cleared on average and how often all of them were. Their first episodes are saved as MP4 with the clock and the count written on the picture, so two checkpoints can be put side by side.

## Running it

```
uv run suite_server.py --ckpt <final.pt> --ema --model-dir <checkout it was trained from>/stages/02-base-vla --stores <v2 stores>
python run.py go --server http://localhost:8800 --out runs/<name> --envs envs.json
python run.py report --out runs/<name>
python run.py compare runs/<a> runs/<b>
```

`go` picks up where it stopped. `envs.json` names each simulator's Python and variables. It holds machine paths, so it is not in the repository; the format is at the top of `run.py`.

## Files

| File | What it is |
|---|---|
| `suite_server.py`, `serving.py` | our checkpoint behind HTTP: any mix of robots in one batch, 7 or 14 numbers, two wrist views in one picture |
| `worker.py`, `suite_common.py` | the episode loop and the client |
| `sim_*.py`, `franka_desk.py` | one simulator each, in our data's units |
| `freeze.py`, `episodes.json`, `robots.json` | the frozen list and each robot's conventions |
| `reference_*.py` | released policies behind the same calls, to check the simulators |
| `check_droid_replay.py` | replays real DROID motions through the Franka's inverse kinematics |
| `test_suite.py` | a batch of mixed robots equals one call at a time |
