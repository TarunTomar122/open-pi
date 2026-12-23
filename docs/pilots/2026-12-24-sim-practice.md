# Practice runs for the value expert (collected 23 December 2026)

The value expert has to learn what success and failure look like, and real robot failures are scarce. So we made our own: 2,400 simulated WidowX episodes on our 8 practice tasks, half wins and half failures, each labelled by the simulator. They are packed as the v2 source `sim_practice`.

## 1. Result

| | |
|---|---|
| Episodes packed | 2,400: 1,200 wins and 1,200 failures, 150 of each on every task |
| Policies | 990 from our 2b model at step 10,000 (447 wins), 1,410 from a scripted expert with mistakes (753 wins) |
| Frames | 117,127 at 5 Hz, 256 × 256; 112,198 for training (43% from wins), the rest for validation |
| Validation | 97 episodes; all runs of a layout are on the same side of the split |
| Copy | the private Hugging Face dataset `tarat122/open-pi-sim-practice`, 2.95 GB. We checked that it is private and that it does not open without a login |
| Cost | about $4 of the $25 cap (section 6) |

| Task | Wins | Failures | 2b wins | 2b failures | Expert wins | Expert failures |
|---|---|---|---|---|---|---|
| put the golf ball in the blue cup | 150 | 150 | 74 | 75 | 76 | 75 |
| put the golf ball in the bowl | 150 | 150 | 75 | 75 | 75 | 75 |
| put the pink lego on the sponge | 150 | 150 | 61 | 75 | 89 | 75 |
| put the marker in the bowl | 150 | 150 | 32 | 48 | 118 | 102 |
| pick up the strawberry | 150 | 150 | 0 | 45 | 150 | 105 |
| put the strawberry in the bowl | 150 | 150 | 75 | 75 | 75 | 75 |
| put the strawberry in the purple cup | 150 | 150 | 55 | 75 | 95 | 75 |
| put the strawberry on the sponge | 150 | 150 | 75 | 75 | 75 | 75 |
| **all** | **1,200** | **1,200** | **447** | **543** | **753** | **657** |

**One thing must happen before training:** apply `tools/sim_practice/sim_practice_v2.patch` to the v2 code (section 5).

## 2. How we made them

**Kept apart from the tests.** We used the 8 practice tasks only, never the four test tasks or the two value-check tasks. All layout ids are 1100 or higher, clear of the ids we use for tuning (1000 to 1099).

**New tables.** The simulator puts a photo behind the robot, and it is the same photo in every test. We replaced it with 16 other table scenes built from free (CC0) photos: wood, stone, cloth, denim, painted planks. The task and the layout id pick the table, so both policies see the same scene for the same id.

**Two policies.**

- **The 2b model** ran 6,535 episodes and won 567 (9%). We kept at most 75 wins and 75 failures per task.
- **The scripted expert** knows where the objects are and succeeds about 93% of the time when clean. We gave it mistakes: a grasp in the wrong place, a wrong turn, a shaky hand, a grip that closes too soon, a drop on the way, or the wrong object. Every episode draws its own amount. It ran 2,400 episodes and won 1,283 (53%). Lego, golf ball in the cup and strawberry on the sponge needed smaller mistakes to get near half, and picking up the strawberry needed bigger ones.

**The label** is the simulator's own check at step 60, the same rule as in our tests. 5% of the failures had succeeded for a moment and then lost it.

**Trimming.** Every simulated episode lasts 60 steps, even when the work is done at step 30. We cut the idle end: a win stops 1 second after the success that lasts, and a failed expert run stops 1 second after its plan ends. A failed 2b run keeps all its steps, since 2b never stops trying.

**Actions** follow Bridge's rule: the next state minus this one. The command we actually sent is kept in an extra column. Numbers are scaled with Bridge's statistics, and 99.8% of them fall inside Bridge's range.

## 3. Can the label be guessed without looking?

0.5 is chance. The first three are cross-validated.

| Fact | AUROC |
|---|---|
| Table photo | 0.53 |
| Task and table photo | 0.48 |
| Task and policy | 0.52 |
| The robot grasped the object at some point | 0.83 |
| Episode length (short means a win) | 0.85 |

The table and the policy give nothing away. The last two do, because a win needs a grasp and ends early. **When reading the value expert's score on these runs, compare it with 0.85, not 0.5.**

## 4. The 2b model struggles on new tables

We also ran 2b on the original test photo, on 200 layouts. 195 of them were run on the new tables too:

| Same 195 layouts | Wins | Grasped the object |
|---|---|---|
| Test photo | 38 (19%) | 106 (54%) |
| New tables | 14 (7%) | 60 (31%) |

Only the photo changed. So the pipeline works, and much of what 2b can do in the simulator depends on the familiar background. The test-photo runs are not in the packed set.

## 5. What to change in v2

**The patch.** `tools/sim_practice/sim_practice_v2.patch` applies to `v2-wrist` (tested on c135350, which already has SOAR). It does four things:

1. adds the source `sim_practice`;
2. passes on the store's `domain`. Without this the loader calls these runs real, and v2 balances wins against failures separately for real and simulated data;
3. gives simulator pictures no video target, so these runs train the value expert and the quality-conditioned policy only;
4. sets the mix.

**The mix.** SOAR is in, so practice runs get 2%. In `stages/06-v2-data/v2_frames.py`:

```
FAILURE_MIX = {"droid_fail": 0.045, "soar": 0.035, "sim_practice": 0.02, "roboarena_fail": 0.01, "armnetbench_fail": 0.01}
FAILURE_MIX_FINISH = {"droid_fail": 0.015, "soar": 0.012, "sim_practice": 0.007, "roboarena_fail": 0.003, "armnetbench_fail": 0.003}
```

The totals stay 12% and 4%. The first line is the plan already written in that file; the finish line is ours, the same mix scaled down by three. If SOAR is dropped, give `sim_practice` 0.03 and spread the rest over the real failures.

**Names.** The store has `sim_data` and `match_group` (the task) for every episode. There is no wrist folder, so v2 marks the wrist view as missing.

**Two choices to confirm.**

- *Wins train the policy only at a low quality level*, like the failures. That is how v2 treats every `role="value"` source. Setting `role` to `bc` in the store's `info.json` would make them demonstrations instead. We did not, because many are clumsy or scripted.
- *Licence.* The pictures show ManiSkill objects, which we treat as non-commercial (CC BY-NC 4.0). That is why the dataset is private. Decided 23 Dec: the public v2 weights do not train on them (sim_practice is 0% in the v2 mix). The set is kept for research-only runs, where its wins still train the policy only at low quality.

## 6. Cost

| Run | Episodes | Cost |
|---|---|---|
| Expert, pilots | 480 | $0.10 |
| Expert, main run | 1,920 | $0.26 |
| 2b, pilots | 200 | $0.46 |
| 2b, main run (3 GPU containers, 17 minutes) | 6,230 | $2.63 |
| 2b, extra strawberry failures | 105 | $0.10 |
| 2b on the test photo | 400 | $0.40 |
| **Total** | **9,335** | **$3.94** |

These are our own estimates from run time and list prices. Packing on a CPU and sending 2.95 GB to Hugging Face (about $0.10) come on top. Every container had a hard time limit and stopped by itself.

## 7. Tests

| Test | What it shows | Result |
|---|---|---|
| `test_store.py` on the set downloaded back from Hugging Face | loads through `V2Frames`, `V2Source` and `V2Mix`; labels, actions, split, tasks and mix share are right | pass, on `v2`, `v2-tier1`, `v2-wrist` and the patched `v2-wrist` |
| `check_model.py` on 64 samples | the model side's own code, with the v2 recipe, gives them value targets in the "sim" domain, policy targets at a low quality level only, and no text or video target | pass, on the patched `v2-wrist` |
| Looking | 16 packed episodes, one win and one failure per task, 8 frames each | the label fits what the frames show in all 16 |

`test_failure_mix` in `stages/06-v2-data/test_v2_data.py` fails on `v2-wrist` with and without the patch: it still expects `droid_fail` at 0.075. Nothing here has been trained.

## 8. Limits

- 2b never won "pick up the strawberry" (0 of 130), so all 150 wins on that task are scripted.
- The expert moves in straight lines and does not look like a learned policy. Its share of the wins is 63%.
- There are only 8 tasks with a handful of objects, all in one simulator with one camera.
- We looked at 16 packed episodes and 16 pilot episodes, not all 2,400.

## 9. Running it again

```
export MODAL_ENVIRONMENT=<env>
modal run tools/sim_practice/app.py::expert --layouts 1100-1399 --containers 2 --minutes 30
modal run tools/sim_practice/app.py::policy --layouts 1100-1999 --containers 3 --minutes 42
modal run tools/sim_practice/app.py::pack --push
hf download tarat122/open-pi-sim-practice --repo-type dataset --local-dir "$OPI_DATA" --exclude README.md .gitattributes
uv run tools/sim_practice/test_store.py --code <v2 checkout> --store $OPI_DATA/datasets/v2
uv run tools/sim_practice/check_model.py --code <patched v2-wrist checkout> --store $OPI_DATA/datasets/v2
```

The expert's mistake sizes for the main run: `--levels '{"practice_lego_on_sponge":0.5,"practice_golf_ball_in_blue_cup":0.7,"practice_pick_up_strawberry":1.3,"practice_strawberry_on_sponge":0.8}'`.
