# Pilot: π1-style reasoning labels on Bridge chains (21 December 2026)

We labelled 30 chains twice, with Qwen 3.5 397B thinking off and with medium thinking, to check the format, the pipeline, the quality and the cost before any full run. The spec is in [reasoning.md](../reasoning.md).

## Setup

- **Episodes.** 30 chains, 69 episodes, 708 keyframes (401 task steps):
  - 20 chains of 2 to 4 episodes, picked round-robin over task folders from rss and icra recording sessions (bridge_data_v2 was still being indexed when we picked);
  - 10 single episodes.
  - By length: 10 chains of one episode, 8 of two, 5 of three, 7 of four.
- **Chains.** Every link is "continuous" in the P14 sessions table, and all 39 passed the image test (change share at most 0.033, median 0.001). On the chain sheet, A's last frame and B's first frame show the same scene in every pair. The first pilot, which joined consecutive ECoT ids, kept 8 of 83 candidates, and only 2 of those 8 were real neighbours (P14 report).
- **Hints.** OWLv2 confirmed 90% of the ECoT boxes on these keyframes (878 of 976).
- **Labeller.** `Qwen/Qwen3.5-397B-A17B-FP8` (Apache-2.0 on its card), through an OpenAI-compatible endpoint, with at most 4 requests at once.
  - **off:** the chat template's thinking switched off.
  - **medium:** thinking on with a 2,048-token budget.

  The server rejects `reasoning_effort` for this model, so the budget is the only effort control.

## What we changed during the pilot

The first prompt asked the model to write and copy the whole plan at every step. On the first 9 chains only 4 replies passed, even after a repair turn. The model dropped the earlier episodes' steps when a new episode began, reworded steps, and wrote plans of up to 11 steps for four-episode chains.

We changed three things, then relabelled everything from scratch:
1. **The plan has one step per episode, written once per chain.** Each memory carries only a done flag per step, and our code writes the plan out. This also matches the plan-to-segment rule from the sessions research.
2. **The checker allows 25% over each word limit.** The lengths report still counts every overshoot.
3. **Two subtask slips with one right answer are fixed in code and logged:**
   - "done" while a step is still open becomes the next open step;
   - anything else once every step is done becomes "done".

   The subtask may also belong to a step finished at this or the previous task step: a release or back-away move.

The numbers below come from the final version. Both modes ran with the same code.

## Results

| | thinking off | medium thinking |
|---|---|---|
| Chains valid after one repair turn | 28 of 30 | 28 of 30 |
| Valid on the first try | 13 of 30 | 15 of 30 |
| Most common problem before repair | a done list with the wrong length (71 times); a subtask that matches no open step (34) | a subtask that matches no open step (39); a done list with the wrong length (46) |
| Subtask in the same phase as the steering subtask | 56% | 66% |
| Subtask in the same phase as the ECoT subtask | 44% | 48% |
| Motion text names one of ECoT's move directions | 91% | 91% |
| Motion text says "open" or "close" where ECoT's gripper changes | 80% | 78% |
| Object mentions with a point: detector / gripper track / none | 36% / 40% / 24% | 35% / 38% / 28% |
| Plan steps reopened or lost | 0 | 0 |
| Episodes flagged "instruction does not match the video" | 1.6% | 6.3% |
| Effort high / low, task steps | 241 / 120 | 230 / 131 |
| Mean words: think, subtask, memory, motion | 21, 5, 51, 17 | 21, 5, 50, 16 |
| Input tokens per episode (repairs included) | 7,871 | 7,538 |
| Output tokens per episode (repairs included) | 1,835 | 2,990, of which about 1,230 thinking |
| Median seconds per reply | 201 | 329 |
| Wall time for 30 chains, 4 at once | 46 min | 70 min |

Both runs dropped the same two chains, for different reasons:
- **c001730:** a subtask with no matching plan step ("stop pouring" with thinking off; "grasp the toe in the trash bin" with medium);
- **c048592:** the subtask named "the silver pot" while the plan step did not, with thinking off; a 26-word low-effort think field, with medium.

**Points.** The model names objects that the ECoT hints never boxed, such as "knife", "broccoli" or "stove". A second OWLv2 pass on those names raised the share with a point from 22% to 36% (thinking off), but a quarter of mentions still get none. Most misses are small or thin objects (knives, spoons) and big parts of the scene (stove, sink, drainer).

## What we saw

We read about 25 task keyframes per mode on the sheets, the side-by-side page and in the table itself.

- **The text is grounded and useful.**
  - The think field says where the gripper is, whether the last subtask worked ("closed around the red strawberry, lifting it from the silver pot; the grasp worked") and what comes next.
  - Subtasks run reach → grasp → carry → release in step with the steering labels.
  - Plan flags flip at sensible moments, and the memory carries over between episodes: "the spoon is still on the tray, so its step stays done".
- **The mistakes are small but real.**
  - A low-effort think and its motion text sometimes disagree about whether the object is held yet.
  - "release" sometimes comes one task step early or late.
  - A few states go stale ("yellow towel: empty").
  - The gripper point comes from ECoT's track and is sometimes off by a few dozen grid units.
- **Thinking on does not clearly beat thinking off.**
  - With thinking on, the subtask phase agrees with the steering subtask more often (66% vs 56%), and the scene descriptions are slightly richer.
  - It flags more of the crowd-written instructions as not matching the video: 4 episodes against 1. The 4 we checked look right ("blender" for a mushroom, "orange towel" for a yellow one).
  - It is no better on points, and in one of the five pairs we compared in full, its motion text contradicts its own think field.
  - It costs 63% more output tokens and 50% more time.

  We lean towards thinking off for the full run, but the side-by-side page is there for the user to judge.

## Time and cost

The endpoint reports tokens, not money, so we give tokens and an assumed price ($0.60 in, $3.60 out per million, near public hosted prices for open models of this size). Swap in the real rate with `p13_check.py --price-in --price-out`.

| Full run | thinking off | medium thinking |
|---|---|---|
| 36,100 episodes (stage 1–4 set): tokens in / out | 284M / 66M | 272M / 108M |
| at the assumed price | about $409 | about $552 |
| 53,192 episodes (all of Bridge): tokens in / out | 419M / 98M | 401M / 159M |
| at the assumed price | about $603 | about $813 |
| Wall time at 4 requests at once, 36,100 episodes | about 411 h (17 days) | about 615 h (26 days) |

**Time, not money, is the binding limit.** At about 12 output tokens per second per request and 4 requests at once, one full pass takes 2.5 to 4 weeks. Ways to shorten it:
1. Ask whether the endpoint allows more concurrent requests for a batch job.
2. Label only the chained episodes first: about 26,600 in our store, the ones the memory needs most.
3. Shorten the motion text, or label motion steps every 1.6 s instead of 0.8 s and interpolate.

The token count is safe against the £500 budget at the assumed price. We have no measured rate to confirm that.

## Files

- **Code**, in `stages/00-set-the-table/data/`:
  - `p13_pilot_fetch.py` (`--sessions`), `p13_chains.py` (session order), `p13_keyframes.py`, `p13_detect.py`;
  - `p13_label.py` (OpenAI-compatible client), `p13_check.py` (`--run`), `p13_compare.py`;
  - `reason_format.py` and `reason_io.py`.
- **Outputs** (data root, not in the repository), in `derived/reason/`:
  - `label-off/` and `label-medium/`, each with `reasoning.parquet`, `quality.json`, two quality sheets and every attempt;
  - `compare-off-medium.html`;
  - `chains_sheet.png`.

## Status

**21 Dec:** we picked thinking off and started a first batch: the first 1,486 whole chains (about 5,000 episodes, all from chains of two or more). Short tests showed no rate limits or errors at 8 or 16 requests at once. Each request keeps its speed of about 11–12 output tokens per second, so 16 at once label about 95 chains an hour, against about 44 at 8. The batch runs at 16 and should take about 15 hours. Detector hints for it are done. When it ends, the fill pass and the checks run, and the results go to the private Hugging Face backup. We label nothing more until the user has looked at it.

## Next

1. The user reads the side-by-side page and picks a mode.
2. We find out the endpoint's real price and whether it allows more concurrent requests.
3. We rebuild the chains from the full sessions table, which now covers bridge_data_v2.
4. We run 300 chains as a second pilot, then the full run.
