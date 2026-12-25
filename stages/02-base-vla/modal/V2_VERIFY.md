# v2 check before the launch: validation and a resume on 8 x H100 (25 December)

What the stability run ([V2_STABILITY.md](V2_STABILITY.md)) did not cover, on the code with the review's fixes: `v2_preflight.py::verify`, 8.1 H100-hours. **The stop, the resume and validation work. The strict bit-for-bit test did not pass: a resumed run has the same weights and logs, and 45 of 57,632 Adam-moment tensors differ by rounding.** The rehearsal on 2 x L4 with the tiny model (`verify_tiny`) passed in full.

| What | Result |
|---|---|
| Seconds a step after the unfreeze (48 steps) | 2.33 median, 2.82 mean; the stability run on the same steps: 2.29 and 2.65 |
| Validation, 4B, the recipe's own sizes | 292 s at step 0, 269 s at step 205 (answers 24, robot 145, gate check 101). Every 5,000 steps: about 2% of the time |
| SIGTERM at step 228 | all 8 processes finished step 229 and saved it; 57 s from the signal to the end |
| Resume from the save (step 220) | step 221 logs a's losses to every digit. Its gradient norm is 28.876, not 28.875, so the check's own rule (every number equal) failed: these two runs were not in the exact mode |
| "again" against "ref", 10 steps in the exact mode | every logged number is the same |
| Their last checkpoints, 8 GPUs, 23.3 billion numbers | weights, EMAs, value state, random streams: the same. Adam's moments: 45 of 57,632 tensors differ, by at most about 1e-10 in those listed |
| Guards | none fired, so no false alarm. The skipped step, the replaced picture and the refused resume were not provoked here; the test suites cover them |
| Mix cache | built again for this code, loaded by the GPU run |

## The 45 tensors

The report names those of three GPUs: all are `k_norm` weights of the language model (128 numbers each), in nine layers. The likely cause is the compiler: it picks its summation kernel from the first batch a process meets, and a resumed process meets another one first. A test of one 4B-size layer in the exact mode on an L4 shows this effect: compiled for another first batch, the last bits of norm-weight gradients change (there the two layer norms, not `k_norm`); with the same first batch, or without the compiler, none do. The 4B run was not repeated without the compiler, so for `k_norm` itself this is an inference. It is rounding, not lost state: the weights after 10 steps are the same.

## The steps

1. **a**: from step 0 to 250 without a stop, with validation at steps 0 and 205 at the recipe's own sizes, saving at step 220 on the way.
2. **b**: back to that save. At step 228 its launcher gets a SIGTERM, as from a machine that is taken away: a real stop with a save.
3. **ref**: the same command again from that stop to step 250, with `--deterministic`, saving at step 240 on the way.
4. **again**: back to the save of step 240, to step 250, with `--deterministic`.

The rule for a pass: b's first step after the resume logs what a's did, every step of "again" logs what ref's did, and its last checkpoint equals ref's bit for bit on every GPU (`compare_ckpts.py`: weights, Adam's moments, the EMAs, the value expert's ranks and the random streams).

Outside the exact mode, two runs drift apart from rounding. Against a, the resumed run's losses stay within 1% to step 250. The value expert's gradient norm is the most sensitive number: it differed by up to 47% at single steps (5.31 against 2.82 at step 237), and by 4% at the end.

## Why `--deterministic`

Two runs of one command on a GPU differ in the last digits: the backward passes of torch's two fast attention kernels add numbers up in an order that changes. So a run that was resumed can only be compared bit for bit with those kernels in their exact mode. The first rehearsal gave the same logs but a checkpoint with 69 of 2,400 tensors about 1e-7 apart, because `torch.use_deterministic_algorithms(True, warn_only=True)` leaves the attention as it was (torch says so in a warning, and the run had warnings off). A test of one expert layer, 40 equal passes, showed it: gradients changed with `warn_only`, and none did without it. `--deterministic` now uses the strict mode, which stops at any operation that has no exact version. There was one, the pooling of the past frames, and it has an exact form in this mode only. Normal training is unchanged.

The rehearsal on 2 x L4 after that: all 2,400 tensors (24.7 million numbers) on both GPUs are the same. Only torch's own random state differs, and training never draws from it.
