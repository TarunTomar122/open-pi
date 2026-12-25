# v2 check before the launch: validation and a resume on 8 x H100 (25 December)

What the stability run ([V2_STABILITY.md](V2_STABILITY.md)) did not cover, on the code with the review's fixes: `v2_preflight.py::verify`. **8 x H100: not run yet.** The rehearsal on 2 x L4 with the tiny model (`verify_tiny`) passed.

1. **a**: from step 0 to 250 without a stop, with validation at steps 0 and 205 at the recipe's own sizes, saving at step 220 on the way.
2. **b**: back to that save. At step 228 its launcher gets a SIGTERM, as from a machine that is taken away: a real stop with a save.
3. **ref**: the same command again from that stop to step 250, with `--deterministic`, saving at step 240 on the way.
4. **again**: back to the save of step 240, to step 250, with `--deterministic`.

Pass: b's first step after the resume logs what a's did, every step of "again" logs what ref's did, and its last checkpoint equals ref's bit for bit on every GPU (`compare_ckpts.py`: weights, Adam's moments, the EMAs, the value expert's ranks and the random streams).

## Why `--deterministic`

Two runs of one command on a GPU differ in the last digits: the backward passes of torch's two fast attention kernels add numbers up in an order that changes. So a run that was resumed can only be compared bit for bit with those kernels in their exact mode. The first rehearsal gave the same logs but a checkpoint with 69 of 2,400 tensors about 1e-7 apart, because `torch.use_deterministic_algorithms(True, warn_only=True)` leaves the attention as it was (torch says so in a warning, and the run had warnings off). A test of one expert layer, 40 equal passes, showed it: gradients changed with `warn_only`, and none did without it. `--deterministic` now uses the strict mode, which stops at any operation that has no exact version. There was one, the pooling of the past frames, and it has an exact form in this mode only. Normal training is unchanged.

The rehearsal after that: all 2,400 tensors (24.7 million numbers) on both GPUs are the same. Only torch's own random state differs, and training never draws from it.
