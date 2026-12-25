# v2 check before the launch: validation and a resume on 8 x H100 (25 December)

What the stability run ([V2_STABILITY.md](V2_STABILITY.md)) did not cover, on the code with the review's fixes: `v2_preflight.py::verify`. **Not run yet.**

1. Run A trains from step 0 to 250 without a stop, validates at steps 0 and 205 with the recipe's own sizes, and saves at step 220 on the way.
2. Run B starts from that save. At step 230 its launcher gets a SIGTERM, as from a machine that is taken away: a real stop with a save.
3. Run C is the same command again, to step 250.

Pass: every logged loss, learning rate and gradient norm of B and C equals A's at the same step, and C's last checkpoint equals A's bit for bit on all 8 GPUs (`compare_ckpts.py`: weights, Adam's moments, the EMAs, the value expert's ranks and the random streams).
