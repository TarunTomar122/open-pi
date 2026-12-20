# Stage 1 toy: two ways round an obstacle

A dot has to get from a start point to a goal, and a round obstacle sits in the way. The demonstrations go over the top half the time and under the bottom the other half. Two small networks learn from the same demonstrations: one predicts the path directly, the other uses flow matching and builds the path out of random noise in ten steps. The direct one averages the two routes and drives into the obstacle. The flow one goes round both ways.

Run it from the repo root (it needs [uv](https://docs.astral.sh/uv/) and takes about a minute on a laptop CPU):

    uv run stages/01-noise-into-motion/toy.py

It writes the measured numbers to `toy-results.json` in this folder, and three pictures to `docs/assets/`: `stage1-toy.png` (demonstrations, plain prediction and flow matching side by side), `stage1-toy-denoise.gif` (paths forming out of noise) and `stage1-toy-steps.png` (the same batch after 0, 2, 4, 6, 8 and 10 steps).

The tiny policy, the first model trained on Bridge, is in [policy/](policy/README.md).
