# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch", "numpy", "matplotlib", "pillow"]
# ///
"""Stage 1 toy: a dot must get round an obstacle, and there are two good ways round.

We train two small networks on the same demonstrations:
  A. plain prediction: start point in, whole path out, trained with mean squared error;
  B. flow matching: start point plus a noisy path plus a time in, a velocity out.
Then we measure how often each one drives into the obstacle and draw pictures.
Run from the repo root with:  uv run stages/01-noise-into-motion/toy.py
"""
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # the repo root, two folders up
HERE = Path(__file__).resolve().parent
ASSETS = ROOT / "docs" / "assets"
SEED, POINTS, N_DEMOS, STEPS, BATCH = 0, 16, 4000, 8000, 256
GOAL = np.array([1.0, 0.0])
CENTRE, RADIUS = np.array([0.0, 0.0]), 0.35  # the round obstacle
torch.manual_seed(SEED)
torch.set_num_threads(4)

# ---------- 1. The demonstrations ----------
def make_demos(n, rng):
    """Each demonstration is one action chunk: 16 (x, y) points from a start to the goal.
    The start is jittered a little. A coin decides over (+1) or under (-1); the model never sees it."""
    start = np.stack([-1.0 + rng.uniform(-0.1, 0.1, n), rng.uniform(-0.15, 0.15, n)], 1)
    side = rng.choice([-1.0, 1.0], n)
    s = np.linspace(0, 1, POINTS)[None, :]                   # progress along the path, 0 to 1
    height = rng.uniform(0.6, 0.8, (n, 1))                   # how wide the swing round is
    wiggle = 0.03 * rng.normal(size=(n, 2, 1)) * np.sin(np.pi * s * np.array([[2], [3]]))
    x = start[:, :1] + (GOAL[0] - start[:, :1]) * s + wiggle[:, 0]
    y = start[:, 1:] * (1 - s) + side[:, None] * height * np.sin(np.pi * s) + wiggle[:, 1]
    path = np.stack([x, y], -1)                              # shape (n, 16, 2)
    return start.astype(np.float32), path.astype(np.float32)

def hits_obstacle(paths):
    """True if any part of the path, including the straight bits between points, enters the obstacle."""
    a, b = paths[:, :-1], paths[:, 1:]
    f = np.linspace(0, 1, 20)[None, None, :, None]
    dense = a[:, :, None] + f * (b - a)[:, :, None]           # 20 sub-points on every segment
    return (np.linalg.norm(dense - CENTRE, axis=-1) < RADIUS).any(axis=(1, 2))

def goes_over(paths):
    """Which way round: look at the middle of the path and ask if it is above the line y = 0."""
    return paths[:, 6:10, 1].mean(1) > 0

rng = np.random.default_rng(SEED)
train_start, train_path = make_demos(N_DEMOS, rng)
test_start, test_path = make_demos(400, np.random.default_rng(SEED + 1))  # fresh start points
obs = torch.tensor(train_start)
act = torch.tensor(train_path).reshape(N_DEMOS, -1)         # flatten a chunk to 32 numbers

# ---------- 2. The two models ----------
def mlp(n_in, n_out, width=256):
    return nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n_out))

plain = mlp(2, POINTS * 2)                                  # start point -> whole path
flow = mlp(2 + POINTS * 2 + 1, POINTS * 2)                  # start, noisy path, time -> velocity

# Flow convention used everywhere in this file:
#   x_t = (1 - t) * noise + t * data,  so t = 0 is pure noise and t = 1 is a clean path,
#   and the network learns the velocity  v = data - noise,  which carries x_t towards the data.
def flow_loss(o, a):
    noise = torch.randn_like(a)
    t = torch.rand(a.shape[0], 1)                           # times picked uniformly in [0, 1]
    x_t = (1 - t) * noise + t * a
    v = flow(torch.cat([o, x_t, t], 1))
    return ((v - (a - noise)) ** 2).mean()

def plain_loss(o, a):
    return ((plain(o) - a) ** 2).mean()

def train(model, loss_fn, name):
    """Same data, same batch order (same seed) and the same number of steps for both models."""
    g = torch.Generator().manual_seed(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    log, t0 = [], time.time()
    for step in range(STEPS):
        idx = torch.randint(0, N_DEMOS, (BATCH,), generator=g)
        loss = loss_fn(obs[idx], act[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        log.append(loss.item())
        if (step + 1) % 1000 == 0:
            print(f"  {name} step {step + 1:5d}  loss (mean of last 1000) {np.mean(log[-1000:]):.4f}")
    return log, time.time() - t0

@torch.no_grad()
def sample(start, n_steps, keep_all=False):
    """Start from pure noise and take n_steps small Euler steps along the learned velocity."""
    o = torch.tensor(start)
    x = torch.randn(len(start), POINTS * 2, generator=torch.Generator().manual_seed(SEED + 2))
    states, dt = [x.clone()], 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((len(start), 1), k * dt)
        x = x + dt * flow(torch.cat([o, x, t], 1))
        states.append(x.clone())
    as_paths = lambda z: z.reshape(-1, POINTS, 2).numpy()
    return [as_paths(s) for s in states] if keep_all else as_paths(x)

print(f"Training both models for {STEPS} steps on {N_DEMOS} demonstrations (CPU).")
plain_log, plain_time = train(plain, plain_loss, "plain")
flow_log, flow_time = train(flow, flow_loss, "flow ")

# ---------- 3. Measurements on fresh start points ----------
with torch.no_grad():
    plain_paths = plain(torch.tensor(test_start)).reshape(-1, POINTS, 2).numpy()
flow_paths = sample(test_start, 10)

def nearest_demo_distance(paths):
    """A simple 'is this a believable path' number: for each path, find the closest training
    demonstration (by average distance between matching points) and report that average distance.
    Real demonstrations score low; paths unlike any demonstration score high."""
    p = torch.tensor(paths).reshape(len(paths), 1, POINTS, 2)
    d = torch.tensor(train_path).reshape(1, N_DEMOS, POINTS, 2)
    return float((p - d).norm(dim=-1).mean(-1).min(1).values.mean())

results = {
    "setup": {"demonstrations": N_DEMOS, "test_start_points": len(test_start), "points_per_path": POINTS,
              "training_steps": STEPS, "batch_size": BATCH, "seed": SEED, "flow_sampling_steps": 10,
              "obstacle_radius": RADIUS,
              "parameters": {"plain": sum(p.numel() for p in plain.parameters()),
                             "flow": sum(p.numel() for p in flow.parameters())}},
    "obstacle_hit_share": {"demonstrations": float(hits_obstacle(test_path).mean()),
                           "plain": float(hits_obstacle(plain_paths).mean()),
                           "flow": float(hits_obstacle(flow_paths).mean())},
    "flow_over_share": float(goes_over(flow_paths).mean()),
    "demonstration_over_share": float(goes_over(test_path).mean()),
    "mean_distance_to_nearest_demonstration": {"demonstrations": nearest_demo_distance(test_path),
                                               "plain": nearest_demo_distance(plain_paths),
                                               "flow": nearest_demo_distance(flow_paths)},
    "flow_obstacle_hit_share_by_sampling_steps": {
        str(n): float(hits_obstacle(sample(test_start, n)).mean()) for n in [1, 2, 5, 10, 50]},
    "training_loss": {"plain_first_1000_mean": float(np.mean(plain_log[:1000])),
                      "plain_steps_6001_7000_mean": float(np.mean(plain_log[6000:7000])),
                      "plain_last_1000_mean": float(np.mean(plain_log[-1000:])),
                      "flow_last_1000_mean": float(np.mean(flow_log[-1000:]))},
    "training_seconds": {"plain": round(plain_time, 1), "flow": round(flow_time, 1)},
}
print(json.dumps(results, indent=2))
(HERE / "toy-results.json").write_text(json.dumps(results, indent=2) + "\n")

# ---------- 4. Pictures, in the repo's paper-and-ink style ----------
PAPER, INK, MUTED, LINE = "#fdfbf7", "#1a1a1a", "#6b6b6b", "#d6d1c8"
DEMO, PLAIN, FLOW = "#b09a7e", "#ad5674", "#b06a1f"
installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "serif", "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
                     "font.serif": [f for f in ["Crimson Pro", "EB Garamond", "Georgia"] if f in installed]
                     + ["DejaVu Serif"]})

def draw_scene(ax, paths, colour, title, alpha=0.18, lw=0.9, lim=(1.55, 1.05), size=None):
    ax.set_facecolor(PAPER)
    ax.add_patch(plt.Circle(CENTRE, RADIUS, facecolor="#e8e3dc", edgecolor="#8b7355", lw=1.2, zorder=1))
    for p in paths:
        ax.plot(p[:, 0], p[:, 1], color=colour, alpha=alpha, lw=lw, zorder=2)
    ax.scatter(*GOAL, s=60, marker="o", facecolor=PAPER, edgecolor=INK, lw=1.2, zorder=3)
    for text, xy, dx, ha in [("start", (-1.0, 0.0), -16, "right"), ("goal", GOAL, 12, "left")]:
        ax.annotate(text, xy, xytext=(dx, 0), textcoords="offset points", ha=ha, va="center",
                    color=MUTED, fontsize=size or 13, zorder=4)
    ax.scatter(-1.0, 0.0, s=14, color=INK, zorder=3)
    ax.set_xlim(-lim[0], lim[0]); ax.set_ylim(-lim[1], lim[1]); ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, color=INK, fontsize=(size or 13) + 5, pad=6)

# Picture 1: demonstrations, plain prediction, flow matching.
show = 200
fig, axes = plt.subplots(1, 3, figsize=(16, 4.9), dpi=150)
draw_scene(axes[0], test_path[:show], DEMO, "What the demonstrations do")
draw_scene(axes[1], plain_paths[:show], PLAIN, "Plain prediction", alpha=0.3)
draw_scene(axes[2], flow_paths[:show], FLOW, "Flow matching")
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.03, wspace=0.04)
fig.savefig(ASSETS / "stage1-toy.png"); plt.close(fig)

# Pictures 2 and 3 use one batch of samples and keep every in-between state.
states = sample(test_start[:48], 10, keep_all=True)  # fewer paths, so noise stays readable

# Picture 2: the paths forming out of noise, one frame per Euler step.
frames, wide = [], (2.4, 1.6)  # wider view so the starting noise mostly fits
for k, s in enumerate(states):
    fig, ax = plt.subplots(figsize=(6, 4.4), dpi=150)
    draw_scene(ax, s, FLOW, f"Step {k} of 10" if k else "Step 0 of 10: pure noise",
               alpha=0.25, lim=wide, size=11)
    fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0)
    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
# One shared colour table for all frames (built from the first and last), so colours do not drift.
# Big swatches of the key colours make sure the text and obstacle keep their exact colours.
w, h = frames[0].size
both = Image.new("RGB", (w, 3 * h))
both.paste(frames[0], (0, 0)); both.paste(frames[-1], (0, h))
for i, c in enumerate([INK, MUTED, "#8b7355", "#e8e3dc", FLOW]):
    both.paste(Image.new("RGB", (w // 5, h), c), (i * w // 5, 2 * h))
table = both.quantize(colors=128)
frames = [f.quantize(palette=table, dither=Image.Dither.NONE) for f in frames]
durations = [900] + [450] * 9 + [2000]  # linger on the noise and on the finished paths
frames[0].save(ASSETS / "stage1-toy-denoise.gif", save_all=True, append_images=frames[1:],
               duration=durations, loop=0, optimize=True)

# Picture 3: a row of small panels after 0, 2, 4, 6, 8 and 10 steps.
fig, axes = plt.subplots(1, 6, figsize=(16, 2.6), dpi=150)
for ax, k in zip(axes, [0, 2, 4, 6, 8, 10]):
    draw_scene(ax, states[k], FLOW, f"After {k} steps", alpha=0.25, lim=wide, size=9, lw=0.7)
fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.02, wspace=0.18)  # clear gaps between panels
fig.savefig(ASSETS / "stage1-toy-steps.png"); plt.close(fig)
print("Wrote toy-results.json and three pictures in docs/assets/.")
