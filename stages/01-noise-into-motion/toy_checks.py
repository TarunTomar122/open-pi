# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch", "numpy", "matplotlib", "pillow"]
# ///
"""Follow-up checks for the stage 1 toy: how solid are the numbers in toy-results.json?

1. Seeds: train both models on seeds 0 to 4.
2. Why do about 4% of flow paths go through the obstacle? Longer training, a deeper network,
   and a walk through noise space from an "over" noise to an "under" noise.
3. Picking training times uniformly against favouring the noisy end, as the pi-0 paper does.
The data, models and measures are copied from toy.py (importing it would re-run it).
Seed 0 with default settings reproduces toy.py's numbers exactly; the script checks this.
Run from the repo root with:  uv run stages/01-noise-into-motion/toy_checks.py   (about 10 minutes on a quiet laptop)
"""
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs" / "assets"
POINTS, N_DEMOS, BATCH = 16, 4000, 256
GOAL, CENTRE, RADIUS = np.array([1.0, 0.0]), np.array([0.0, 0.0]), 0.35
SAMPLING_STEPS = [1, 2, 5, 10, 50]
torch.set_num_threads(4)

# ---------- Copied from toy.py, unchanged ----------
def make_demos(n, rng):
    start = np.stack([-1.0 + rng.uniform(-0.1, 0.1, n), rng.uniform(-0.15, 0.15, n)], 1)
    side = rng.choice([-1.0, 1.0], n)
    s = np.linspace(0, 1, POINTS)[None, :]
    height = rng.uniform(0.6, 0.8, (n, 1))
    wiggle = 0.03 * rng.normal(size=(n, 2, 1)) * np.sin(np.pi * s * np.array([[2], [3]]))
    x = start[:, :1] + (GOAL[0] - start[:, :1]) * s + wiggle[:, 0]
    y = start[:, 1:] * (1 - s) + side[:, None] * height * np.sin(np.pi * s) + wiggle[:, 1]
    return start.astype(np.float32), np.stack([x, y], -1).astype(np.float32)

def hits_obstacle(paths):
    a, b = paths[:, :-1], paths[:, 1:]
    f = np.linspace(0, 1, 20)[None, None, :, None]
    dense = a[:, :, None] + f * (b - a)[:, :, None]
    return (np.linalg.norm(dense - CENTRE, axis=-1) < RADIUS).any(axis=(1, 2))

def mid_height(paths):
    return paths[:, 6:10, 1].mean(1)          # above 0 means "over"

def mlp(n_in, n_out, width=256, depth=3):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]; d = width
    return nn.Sequential(*layers, nn.Linear(d, n_out))

# ---------- Training one seed ----------
def pick_times(n, how):
    """Training times, with t = 0 pure noise and t = 1 clean data (toy.py's convention).
    'uniform': t ~ U(0, 1).  'beta': u ~ Beta(1.5, 1) and t = 0.999 * (1 - u), which is the
    pi-0 paper's p(tau) = Beta((s - tau) / s; 1.5, 1) with s = 0.999. The paper uses the same
    time direction as this file, so no flip is needed. Most of the mass lands near t = 0 (noisy)."""
    if how == "uniform":
        return torch.rand(n, 1)
    u = torch.distributions.Beta(1.5, 1.0).sample((n, 1))
    return 0.999 * (1 - u)

def train(model, loss_fn, obs, act, steps, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    log = []
    for _ in range(steps):
        idx = torch.randint(0, len(obs), (BATCH,), generator=g)
        loss = loss_fn(obs[idx], act[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        log.append(loss.item())
    return log

@torch.no_grad()
def sample(flow, start, n_steps, noise):
    o, x, dt = torch.tensor(start), noise.clone(), 1.0 / n_steps
    for k in range(n_steps):
        x = x + dt * flow(torch.cat([o, x, torch.full((len(x), 1), k * dt)], 1))
    return x.reshape(-1, POINTS, 2).numpy()

def run(seed, flow_steps=8000, width=256, depth=3, times="uniform", with_plain=True):
    """One full run as in toy.py: data from `seed`, fresh test starts from seed + 1,
    sampling noise from seed + 2. Weights are made in the same order as toy.py."""
    t0 = time.time()
    torch.manual_seed(seed)
    train_start, train_path = make_demos(N_DEMOS, np.random.default_rng(seed))
    test_start, _ = make_demos(400, np.random.default_rng(seed + 1))
    obs, act = torch.tensor(train_start), torch.tensor(train_path).reshape(N_DEMOS, -1)
    plain = mlp(2, POINTS * 2)
    flow = mlp(2 + POINTS * 2 + 1, POINTS * 2, width, depth)

    def flow_loss(o, a):
        noise, t = torch.randn_like(a), pick_times(len(a), times)
        v = flow(torch.cat([o, (1 - t) * noise + t * a, t], 1))
        return ((v - (a - noise)) ** 2).mean()

    out = {}
    if with_plain:
        train(plain, lambda o, a: ((plain(o) - a) ** 2).mean(), obs, act, 8000, seed)
        with torch.no_grad():
            out["plain_hit"] = float(hits_obstacle(plain(torch.tensor(test_start)).reshape(-1, POINTS, 2).numpy()).mean())
    log = train(flow, flow_loss, obs, act, flow_steps, seed)
    noise = torch.randn(len(test_start), POINTS * 2, generator=torch.Generator().manual_seed(seed + 2))
    for n in SAMPLING_STEPS:
        paths = sample(flow, test_start, n, noise)
        out[f"flow_hit_{n}_steps"] = float(hits_obstacle(paths).mean())
        if n == 10:
            out["flow_over_share"] = float((mid_height(paths) > 0).mean())
    # A bigger test (4,000 fresh start points), so small shares like 0.5% are not just 2 paths.
    big_start, _ = make_demos(4000, np.random.default_rng(seed + 1000))
    big_noise = torch.randn(4000, POINTS * 2, generator=torch.Generator().manual_seed(seed + 2000))
    for n in [10, 50]:
        out[f"flow_hit_{n}_steps_4000_points"] = float(hits_obstacle(sample(flow, big_start, n, big_noise)).mean())
    out["flow_loss_last_1000"] = float(np.mean(log[-1000:]))
    out["seconds"] = round(time.time() - t0, 1)
    print(f"  seed {seed}, {flow_steps} steps, width {width}, depth {depth}, {times}: {out}", flush=True)
    return out, flow

results = {}
summary = lambda xs: {"mean": float(np.mean(xs)), "min": float(np.min(xs)), "max": float(np.max(xs))}
t_start = time.time()

# ---------- Check 1: five seeds ----------
print("Check 1: seeds 0 to 4")
runs, flow0 = {}, None
for seed in range(5):
    runs[seed], f = run(seed)
    flow0 = f if seed == 0 else flow0
results["check1_seeds"] = {
    "per_seed": {str(s): {k: runs[s][k] for k in ["plain_hit", "flow_hit_10_steps", "flow_over_share",
                                                  "flow_hit_10_steps_4000_points"]} for s in runs},
    "flow_hit_10_steps_4000_points": summary([runs[s]["flow_hit_10_steps_4000_points"] for s in runs]),
    "plain_hit": summary([runs[s]["plain_hit"] for s in runs]),
    "flow_hit_10_steps": summary([runs[s]["flow_hit_10_steps"] for s in runs]),
    "flow_over_share": summary([runs[s]["flow_over_share"] for s in runs])}
toy = json.loads((HERE / "toy-results.json").read_text())
results["seed0_matches_toy_results"] = (runs[0]["plain_hit"] == toy["obstacle_hit_share"]["plain"] and
    all(runs[0][f"flow_hit_{n}_steps"] == v for n, v in
        ((int(k), v) for k, v in toy["flow_obstacle_hit_share_by_sampling_steps"].items())))
print("  seed 0 matches toy-results.json:", results["seed0_matches_toy_results"])

# ---------- Check 2: longer training, a deeper network ----------
print("Check 2: longer training and a deeper network (seed 0)")
longer = {"8000 steps, 3x256": runs[0]}
longer["32000 steps, 3x256"], _ = run(0, 32000, with_plain=False)
longer["100000 steps, 3x256"], flow_long = run(0, 100000, with_plain=False)
longer["32000 steps, 5x256"], _ = run(0, 32000, depth=5, with_plain=False)
results["check2_training_length"] = {k: {"hit_10_steps": v["flow_hit_10_steps"], "hit_50_steps": v["flow_hit_50_steps"],
                                         "hit_10_steps_4000_points": v["flow_hit_10_steps_4000_points"],
                                         "hit_50_steps_4000_points": v["flow_hit_50_steps_4000_points"],
                                         "flow_loss_last_1000": v["flow_loss_last_1000"], "seconds": v["seconds"]}
                                     for k, v in longer.items()}

# The border test, on the seed-0 model from toy.py. For one start point, draw many noises,
# see which way each one ends up, then walk in 50 small steps from an "over" noise to an "under"
# noise and record the middle height of the path at each step. We walk along the great circle
# (slerp), not the straight line, because a straight line between two random noises passes through
# unusually small noises in the middle, which the model never starts from.
def slerp(a, b, w):
    omega = torch.arccos((a * b).sum() / (a.norm() * b.norm()))
    return (torch.sin((1 - w) * omega) * a + torch.sin(w * omega) * b) / torch.sin(omega)

start = np.array([[-1.0, 0.0]], dtype=np.float32)
pool = torch.randn(2000, POINTS * 2, generator=torch.Generator().manual_seed(123))
ws = torch.linspace(0, 1, 51)

def border_walk(flow):
    ends = sample(flow, np.repeat(start, 2000, 0), 10, pool)
    ok = ~hits_obstacle(ends)
    over_idx = np.where(ok & (mid_height(ends) > 0))[0][:100]
    under_idx = np.where(ok & (mid_height(ends) < 0))[0][:100]
    report, heights10, first_walk = {}, None, None
    for n in [10, 50]:
        heights, hit_share, biggest_jump = [], [], []
        for i, j in zip(over_idx, under_idx):
            walk = torch.stack([slerp(pool[i], pool[j], w) for w in ws])
            paths = sample(flow, np.repeat(start, 51, 0), n, walk)
            h = mid_height(paths)
            heights.append(h); hit_share.append(hits_obstacle(paths).mean())
            biggest_jump.append(np.abs(np.diff(h)).max())
            if n == 10 and first_walk is None:
                first_walk = paths
        heights = np.array(heights)
        report[f"{n}_sampling_steps"] = {
            "pairs": len(heights),
            "mean_share_of_walk_inside_obstacle": float(np.mean(hit_share)),
            "pairs_with_any_walk_point_inside_obstacle": float(np.mean(np.array(hit_share) > 0)),
            "median_biggest_single_step_change_in_middle_height": float(np.median(biggest_jump)),
            "median_height_gap_between_the_two_ends": float(np.median(heights[:, 0] - heights[:, -1]))}
        heights10 = heights if n == 10 else heights10
    return report, heights10, first_walk

border, heights10, first_walk = border_walk(flow0)
border_long, _, _ = border_walk(flow_long)
results["check2_border_walk"] = {"8000 steps": border, "100000 steps": border_long}

# Picture: one walk drawn as paths, and the middle height along all 100 walks.
PAPER, INK, MUTED, LINE, FLOW, BLUE = "#fdfbf7", "#1a1a1a", "#6b6b6b", "#d6d1c8", "#b06a1f", "#4f7391"
installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "serif", "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
                     "font.serif": [f for f in ["Crimson Pro", "EB Garamond", "Georgia"] if f in installed] + ["DejaVu Serif"]})
colour = matplotlib.colors.LinearSegmentedColormap.from_list("walk", [FLOW, BLUE])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 5.2), dpi=150, gridspec_kw={"width_ratios": [1, 1.1]})
for ax in (a1, a2):
    ax.set_facecolor(PAPER)
a1.add_patch(plt.Circle(CENTRE, RADIUS, facecolor="#e8e3dc", edgecolor="#8b7355", lw=1.2, zorder=1))
for k, p in enumerate(first_walk):
    a1.plot(p[:, 0], p[:, 1], color=colour(k / 50), alpha=0.55, lw=1.0, zorder=2)
a1.scatter(*GOAL, s=60, facecolor=PAPER, edgecolor=INK, lw=1.2, zorder=3)
a1.scatter(-1.0, 0.0, s=14, color=INK, zorder=3)
for text, xy, dx, ha in [("start", (-1.0, 0.0), -16, "right"), ("goal", GOAL, 12, "left")]:
    a1.annotate(text, xy, xytext=(dx, 0), textcoords="offset points", ha=ha, va="center", color=MUTED, fontsize=13)
a1.set_xlim(-1.55, 1.55); a1.set_ylim(-1.05, 1.05); a1.set_aspect("equal"); a1.axis("off")
a1.set_title("One walk from an “over” noise to an “under” noise", color=INK, fontsize=18, pad=8)
a2.axhspan(-RADIUS, RADIUS, color="#e8e3dc", lw=0, zorder=0)
a2.text(1.015, 0, "obstacle", color="#8b7355", ha="left", va="center", fontsize=13,
        transform=matplotlib.transforms.blended_transform_factory(a2.transAxes, a2.transData))
for h in heights10:
    a2.plot(np.linspace(0, 1, 51), h, color=FLOW, alpha=0.2, lw=0.9)
a2.set_xlim(0, 1); a2.set_ylim(-1.0, 1.0)
a2.set_xlabel("position along the walk", color=MUTED, fontsize=13)
a2.set_ylabel("height of the middle of the path", color=MUTED, fontsize=13)
for side in ["top", "right"]:
    a2.spines[side].set_visible(False)
for side in ["left", "bottom"]:
    a2.spines[side].set_color(LINE)
a2.tick_params(colors=MUTED, labelsize=12)
a2.set_xticks([0, 0.5, 1], ["“over” noise", "halfway", "“under” noise"])
a2.set_yticks([-1, -0.5, 0, 0.5, 1])
a2.set_title("The middle of the path along 100 such walks", color=INK, fontsize=18, pad=8)
fig.subplots_adjust(left=0.01, right=0.93, top=0.9, bottom=0.12, wspace=0.14)
fig.savefig(ASSETS / "stage1-toy-border.png"); plt.close(fig)

# ---------- Check 3: uniform times against favouring the noisy end ----------
print("Check 3: uniform against Beta(1.5, 1) times, seeds 0 to 2")
results["check3_time_sampling"] = {}
for seed in range(3):
    beta, _ = run(seed, times="beta", with_plain=False)
    results["check3_time_sampling"][str(seed)] = {
        "uniform": {str(n): runs[seed][f"flow_hit_{n}_steps"] for n in SAMPLING_STEPS},
        "beta": {str(n): beta[f"flow_hit_{n}_steps"] for n in SAMPLING_STEPS},
        "uniform_4000_points": {str(n): runs[seed][f"flow_hit_{n}_steps_4000_points"] for n in [10, 50]},
        "beta_4000_points": {str(n): beta[f"flow_hit_{n}_steps_4000_points"] for n in [10, 50]}}

results["total_minutes"] = round((time.time() - t_start) / 60, 1)
(HERE / "toy-checks.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
