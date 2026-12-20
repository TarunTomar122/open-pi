#!/usr/bin/env python3
"""Make made-up example runs for building and testing the run page.

Writes into docs/runs-local/, which is git-ignored, so these never ship.
Every run it writes has "fake": true, and every clip is stamped EXAMPLE.

    python3 tools/make_fake_run.py                  # both example runs
    python3 tools/make_fake_run.py --hours-ago 10   # last update 10 hours ago (shows the stale mark)

Needs Pillow for the pictures and clips.
"""
import argparse
import json
import math
import random
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
DIMS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
TASKS = ["put spoon on towel", "put carrot on plate", "stack green block on yellow block", "put eggplant in basket"]
PHOTOS = [("carrot.jpg", "put carrot on plate"), ("bottle.jpg", "put the bottle in the pot"), ("drawer.jpg", "open the drawer")]


def iso(t):
    return t.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def font(size):
    for name in ["/System/Library/Fonts/Supplemental/Georgia.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def stamp(img, text):
    d = ImageDraw.Draw(img)
    f = font(13)
    d.rectangle([0, img.height - 24, img.width, img.height], fill=(26, 26, 26))
    d.text((8, img.height - 21), text, fill=(253, 251, 247), font=f)
    return img


def make_gif(path, success, step, task, rng):
    """A short fake clip: the simulator frame slowly pans; a success drifts to the
    right and settles, a failure wobbles. About 30 frames at 256 px."""
    base = Image.open(ASSETS / "sim-bridge-first-frame.png").convert("RGB")
    frames = []
    for i in range(30):
        s = i / 29
        if success:
            dx, dy, z = 40 * s, 10 * s, 1.0 + 0.15 * s
        else:
            dx, dy, z = 20 * math.sin(6 * s), 8 * math.cos(5 * s), 1.05
        w, h = base.width / z, base.height / z
        x0 = (base.width - w) / 2 + dx - 20
        y0 = (base.height - h) / 2 + dy
        crop = base.crop((int(x0), int(y0), int(x0 + h), int(y0 + h))).resize((256, 256))
        word = "success" if success else "failure"
        frames.append(stamp(crop, f"EXAMPLE · step {step:,} · {word}").quantize(colors=96))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)


def chunk(rng, noise):
    """An 8-step action chunk (true) and a prediction with some error."""
    true, pred = [], []
    phase = [rng.uniform(0, 6.28) for _ in DIMS]
    amp = [0.02, 0.02, 0.015, 0.05, 0.05, 0.06, 0]
    grip = 1.0 if rng.random() < 0.5 else 0.0
    switch = rng.randint(3, 7)
    for k in range(8):
        t_row, p_row = [], []
        for j, d in enumerate(DIMS):
            if d == "gripper":
                v = grip if k < switch else 1.0 - grip
                pv = min(1.0, max(0.0, v + rng.gauss(0, noise * 2)))
            else:
                v = amp[j] * math.sin(phase[j] + 0.6 * k)
                pv = v + rng.gauss(0, amp[j] * noise * 3)
            t_row.append(round(v, 4))
            p_row.append(round(pv, 4))
        true.append(t_row)
        pred.append(p_row)
    return true, pred


def lr_at(step, peak, warm, total):
    if step < warm:
        return peak * step / warm
    p = (step - warm) / max(1, total - warm)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def write_run(out, spec, now, hours_ago, rng):
    rid = spec["id"]
    d = out / "runs" / rid
    if d.exists():
        shutil.rmtree(d)
    (d / "samples").mkdir(parents=True)
    total, step = spec["total_steps"], spec["step"]
    hours_per_step = spec["hours"] / step
    started = now - timedelta(hours=spec["hours"] + hours_ago)
    updated = now - timedelta(hours=hours_ago)

    run = {k: v for k, v in spec.items() if k not in ("step", "hours", "curves", "eval_every", "val_every", "peak_lr")}
    run["started"] = iso(started)
    run["fake"] = True
    (d / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    status = {
        "step": step, "total_steps": total, "status": "training", "updated": iso(updated),
        "eta": iso(updated + timedelta(hours=(total - step) * hours_per_step)),
        "message": "Made-up example data for building this page.",
    }
    (d / "status.json").write_text(json.dumps(status, indent=2) + "\n")

    lines, evals = [], []
    for s in range(50, step + 1, 50):
        t = started + timedelta(hours=s * hours_per_step)
        row = {"step": s, "time": iso(t), "loss": {}, "lr": float(f"{lr_at(s, spec['peak_lr'], 1000, total):.3g}")}
        for key, (a, b, tau, sd) in spec["curves"].items():
            v = b + (a - b) * math.exp(-s / tau)
            row["loss"][key] = round(v * (1 + rng.gauss(0, sd)), 4)
        if s % spec["val_every"] == 0:
            row["val"] = {}
            for key, (a, b, tau, sd) in spec["curves"].items():
                v = b + (a - b) * math.exp(-s / tau)
                row["val"][key] = round(v * 1.06 + 0.01 * max(0, s - 0.6 * total) / total, 4)
        if s % spec["eval_every"] == 0:
            base = 0.5 * (1 - math.exp(-s / (0.35 * total))) + rng.gauss(0, 0.02)
            tasks = {name: round(min(1, max(0, base + off + rng.gauss(0, 0.04))), 3) for name, off in zip(TASKS, [0.05, 0.12, -0.15, 0.0])}
            succ = round(sum(tasks.values()) / len(tasks), 3)
            row["eval"] = {"split": "practice", "success": succ, "episodes": 96, "tasks": tasks}
            evals.append(s)
        lines.append(json.dumps(row))
    (d / "metrics.jsonl").write_text("\n".join(lines) + "\n")

    cps = []
    for s in evals[-3:]:
        sub = f"step{s:06d}"
        (d / "samples" / sub).mkdir()
        noise = 0.9 * math.exp(-s / (0.3 * total)) + 0.12
        examples = []
        for i, (photo, instr) in enumerate(PHOTOS[:2]):
            Image.open(ASSETS / "bridge" / photo).convert("RGB").resize((256, 256)).save(d / "samples" / sub / f"example-{i}.jpg", quality=85)
            true, pred = chunk(rng, noise)
            examples.append({"image": f"{sub}/example-{i}.jpg", "instruction": instr, "dims": DIMS, "true": true, "pred": pred})
        rollouts = []
        for ok, task in [(True, TASKS[1]), (False, TASKS[2])]:
            name = "success.gif" if ok else "failure.gif"
            make_gif(d / "samples" / sub / name, ok, s, task, rng)
            rollouts.append({"gif": f"{sub}/{name}", "task": task, "success": ok, "split": "practice"})
        cps.append({"step": s, "examples": examples, "rollouts": rollouts})
    (d / "samples" / "index.json").write_text(json.dumps({"checkpoints": cps}, indent=1) + "\n")
    return rid


BASE = {
    "id": "example-stage2-long",
    "stage": 2, "stage_name": "The base model",
    "title": "Example: long training of the base model (made up)",
    "model": "Qwen3-1.7B-Base + SigLIP 2 + action expert", "params": "about 2.8B",
    "cards": 4, "card": "48 GB card",
    "total_steps": 120000, "step": 46200, "hours": 70,
    "batch_size": 256,
    "data": "All of Bridge (53,192 episodes) plus about 100k image-text examples",
    "starts_from": "ready-made language model and image encoder",
    "losses": [
        {"key": "flow", "label": "Flow matching (action expert)"},
        {"key": "fast", "label": "FAST action tokens (language model)"},
        {"key": "text", "label": "Image-text examples (language model)"},
    ],
    "architecture": "base",
    "highlight": ["vision", "projector", "lm", "fast", "expert"],
    "notes": "This run is made up. It exists so the page can be built and checked before a real run is published.",
    "curves": {"flow": (1.2, 0.11, 9000, 0.06), "fast": (7.0, 1.35, 7000, 0.04), "text": (2.6, 1.55, 15000, 0.05)},
    "peak_lr": 5e-5, "val_every": 2000, "eval_every": 5000,
}
TINY = {
    "id": "example-stage1-tiny",
    "stage": 1, "stage_name": "Turning noise into motion",
    "title": "Example: tiny policy on Bridge (made up)",
    "model": "Tiny flow-matching policy", "params": "about 36M",
    "cards": 1, "card": "48 GB card",
    "total_steps": 60000, "step": 21400, "hours": 9,
    "batch_size": 256,
    "data": "All of Bridge (53,192 episodes)",
    "starts_from": "random weights, with a ready-made image network",
    "losses": [{"key": "flow", "label": "Flow matching"}],
    "architecture": "tiny",
    "highlight": ["image", "transformer"],
    "notes": "This run is made up. The first real run on this page will be the stage 1 tiny policy.",
    "curves": {"flow": (1.1, 0.16, 5000, 0.07)},
    "peak_lr": 3e-4, "val_every": 1000, "eval_every": 5000,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "docs" / "runs-local"))
    ap.add_argument("--hours-ago", type=float, default=1.5, help="how long ago the example was last updated")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    now = datetime.now(timezone.utc)
    current = write_run(out, BASE, now, args.hours_ago, rng)
    write_run(out, TINY, now, args.hours_ago, rng)
    (out / "index.json").write_text(json.dumps({"current": current, "published": iso(now), "fake": True}, indent=2) + "\n")
    print(f"wrote example runs to {out}")


if __name__ == "__main__":
    main()
