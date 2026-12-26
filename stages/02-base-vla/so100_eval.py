# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Open-loop test of an SO-100 fine-tune: predicted action chunks against the recorded ones, on people and tasks the
run never trained on (OPI_V2_SO100_HOLDOUT) and on held-out episodes of the sets it did train on.

  heldout   every episode of the held-out uploaders and ArmnetBench tasks. Each group (an uploader, or a task) gives
            the same number of frames, so a large set does not decide the result
  seen      the packed validation episodes of the training sets

For each it prints, beside the model:
  hold still   the target stays at the arm's present position (and the gripper at its present command)
  mean chunk   the average training chunk, the same for every frame
Errors are always those of the joints, also for a run whose actions are end-effector steps (solved back to joints first):
mean absolute errors of the five arm joints over the valid steps of a chunk, in the model's units (each
set's 1st to 99th percentile of target minus state = -1 ... 1) and, for the sets recorded in degrees, in degrees for
each joint and each 0.2 s step. The gripper is scored where it matters: on chunks whose recorded command crosses
half-open, the share of steps on the right side. The swaps tell whether the model looks: the same frames and noise
with another instruction, another picture, no wrist view and another wrist view (v2.view_report).

A set's own scale is used for it, held out or not: this is a test on new people and rooms with a calibrated arm, not
a test without calibration. It says nothing about a real arm finishing a task.

  OPI_V2_SO100_RELATIVE=1 OPI_V2_SO100_HOLDOUT=stages/06-v2-data/so100_holdout.json OPI_V2_SO100_UNITS=<json> \\
  uv run stages/02-base-vla/so100_eval.py --ckpt <run>/final.pt --out <run>/so100-eval.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "06-v2-data")]
import vla as V  # noqa: E402
import v2 as W  # noqa: E402
import batches as B  # noqa: E402
import v2_frames as F  # noqa: E402

SOURCES = ("so100_v1", "so100_v2", "so100_v3", "armnetbench")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ARM, GRIP = [0, 1, 2, 3, 4], 6


def group_names(f) -> dict[int, str]:
    """{episode: the group it is averaged in}: its uploader, or on ArmnetBench its task."""
    if F.SOURCES[f.source].kind == "community":
        return {e: k.split("/")[1] for e, k in f.stats_key.items()}
    return {e: f"{f.source}: {t[0]}" for e, t in f.instructions.items()}


def pick(frames: list, per_group: int, seed: int) -> list[tuple[int, int, str]]:
    """(source number, row, group): per_group rows of every group, drawn at random without repeats."""
    by: dict[str, list] = {}
    for k, f in enumerate(frames):
        rows = f.sample_rows if f.sample_rows is not None else np.arange(len(f))
        g = group_names(f)
        names = np.array([g[int(e)] for e in f.ep[rows]], object)
        for n in sorted(set(names.tolist())):
            by.setdefault(n, []).extend((k, int(r)) for r in rows[names == n])
    rng, out = np.random.default_rng(seed), []
    for n, xs in sorted(by.items()):
        for j in rng.permutation(len(xs))[:per_group]:
            out.append((*xs[int(j)], n))
    return out


def mean_chunk(frames: list, n: int, seed: int) -> np.ndarray:
    """The average normalised training chunk [8, 7] over n rows of the sources, by size."""
    size = np.array([len(f) for f in frames], float)
    rng, tot, cnt = np.random.default_rng(seed), np.zeros((V.CHUNK, 7)), np.zeros((V.CHUNK, 1))
    for f, m in zip(frames, rng.multinomial(n, size / size.sum())):
        for r in rng.integers(0, len(f), m):
            ok = f.chunk(int(r))[1]
            a = joint_norm(f, int(r)).action(raw_targets(f, int(r)), f.state[int(r)])
            tot += a * ok[:, None]
            cnt += ok[:, None]
    return tot / np.maximum(cnt, 1)


_UNITS: dict = {}


def joint_norm(f, i: int):
    """The units the errors are counted in: each set's own joints, target minus state, its 1st to 99th percentile =
    -1 ... 1 (relative_stats), whatever scaling the run itself trained with (v2_frames._relative_scale, end-effector
    steps). So the go/no-go bar and hold still mean the same for every run."""
    key = f.stats_key[int(f.ep[i])]
    u = _UNITS.setdefault(str(f.dir), {})
    if key not in u:
        if "" not in u:
            u[""] = F.relative_stats(f.dir, f.chunk_len, f.horizon)
        n = f.norm_of[int(f.ep[i])]
        u[key] = copy.deepcopy(getattr(n, "joints", n))
        u[key].set_relative(*u[""].get(key, u[""][""]))
    return u[key]


def own_scale(f, min_rows=500) -> int:
    """Give each held-out set the scale of its own recordings (symmetric, or p01 ... p99 with OPI_V2_SO100_SCALE=range) (a person who calibrated on their own data) in place
    of the pooled one the run falls back to for sets it never trained on. Returns the sets changed."""
    rel, done = F.relative_stats(f.dir, f.chunk_len, f.horizon, min_rows), {}
    for e, k in f.stats_key.items():
        n = f.norm_of[e]
        if k in rel and k not in (f.rel_scale or {}) and id(n) not in done:
            m = np.maximum(np.abs(rel[k][0]), np.abs(rel[k][1]))
            n.set_relative(*(rel[k] if f.opts.so100_scale == "range" else (-m, m)))       # both in the set's own units, not turned
            done[id(n)] = 1
    return len(done)


def raw_targets(f, i: int) -> np.ndarray:
    s, L, r = int(f.row_start[i]), int(f.row_len[i]), int(f.frame[i])
    return f.action[s + np.minimum(np.arange(r, r + V.CHUNK), L - 1)]


def score(rows: list[dict]) -> dict:
    """rows: per frame group, pred, true, still, mean [8, 7] (model units), mask [8], and deg_* (native units), unit."""
    mask = np.stack([r["mask"] for r in rows])
    groups = np.array([r["group"] for r in rows], object)
    st = lambda k: np.stack([r[k] for r in rows])
    true = st("true")
    out = dict(frames=len(rows), groups=len(set(groups.tolist())))
    per: dict[str, dict] = {g: dict(frames=int((groups == g).sum())) for g in sorted(set(groups.tolist()))}
    for k in ("pred", "still", "mean"):
        err = np.abs(st(k) - true)[:, :, ARM].mean(-1) * mask
        each = err.sum(1) / np.maximum(mask.sum(1), 1)
        for g in per:
            per[g][k] = round(float(each[groups == g].mean()), 4)
        out[f"{k}_mae"] = round(float(np.mean([p[k] for p in per.values()])), 4)         # groups weigh the same
        out[f"{k}_first_mae"] = round(float(err[:, 0].sum() / max(mask[:, 0].sum(), 1)), 4)
    out["groups_better_than_still"] = sum(p["pred"] < p["still"] for p in per.values())
    deg = np.array([r["unit"] == "degrees" for r in rows])
    if deg.any():
        m = mask[deg][:, :, None]
        table = {}
        for k in ("pred", "still"):
            e = np.abs(np.stack([r[f"raw_{k}"] - r["raw_true"] for r, d in zip(rows, deg) if d]))[:, :, ARM] * m
            table[k] = np.round(e.sum(0) / np.maximum(m.sum(0), 1), 2)                      # [step, joint]
        out["degrees"] = dict(frames=int(deg.sum()), joints=list(JOINTS), **{k: v.tolist() for k, v in table.items()},
                              pred_mean=round(float(table["pred"].mean()), 3), still_mean=round(float(table["still"].mean()), 3))
    g = true[:, :, GRIP]
    move = np.array([(x[m] > 0.5).any() and (x[m] <= 0.5).any() for x, m in zip(g, mask)])
    out["gripper_mae"] = round(float((np.abs(st("pred") - true)[:, :, GRIP] * mask).sum() / mask.sum()), 4)
    if move.any():
        m = mask[move]
        for k in ("pred", "still"):
            hit = ((st(k)[move][:, :, GRIP] > 0.5) == (g[move] > 0.5)) & m
            out[f"gripper_{k}_right_near_change"] = round(float(hit.sum() / m.sum()), 4)
        out["gripper_change_frames"] = int(move.sum())
    out["per_group"] = per
    err = np.abs(st("pred") - true)[:, :, ARM].mean(-1) * mask
    # degrees per frame, over the valid steps and the five joints; nan where the set does not count in degrees
    raw = lambda k: (np.abs(np.stack([r[f"raw_{k}"] - r["raw_true"] for r in rows]))[:, :, ARM].mean(-1) * mask).sum(1) / np.maximum(mask.sum(1), 1)
    err_still = np.abs(st("still") - true)[:, :, ARM].mean(-1) * mask
    out["each"] = dict(id=np.array([r["id"] for r in rows]), group=groups.astype(str), err=err.sum(1) / np.maximum(mask.sum(1), 1),
                       still=err_still.sum(1) / np.maximum(mask.sum(1), 1), deg=np.where(deg, raw("pred"), np.nan),
                       deg_still=np.where(deg, raw("still"), np.nan))
    return out


@torch.no_grad()
def predict(vla, p, s, raws, dev, amp, steps, seed, batch, samples=1):
    """One sampled chunk per frame, or the average of several (another noise each)."""
    if samples > 1:
        return np.mean([predict(vla, p, s, raws, dev, amp, steps, seed + 1_000_003 * k, batch) for k in range(samples)], 0)
    out = []
    g = torch.Generator().manual_seed(seed)
    D = int(s.get("act_dim", V.ACT_DIM))
    for k in range(0, len(raws), batch):
        rs = raws[k:k + batch]
        b = W.clean_ready(vla, B.to_device(W.collate([W.v2_example(p, dict(r, reason=None), s, None, mode="none") for r in rs]), dev))
        with amp:
            _, img = W.image_tokens(vla, b, False)
            emb = W.lm_inputs(vla, b, img, torch.zeros(len(rs)) if vla.v2.quality is not None else None)
            _, kv = vla.lm(emb, b["attn"], b["pos"], capture=True)
            ctx = vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
            noise = torch.randn(len(rs), V.CHUNK, D, generator=g).to(dev)
            out.append(V.S1.sample_actions(V._Velocity(vla, b), ctx, noise, steps=steps).float().cpu().numpy()[:, :, :7])
    return np.concatenate(out)


def evaluate(vla, p, s, splits: dict, units: dict, mean, dev, amp, per_group=64, swaps=256, steps=10, seed=0, batch=64, samples=1) -> dict:
    vla.eval()
    out = {}
    for name, srcs in splits.items():
        chosen = pick([x.f for x in srcs], per_group if name == "heldout" else max(1, per_group // 8), seed)
        rows, buf = [], []

        def flush():
            for r, x in zip(rows[len(rows) - len(buf):], predict(vla, p, s, buf, dev, amp, steps, seed + len(rows), batch, samples)):
                f, i = r.pop("at")
                r["raw_pred"] = f.norm_of[int(f.ep[i])].action_inverse(x, f.state[i])
                r["pred"] = joint_norm(f, i).action(r["raw_pred"], f.state[i])
            buf.clear()

        for k, i, g in chosen:
            f = srcs[k].f
            pos = int(srcs[k].pos_of[i]) if srcs[k].rows is not None else i
            raw = srcs[k].get(pos)
            nm, st = joint_norm(f, i), f.state[i]
            rt = raw_targets(f, i)
            still = np.repeat(st[None], V.CHUNK, 0)
            still[:, GRIP] = f.action[i - 1][GRIP] if f.frame[i] > 0 else st[GRIP]
            rows.append(dict(group=g, id=f"{f.source}/{int(f.ep[i])}/{int(f.stored_row[i])}", at=(f, i), true=nm.action(rt, st), mask=np.asarray(raw["action_mask"], bool), mean=mean,
                             still=nm.action(still, st), raw_true=rt, raw_still=still, unit=units.get(f.stats_key[int(f.ep[i])], "degrees")))
            buf.append(raw)
            if len(buf) == batch * 4:
                flush()
        if buf:
            flush()
        out[name] = score(rows)
        # frames of every group for the swaps, not the first groups alone
        if swaps:
            sel = np.random.default_rng(seed + 1).permutation(len(chosen))[:swaps]
            rs = []
            for j in sel:
                k, i, _ = chosen[int(j)]
                rs.append(srcs[k].get(int(srcs[k].pos_of[i]) if srcs[k].rows is not None else i))
            parts = []
            for j in range(0, len(rs) - 1, batch):
                if len(rs[j:j + batch]) >= 2:
                    with amp:
                        parts.append(W.view_report(vla, p, s, rs[j:j + batch], steps=steps, seed=seed + j))
            keys = sorted({k for x in parts for k in x} - {"n", "n_wrist"})
            wt = lambda x, k: x["n_wrist"] if k.startswith("wrist") else x["n"]
            out[name]["swaps"] = {k: round(sum(x[k] * wt(x, k) for x in parts if k in x) / max(sum(wt(x, k) for x in parts if k in x), 1), 4)
                                  for k in keys} | dict(n=sum(x["n"] for x in parts), n_wrist=sum(x["n_wrist"] for x in parts))
    return out


def show(r: dict) -> str:
    lines = []
    for name, x in r.items():
        if not isinstance(x, dict) or "pred_mae" not in x:
            continue
        lines.append(f"{name}: {x['frames']} frames, {x['groups']} groups | arm error {x['pred_mae']:.4f} | hold still "
                     f"{x['still_mae']:.4f} | mean chunk {x['mean_mae']:.4f} | better than hold still on "
                     f"{x['groups_better_than_still']} of {x['groups']}")
        if "degrees" in x:
            d = x["degrees"]
            lines.append(f"  degrees ({d['frames']} frames): {d['pred_mean']:.2f}, hold still {d['still_mean']:.2f}")
            for j, n in enumerate(JOINTS):
                lines.append(f"    {n:<13} " + " ".join(f"{d['pred'][t][j]:5.1f}" for t in range(len(d["pred"])))
                             + "   | still " + " ".join(f"{d['still'][t][j]:5.1f}" for t in range(len(d["still"]))))
        if "gripper_change_frames" in x:
            lines.append(f"  gripper near a change ({x['gripper_change_frames']} chunks): right side on "
                         f"{100 * x['gripper_pred_right_near_change']:.1f}% of steps, hold still {100 * x['gripper_still_right_near_change']:.1f}%")
        if "swaps" in x:
            lines.append("  swaps: " + ", ".join(f"{k} {v}" for k, v in x["swaps"].items()))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--raw", action="store_true", help="the raw weights, not the EMA")
    ap.add_argument("--per-group", type=int, default=128, help="held-out frames per uploader or task (seen: an eighth)")
    ap.add_argument("--swaps", type=int, default=512)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1, help="score the average of this many sampled chunks (one sample carries its own "
                    "noise into the error, which hold still does not)")
    ap.add_argument("--own-scale", action="store_true", help="held-out sets use the scale of their own recordings, not the pooled one")
    a = ap.parse_args()
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    args = ck["args"]
    s = W.settings_from_args(args)
    if s is None:
        raise SystemExit("not a run on the v2 loader")
    vla = V.build_from_args(args, stage="2b")
    V.load_weights(vla, ck["model"])
    if not a.raw and ck.get("ema"):
        V.apply_ema(vla, ck["ema"])
    vla.to(dev)
    amp = torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda")
    prompter = B.make_prompter(args["lm"], V.PROJECTOR_TOKENS[args["projector"]])
    root = F.store_root(argparse.Namespace(data_root=a.data_root))
    opts = F.LoadOptions.from_env().resolved(root)
    if not opts.so100_holdout:
        raise SystemExit("set OPI_V2_SO100_HOLDOUT to the run's list")
    names = [n for n in SOURCES if (root / n / "meta" / "stats.json").exists()]

    def load(split):
        got = []
        for n in names:
            try:
                got.append(F.V2Source(F.V2Frames(n, split, root=root, options=opts), wrist=bool(s.get("wrist"))))
            except F.EmptySplit:
                print(f"{n}: nothing in {split}", flush=True)
        return got
    units = {}
    if opts.calib and Path(opts.calib).exists():
        units = {k: v["units"] for k, v in json.loads(Path(opts.calib).read_text())["sets"].items()}
    units.update({"armnetbench": "native"})
    mean = mean_chunk([x.f for x in load("train")], 20_000, a.seed)
    val = load("val")
    if a.own_scale and opts.so100_relative and not opts.so100_ee:
        print(f"own scale: {sum(own_scale(x.f) for x in val)} held-out sets", flush=True)
    r = evaluate(vla, prompter, s, dict(heldout=val, seen=load("val_seen")), units, mean, dev, amp, a.per_group,
                 a.swaps, a.steps, a.seed, a.batch, a.samples)
    r.update(samples=a.samples, own_scale=bool(a.own_scale), ckpt=Path(a.ckpt).name, run_id=args.get("run_id"), step=int(ck["step"]), weights="raw" if a.raw or not ck.get("ema") else "EMA",
             minutes=round((time.time() - t0) / 60, 1))
    # each frame's error, to compare runs frame by frame (so100_compare.py)
    np.savez_compressed(Path(a.out).with_suffix(".npz"), **{f"{n}_{k}": v for n, x in r.items() if isinstance(x, dict) and "each" in x
                                                            for k, v in x.pop("each").items()})
    Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    print(show(r) + f"\nwrote {a.out} ({r['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
