"""The fixed Bridge test of stage-2b checkpoints: predicted against recorded action chunks on the same held-out frames
for every checkpoint, with the same starting noise. It says how well a model copies the recorded actions, not how
often a robot finishes a task.

  python bridge_eval.py pick --index bridge-val-index.json          # once: the frames, with a fixed seed
  python bridge_eval.py run --ckpt <weights> --ema --index bridge-val-index.json --out <name>.json
  python bridge_eval.py table <folder of json files>

The frames come from the validation split (teleoperated, with an instruction), which no run trained on:
  main  one frame from each of 1,500 episodes
  turn  frames whose recorded chunk turns the wrist (yaw) by more than 45 degrees, at most 3 an episode, up to 500
Needs the packages of sim_server.py. Weights, precision, state bound and flow steps are those of the policy server;
reasoning is off. A run-v2 checkpoint also gets the frames 1 to 5 seconds before, as in training. The errors are in the run's own
normalised units, so checkpoints with another --action-clip or action scale do not compare. Intervals: 95%, resampling episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_server as SS  # noqa: E402
import vla as V  # noqa: E402
from batches import collate, robot_example, to_device  # noqa: E402
from common import normalise_instruction  # noqa: E402
from loader import BridgeFrames  # noqa: E402

TURN = 45.0
YAW, GRIP = 5, 6
unwrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi      # a few recorded steps jump by a whole turn


def raw_chunk(f, i):
    s, L, j = int(f.row_start[i]), int(f.row_len[i]), int(f.frame[i])
    a = f.action[s + j:min(s + j + V.CHUNK, s + L)]
    return a, len(a)


def pick(a):
    f = BridgeFrames("val", root=a.data_root)
    rng = np.random.default_rng(a.seed)
    eps = np.unique(f.ep)
    main = []
    for e in rng.permutation(eps)[:a.frames]:
        r = np.flatnonzero(f.ep == e)
        main.append(int(rng.choice(r)))
    yaw = np.array([np.degrees(unwrap(raw_chunk(f, i)[0][:, YAW]).sum()) for i in range(len(f))])
    turn = []
    big = np.flatnonzero(np.abs(yaw) > TURN)
    for e in np.unique(f.ep[big]):
        r = big[f.ep[big] == e]
        turn += rng.choice(r, min(3, len(r)), replace=False).tolist()
    turn = rng.permutation(turn)[:a.turns].tolist()
    k = lambda rows: [[int(f.ep[i]), int(f.frame[i])] for i in sorted(rows)]
    d = dict(split="val", seed=a.seed, frames_in_split=len(f), episodes_in_split=len(eps), frames_over_45=len(big),
             main=k(main), turn=k(turn))
    Path(a.index).write_text(json.dumps(d) + "\n")
    print(f"{len(main)} main frames, {len(turn)} turn frames from {len({e for e, _ in d['turn']})} episodes ({len(big)} frames over "
          f"{TURN:g} degrees in the split of {len(f):,}, {len(eps):,} episodes); sha256 "
          f"{hashlib.sha256(Path(a.index).read_bytes()).hexdigest()[:16]}")


def ci(x, ep, rng, n=2000):
    """(mean, low, high) of x, episodes resampled."""
    ue, inv = np.unique(ep, return_inverse=True)
    s, c = np.bincount(inv, x), np.bincount(inv).astype(float)
    w = rng.multinomial(len(ue), np.full(len(ue), 1 / len(ue)), size=n)
    m = (w @ s) / (w @ c)
    return [round(float(v), 4) for v in (x.mean(), *np.percentile(m, [2.5, 97.5]))]


def run(a):
    import torch
    idx = json.loads(Path(a.index).read_text())
    args = argparse.Namespace(ckpt=a.ckpt, ema=a.ema, random=None, tiny=False, device="auto", precision="auto", flow_steps=10,
                              stats=None, data_root=a.data_root, center_crop=1.0)
    p = SS.Policy(args)
    f = BridgeFrames("val", root=a.data_root, state_clip=p.info["state_clip"], action_clip=p.info["action_clip"], action_scale=p.info["action_scale"])
    v2 = p.W.BridgeV2Source(f) if p.v2 is not None else None
    at = {(int(e), int(j)): i for i, (e, j) in enumerate(zip(f.ep, f.frame))}
    out = dict(ckpt=Path(a.ckpt).name, run=p.info["run_id"], name=a.name, step=p.info["step"], weights=p.info["weights"], precision=p.precision,
               state_clip=p.info["state_clip"], index=hashlib.sha256(Path(a.index).read_bytes()).hexdigest()[:16])
    rng, t0 = np.random.default_rng(0), time.time()
    for part in ("main", "turn"):
        rows, pred = [at[tuple(k)] for k in idx[part]], []
        for b0 in range(0, len(rows), a.batch):
            exs, raws, noise = [], [], []
            for i in rows[b0:b0 + a.batch]:
                noise.append(np.random.default_rng([int(f.ep[i]), int(f.frame[i]), 7]).standard_normal((V.CHUNK, V.ACT_DIM)).astype(np.float32))
                if v2 is not None:
                    s = v2.get(i)
                    raw = p.raw_v2(s["image"], np.zeros(V.STATE_DIM, np.float32), s["instruction"], s["past_images"], s["past_valid"])[0]
                    raws.append(dict(raw, state=s["state"]))
                    continue
                s = f[i]
                ex = robot_example(p.p, normalise_instruction(s["instruction"]), None)
                ex.update(image=s["image"], state=s["state"], actions=np.zeros((V.CHUNK, V.ACT_DIM), np.float32),
                          action_mask=np.ones(V.CHUNK, bool), index=0, pad_id=p.p.pad_id)
                exs.append(ex)
            if raws:
                pred.append(p.chunks_v2(raws, torch.stack([p.noises(n)[0] for n in noise])))
                continue
            with torch.no_grad(), p.amp:
                c = p.vla.sample_actions(to_device(collate(exs), p.device), torch.from_numpy(np.array(noise)).to(p.device), steps=10)
            pred.append(c.float().cpu().numpy())
        pred = np.concatenate(pred)
        assert np.isfinite(pred).all()
        ep = f.ep[rows]
        mae, arm, hold, yp, yt, yc, gr, gr_change, ep_change = [], [], [], [], [], [], [], [], []
        for q, i in zip(pred, rows):
            raw, n = raw_chunk(f, i)
            tgt = f.norm.action(raw.copy())
            err = np.abs(q[:n] - tgt)
            mae.append(err.mean()), arm.append(err[:, :6].mean())
            still = f.norm.action(np.c_[np.zeros((n, 6), np.float32), np.full(n, f.action[max(i - 1, int(f.row_start[i])), GRIP], np.float32)])
            hold.append(np.abs(still - tgt)[:, :6].mean())
            back = p.norm.action_inverse(q[:n])
            yp.append(np.degrees(back[:, YAW].sum())), yt.append(np.degrees(unwrap(raw[:, YAW]).sum()))
            yc.append(np.degrees(p.norm.action_inverse(tgt)[:, YAW].sum()))
            ok = (back[:, GRIP] > 0.5) == (raw[:, GRIP] > 0.5)
            gr.append(ok.mean())
            if (raw[:, GRIP] > 0.5).any() and (raw[:, GRIP] <= 0.5).any():
                gr_change.append(ok.mean()), ep_change.append(int(f.ep[i]))
        yp, yt, yc = np.array(yp), np.array(yt), np.array(yc)
        r = dict(frames=len(rows), episodes=len(np.unique(ep)), mae=ci(np.array(mae), ep, rng), mae_arm=ci(np.array(arm), ep, rng),
                 mae_arm_no_motion=ci(np.array(hold), ep, rng), wrist_error_deg=ci(np.abs(yp - yt), ep, rng),
                 gripper_accuracy=ci(np.array(gr), ep, rng), gripper_change_frames=len(gr_change),
                 gripper_accuracy_at_change=ci(np.array(gr_change), np.array(ep_change), rng) if gr_change else None)
        if part == "turn":
            r.update(turn_true_deg=round(float(np.abs(yt).mean()), 1), turn_share_allowed=ci(np.sign(yt) * yc / np.abs(yt), ep, rng), turn_share_done=ci(np.sign(yt) * yp / np.abs(yt), ep, rng),
                     turned_over_half=ci((np.sign(yt) * yp > np.abs(yt) / 2).astype(float), ep, rng))
        out[part] = r
        np.savez_compressed(Path(a.out).with_suffix(f".{part}.npz"), pred=pred, rows=np.array(idx[part]), yaw_pred=yp, yaw_true=yt)
    out["seconds"] = round(time.time() - t0)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


def table(a):
    R = [json.loads(p.read_text()) for p in sorted(Path(a.folder).glob("*.json"))]
    R = sorted((r for r in R if "main" in r), key=lambda r: (r["name"].rsplit("-", 1)[0], r["step"]))
    if len({r["index"] for r in R}) != 1:
        sys.exit("these files are not from one index")
    c = lambda x, k=1, d=3: f"{x[0] * k:.{d}f} [{x[1] * k:.{d}f}, {x[2] * k:.{d}f}]" if x else "-"
    print("| Checkpoint | Step | Action MAE | Arm MAE | Gripper right % | Gripper right % at a change | Turn frames: MAE | Wrist error, deg | Share of the turn done | Turned over half % |")
    print("|" + "---|" * 10)
    for r in R:
        m, t = r["main"], r["turn"]
        print(f"| {r['name']} | {r['step']:,} | {c(m['mae'])} | {c(m['mae_arm'])} | {c(m['gripper_accuracy'], 100, 1)} | {c(m['gripper_accuracy_at_change'], 100, 1)} | "
              f"{c(t['mae'])} | {c(t['wrist_error_deg'], 1, 1)} | {c(t['turn_share_done'], 1, 2)} | {c(t['turned_over_half'], 100, 1)} |")
    m, t = R[0]["main"], R[0]["turn"]
    print(f"\nNo motion at all: arm MAE {c(m['mae_arm_no_motion'])}, on the turn frames {c(t['mae_arm_no_motion'])} (mean true turn {t['turn_true_deg']} deg; the action bounds allow {t['turn_share_allowed'][0]:.2f} of it). "
          f"{m['frames']} main frames, {t['frames']} turn frames, {m['gripper_change_frames']} main frames with a gripper change.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("pick"); q.add_argument("--index", required=True); q.add_argument("--data-root", default=None)
    q.add_argument("--frames", type=int, default=1500); q.add_argument("--turns", type=int, default=500); q.add_argument("--seed", type=int, default=20261225)
    q = sub.add_parser("run"); q.add_argument("--ckpt", required=True); q.add_argument("--ema", action="store_true"); q.add_argument("--index", required=True)
    q.add_argument("--out", required=True); q.add_argument("--name", required=True); q.add_argument("--data-root", default=None); q.add_argument("--batch", type=int, default=50)
    q = sub.add_parser("table"); q.add_argument("folder")
    a = ap.parse_args()
    {"pick": pick, "run": run, "table": table}[a.cmd](a)
