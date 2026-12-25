"""The weights a policy server runs, alone and in half precision: the evaluation EMA where there is one, in one copy.
A quarter of a final.pt with its EMA beside it, for the small GPUs of stage 5's farm (they run half precision anyway).

  <training python> tools/sim_practice/slim.py final.pt OUT.pt
"""
import os
import sys

import torch


def slim(src, dst):
    c = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    if "ema" not in c or "ema_info" not in c:
        raise SystemExit(f"{src} holds no evaluation EMA")
    done, w = {}, {}
    for k, v in c["model"].items():
        t = c["ema"].get(k, v)
        at = (t.data_ptr(), t.shape)             # the word table is there under two names: one copy of it
        if at not in done:
            done[at] = t.half() if t.is_floating_point() else t.clone()
        w[k] = done[at]
    unknown = set(c["ema"]) - set(w)
    if unknown:
        raise SystemExit(f"EMA weights the model does not have: {sorted(unknown)[:5]}")
    bad = [k for k, t in w.items() if t.is_floating_point() and not torch.isfinite(t).all()]
    if bad:
        raise SystemExit(f"beyond half precision: {bad[:5]}")
    out = dict(model=w, ema={k: w[k] for k in c["ema"]}, ema_info=c["ema_info"], step=c["step"], args=c["args"], half=True)
    torch.save(out, f"{dst}.part")
    os.replace(f"{dst}.part", dst)


if __name__ == "__main__":
    slim(*sys.argv[1:3])
