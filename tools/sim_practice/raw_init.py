"""A starting file for stage 5 from a training checkpoint's RAW weights (not its EMA).

  <training python> tools/sim_practice/raw_init.py ckpt/latest.pt OUT.pt

Stage 5's tools read the evaluation EMA everywhere (server.py --ema, slim.py, train.py --init-weights). Where a run's raw
weights are the ones to go on from, this file carries them twice under one storage: as the model and as its "EMA". Every tool
then runs the raw weights, and none can take the training EMA of latest.pt (its self-flow teacher) by mistake. No optimiser
state. train.py alone can also read the raw weights itself (--init-weights FILE --init-raw).
"""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stages" / "02-base-vla"))
import vla as V  # noqa: E402


def main(src, dst):
    c = V.read_checkpoint(src)
    m, had = c["model"], V.has_eval_ema(c)
    keys = list(V.ema_weights(c)[0]) if had else [k for k, v in m.items() if v.is_floating_point()]
    out = dict(model=m, ema={k: m[k] for k in keys},
               ema_info=dict(decay=0.0, note=f"raw weights of step {c['step']} copied as the EMA (raw_init.py)"),
               step=c["step"], args=c["args"])
    torch.save(out, f"{dst}.part")
    os.replace(f"{dst}.part", dst)
    a = c["args"]
    print(json.dumps(dict(step=c["step"], had_ema=had, keys=len(m), ema_keys=len(keys),
                          dtypes=sorted({str(v.dtype) for v in m.values()}),
                          args={k: a.get(k) for k in ("run_id", "lm", "projector", "stage", "recipe", "video", "history", "value", "act_dim", "state_clip",
                                                      "action_clip", "action_scale", "vit_head_text", "tiny", "sim_data", "fast_scale")})))


if __name__ == "__main__":
    main(*sys.argv[1:3])
