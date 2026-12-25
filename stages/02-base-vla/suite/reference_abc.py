"""The control for the YAM: ABC's released policies (Apache-2.0, a DINOv3 backbone inside) behind the suite's server
calls. ABC's published counts are "success at any instant" (our success_ever), from 20 seeds, with overlapping
inference; here each call waits, as for our own model.
  the handover finetune          18 / 20    prepare.py --sim-checkpoint sim_inhand_transfer_the_item_to_other_side
  the five-task parent (200k)    bottles, mug and rack: no table published; the finetunes reach 19 and 15 of 20

Runs in ABC's own environment:
  ABC_ROOT=<abc checkout> python reference_abc.py --ckpt handover=<25000.pt> --ckpt bottles,mug,rack=<200k.pt>
Every 15 executed steps the policy is asked again, with the last executed actions as its prefix, as eval_policy.py does.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serving  # noqa: E402

ACT = 15
FINETUNED = {"handover": "sim inhand transfer the item to other side", "bottles": "sim put the plastic bottles in the bin",
             "rack": "sim load the plates into the dish rack"}
PARENT = {"bottles": "sim throw plastic bottles in bin", "mug": "sim turn mug right side up",
          "rack": "sim load plates into tabletop dish rack"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, metavar="TASK[,TASK]=FILE")
    ap.add_argument("--port", type=int, default=8803)
    a = ap.parse_args()
    root = Path(os.environ["ABC_ROOT"]).resolve()
    sys.path.insert(0, str(root))
    from abc_minimal.eval_policy import SimEvalConfig
    from abc_minimal.policy import DiTInferencePolicy
    policies, prompts = {}, {}
    for c in a.ckpt:
        tasks, path = c.split("=", 1)
        parent = "200k" in Path(path).name
        cfg = SimEvalConfig(checkpoint=path, prompt="sim")     # each call sends its own
        p = DiTInferencePolicy(Path(path), cfg, "cuda", model_config=cfg.model)
        for t in tasks.split(","):
            prompts[t] = (PARENT if parent else FINETUNED)[t]
            policies[t] = p
        print(tasks, Path(path).name, "prefix below", p.trained_max_prefix, flush=True)
    last = OrderedDict()                                    # episode: the actions it carried out last

    def act(reqs):
        outs = []
        for r in reqs:
            task = r["episode"].split("/")[1]
            p = policies[task]
            n = p.trained_max_prefix - 1
            state = np.asarray(r["state"], np.float32)
            before = last.get(r["episode"]) if int(r["step"]) else None
            prefix = np.tile(state[None], (n, 1)) if before is None else before[-n:]
            w = r["wrist_image"]                            # the two views as sent: side by side, left first
            half = w.shape[1] // 2
            obs = dict(state=state, prompt=prompts[task], images={
                "top": r["image"].transpose(2, 0, 1), "left": w[:, :half].transpose(2, 0, 1), "right": w[:, half:].transpose(2, 0, 1)})
            m = p.model_config
            seed = np.abs(np.asarray(r["noise"]).view(np.int32)).astype(np.uint32).reshape(-1)[:8]
            z = np.random.default_rng(seed).standard_normal((m.chunk_length, m.action_dim), dtype=np.float32)
            y = p.infer(obs, noise=z, action_prefix=prefix, prefix_length=n)[n:n + ACT]
            last[r["episode"]] = y
            last.move_to_end(r["episode"])
            while len(last) > 64:
                last.popitem(last=False)
            outs.append(dict(chunk_raw=np.asarray(y, np.float32), nonfinite=np.int32((~np.isfinite(y)).sum())))
        return outs

    info = dict(policy="ABC-DiT (reference)", step=0, weights="released",
                robots=dict(yam=dict(dim=14, act_steps=ACT, horizon=ACT, resize="raw", control="native", prompts=prompts)))
    serving.serve(act, info, "localhost", a.port, 8)


if __name__ == "__main__":
    main()
