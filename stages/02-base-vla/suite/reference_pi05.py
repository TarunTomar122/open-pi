"""The control for the Franka: Physical Intelligence's released pi0.5-DROID (the joint-position version, the one
MolmoSpaces evaluates) behind the suite's server calls. Published on these four tasks (MolmoAct2, arXiv 2605.02881,
table 4): pick 36.4%, pick and place 13.6%, open 22.7%, close 65.1%, average 34.5%.

Runs in openpi's own environment (the fork MolmoSpaces names, github.com/omarrayyann/openpi):
  XLA_PYTHON_CLIENT_PREALLOCATE=false python reference_pi05.py --port 8802
The inputs are made as MolmoSpaces' pi_policy.py makes them; 8 of the 15 predicted steps run before the next call.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serving  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_droid_jointpos")
    ap.add_argument("--ckpt", default="gs://openpi-assets/checkpoints/pi05_droid_jointpos")
    ap.add_argument("--port", type=int, default=8802)
    a = ap.parse_args()
    from openpi.policies import policy_config
    from openpi.shared import download
    from openpi.training import config
    from openpi_client.image_tools import resize_with_pad
    policy = policy_config.create_trained_policy(config.get_config(a.config), download.maybe_download(a.ckpt))

    def act(reqs):
        outs = []
        for r in reqs:
            s = np.asarray(r["state"], np.float64)
            y = policy.infer({"observation/exterior_image_1_left": resize_with_pad(r["image"], 224, 224),
                              "observation/wrist_image_left": resize_with_pad(r["wrist_image"], 224, 224),
                              "observation/joint_position": s[:7], "observation/gripper_position": s[7:8],
                              "prompt": r["instruction"].rstrip(".") + "."})["actions"]
            outs.append(dict(chunk_raw=np.asarray(y, np.float32), nonfinite=np.int32((~np.isfinite(y)).sum())))
        return outs

    s = np.zeros((352, 624, 3), np.uint8)
    act([dict(state=np.zeros(8), image=s, wrist_image=s, instruction="warm up")])
    info = dict(policy="pi0.5-DROID, joint positions (reference)", step=0, weights="released",
                robots=dict(franka=dict(dim=8, act_steps=8, horizon=15, resize="raw", control="joint")))
    serving.serve(act, info, "localhost", a.port, 4)


if __name__ == "__main__":
    main()
