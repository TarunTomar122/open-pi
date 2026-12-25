"""The control for the Google robot: the open-pi-zero authors' released Fractal checkpoint behind the suite's
server calls, so that our simulator setup, layouts and action conversion are tested by a policy whose scores are
published (its README, visual matching: coke can 97.9%, move near 78.7%, close drawer 75.0%, open drawer
49.5%, apple 46.6%). Runs in the pipeline-check environment, from the open-pi-zero folder's config.

  $PY reference_fractal.py --opz open-pi-envs/openpizero/open-pi-zero --ckpt fractal_beta_...pt --port 8801
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serving  # noqa: E402


def rpy_to_xyzw(rpy):
    (cr, cp, cy), (sr, sp, sy) = np.cos(np.asarray(rpy) / 2), np.sin(np.asarray(rpy) / 2)
    return np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                     cr * cp * cy + sr * sp * sy])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opz", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True,
                    help="PaliGemma's tokenizer files (built from Google's public paligemma_tokenizer.model)")
    ap.add_argument("--port", type=int, default=8801)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--bf16", action="store_true", help="faster; the published scores are the same within noise")
    a = ap.parse_args()
    torch.set_num_threads(2)
    a.ckpt, a.tokenizer = a.ckpt.resolve(), a.tokenizer.resolve()
    os.chdir(a.opz)
    sys.path.insert(0, str(a.opz))
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from src.model.vla.pizero import PiZeroInference
    from src.model.vla.processing import VLAProcessor
    cfg = OmegaConf.load("config/eval/fractal_apple.yaml")
    model = PiZeroInference(cfg, use_ddp=False)
    sd = torch.load(a.ckpt, weights_only=True, map_location="cpu", mmap=True)["model"]
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()}, strict=True)
    model.freeze_all_weights()
    dtype = torch.bfloat16 if a.bf16 else torch.float32
    model.to(dtype).to("cuda").eval()
    st = json.loads(Path("config/fractal_statistics.json").read_text())
    q = lambda part, k: np.array(st[part][k], np.float64)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, padding_side="right")
    proc = VLAProcessor(tok, num_image_tokens=256, max_seq_len=276, tokenizer_padding="max_length")
    torch.manual_seed(0)

    @torch.inference_mode()
    def act(reqs):
        ims = torch.stack([torch.as_tensor(r["image"], dtype=torch.uint8).permute(2, 0, 1) for r in reqs])
        m = proc(text=[r["instruction"] for r in reqs], images=ims)
        pro = []
        for r in reqs:
            s = np.asarray(r["state"], np.float64)
            quat = rpy_to_xyzw(s[3:6])
            pro.append(np.concatenate([s[:3], quat, [1 - s[6]]]))
        lo, hi = q("proprio", "p01"), q("proprio", "p99")
        pro = np.clip(2 * (np.stack(pro) - lo) / (hi - lo + 1e-8) - 1, -1, 1)
        mask, vp, pp, ap_ = model.build_causal_mask_and_position_ids(m["attention_mask"], dtype=dtype)
        pre, am = model.split_full_mask_into_submasks(mask)
        x = dict(input_ids=m["input_ids"], pixel_values=m["pixel_values"].to(dtype), image_text_proprio_mask=pre,
                 action_mask=am, vlm_position_ids=vp, proprio_position_ids=pp, action_position_ids=ap_,
                 proprios=torch.as_tensor(pro, dtype=dtype)[:, None])
        y = model(**{k: v.to("cuda") for k, v in x.items()}).float().cpu().numpy().astype(np.float64)
        lo, hi = q("action", "p01")[:6], q("action", "p99")[:6]
        outs = []
        for c in y:
            c = c.copy()
            c[:, :6] = (np.clip(c[:, :6], -1, 1) + 1) / 2 * (hi - lo) + lo
            outs.append(dict(chunk_raw=c.astype(np.float32), nonfinite=np.int32((~np.isfinite(c)).sum())))
        return outs

    info = dict(policy="open-pi-zero Fractal-Beta (reference)", step=29576, weights="released",
                robots=dict(google_robot=dict(dim=7, act_steps=2, horizon=4, image_side=224, resize="lanczos")))
    serving.serve(act, info, "localhost", a.port, a.max_batch)


if __name__ == "__main__":
    main()
