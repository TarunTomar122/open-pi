# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.14.1", "torchvision==0.29.1", "transformers==4.57.6", "numpy==2.5.5", "pyarrow==26.0.1",
#                 "pillow==13.0.0", "scipy==1.18.1"]
# ///
"""Packed practice runs through v2's own model-side code (v2_example and collate, on the CPU) with the v2
recipe's settings. Checks what each sample trains: V and Q on its true outcome in the "sim" domain, the
policy at a low quality level only, and no text or video. Needs a v2-wrist checkout with
sim_practice_v2.patch, the store, and the cached Qwen3 tokenizer. After tools/soar/check_model.py.

  uv run tools/sim_practice/check_model.py --code <patched v2 checkout> --store $OPI_DATA/datasets/v2
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", required=True)
    ap.add_argument("--store", required=True)
    a = ap.parse_args()
    for p in ("00-set-the-table/data", "06-v2-data", "02-base-vla"):
        sys.path.insert(0, str(Path(a.code).resolve() / "stages" / p))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import v2 as W
    import vla as V
    from batches import Prompter
    from common import REVISIONS
    from transformers import AutoTokenizer
    from v2_frames import V2Frames, V2Mix, V2Source

    repo = V.LMS["qwen3"]["repo"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), "qwen3")
    recipe = dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32, **W.STAGE5_V2)
    f = V2Frames("sim_practice", "train", root=Path(a.store))
    mix = V2Mix({"sim_practice": V2Source(f, latents=True, video="frames", wrist=True)}, {"sim_practice": 1.0})
    rows = np.linspace(0, len(mix) - 1, 64).astype(int).tolist()
    ds = W.V2Samples(mix, p, W.settings_from_args(dict(recipe, wrong_instruction=0.0)), seed=0)
    raw = [mix.get(i) for i in rows]
    ex = [ds[(i, k)] for k, i in enumerate(rows)]
    b = W.collate(ex)
    assert b["v_has"].all() and {e["v_key"] for e in ex} == {"widowx/practice"} and {e["v_domain"] for e in ex} == {"sim"}
    assert [bool(e["v_success"]) for e in ex] == [r["value"]["success"] for r in raw] and len({bool(e["v_success"]) for e in ex}) == 2
    assert all(e["v_fail_q"] for e in ex) and b["action_mask"].any(), "the policy should see these at a low q"
    assert all(e["n_codes"] == -1 for e in ex) and not any(t >= 0 for e in ex for t in e["reason_tgt"]), "a text target"
    assert not any(e.get("has_video") for e in ex), "a video target"
    assert not any(r["has_wrist"] for r in raw)
    ret = {w: float(np.mean([e["v_return"] for e in ex if bool(e["v_success"]) == w])) for w in (True, False)}
    assert ret[True] > ret[False]
    print(f"{len(ex)} samples, {sum(bool(e['v_success']) for e in ex)} from wins: sim domain, policy at low q only, no text, "
          f"video or wrist; mean return {ret[True]:.2f} for wins and {ret[False]:.2f} for failures")
    ds = W.V2Samples(mix, p, W.settings_from_args(dict(recipe, wrong_instruction=1.0)), seed=0)
    neg = [ds[(i, k)] for k, i in enumerate(rows)]
    n = [e for e in neg if e["v_neg"]]
    assert n and all(not np.asarray(e["action_mask"]).any() and not e["v_success"] for e in n)
    print(f"wrong-instruction negatives: {len(n)} of {len(neg)} with the share set to 1, value targets only")


if __name__ == "__main__":
    main()
