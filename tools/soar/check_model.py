# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.14.1", "torchvision==0.29.1", "transformers==4.57.6", "numpy==2.5.5", "pyarrow==26.0.1",
#                 "pillow==13.0.0", "scipy==1.18.1"]
# ///
"""Run packed SOAR samples through v2's own model-side code (v2_example and collate, on the CPU) with the v2
recipe's settings, --fail-policy low_q included, and check that nothing but the value expert gets a target.
Needs a v2 checkout with soar_v2.patch, a store with stats.json, and the cached Qwen3 tokenizer.

  SOAR_V2_CODE=<patched v2 checkout> uv run tools/soar/check_model.py --store $OPI_DATA/datasets/v2
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

V2 = Path(os.environ["SOAR_V2_CODE"]).expanduser().resolve() / "stages"
for p in ("00-set-the-table/data", "06-v2-data", "02-base-vla"):
    sys.path.insert(0, str(V2 / p))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import v2 as W  # noqa: E402
import vla as V  # noqa: E402
from batches import Prompter  # noqa: E402
from common import REVISIONS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from v2_frames import V2Frames, V2Mix, V2Source  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", required=True)
    root = Path(ap.parse_args().store).expanduser()
    repo = V.LMS["qwen3"]["repo"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), "qwen3")
    recipe = dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32, **W.STAGE5_V2)
    assert recipe["fail_policy"] == "low_q"
    src = V2Source(V2Frames("soar", "train", root=root), latents=True, video="frames")
    mix = V2Mix({"soar": src}, {"soar": 1.0})
    for wrong in (0.0, 0.15):
        ds = W.V2Samples(mix, p, W.settings_from_args(dict(recipe, wrong_instruction=wrong)), seed=0)
        ex = [ds[(i, k)] for k, i in enumerate(range(0, len(mix), max(1, len(mix) // 48)))]
        b = W.collate(ex)
        assert b["v_has"].all() and set(e["v_key"] for e in ex) == {"widowx/soar"}
        assert not b["action_mask"].any() and not b["v_fail_q"].any(), "a policy target"
        assert all(e["n_codes"] == -1 for e in ex) and not any(t >= 0 for e in ex for t in e["reason_tgt"]), "a text target"
        assert not any(e.get("has_video") for e in ex), "a video target"
        print(f"{len(ex)} samples, {int(b['v_success'].sum())} successes, wrong-instruction share {wrong}: value targets only")
    src.f.value_only = False
    e = W.V2Samples(mix, p, W.settings_from_args(dict(recipe, wrong_instruction=0.0)), seed=0)[(0, 1)]
    assert np.asarray(e["action_mask"]).any() and e["v_fail_q"]
    print("without the value_only mark the same sample would train the action head at a low quality level")


if __name__ == "__main__":
    main()
