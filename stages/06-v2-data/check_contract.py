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
"""Run v2 loader samples through the model side's own code (stages/02-base-vla/v2.py): v2_example,
collate and PairedNumbered, with Bridge from the smoke data root and the other robots from a packed
test store. Shows the two sides agree on the sample format of V2.md, section 2.

Run from the repo root (needs the cached Qwen3 tokenizer and the smoke data root, which
stages/02-base-vla/test_v2.py builds):
  OPI_V2_STORE=<packed store> [OPI_V2_FAST=<fast_refit.py output>] uv run stages/06-v2-data/check_contract.py
The model code is read from git ref OPI_V2_REF (default "v2", the branch it lives on until it merges;
set it empty to use the working tree).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def model_code(ref):
    """The v2 model code lives on its own branch until it merges. Copy stages 0 to 2
    at git ref `ref` into a scratch folder and import from there; ref "" uses the working tree."""
    if not ref:
        return HERE.parent / "02-base-vla"
    import subprocess
    import tarfile
    import tempfile
    import atexit
    import shutil
    out = Path(tempfile.mkdtemp(prefix="v2-model-"))
    atexit.register(shutil.rmtree, out, True)
    tar = subprocess.run(["git", "-C", str(REPO), "archive", ref, "stages/02-base-vla", "stages/01-noise-into-motion",
                          "stages/00-set-the-table"],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=__import__("io").BytesIO(tar)) as t:
        t.extractall(out, filter="data")
    return out / "stages" / "02-base-vla"


sys.path.insert(0, str(model_code(os.environ.get("OPI_V2_REF", "v2"))))
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import vla as V  # noqa: E402
import v2 as W  # noqa: E402
import smoke_data  # noqa: E402
from v2_frames import V2Frames, V2Mix, V2Source  # noqa: E402


def main():
    from transformers import AutoTokenizer
    from batches import ImageAug, Prompter
    from common import REVISIONS
    from loader import BridgeFrames
    repo = V.LMS["qwen3"]["repo"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), "qwen3")
    data = REPO / "outputs" / "smoke" / "data"
    if not (data / "datasets" / "bridge_jpeg").exists():
        smoke_data.make_root(data)
    store = Path(os.environ["OPI_V2_STORE"]).expanduser()
    aug = ImageAug(seed=0)
    sources = {"bridge": W.BridgeV2Source(BridgeFrames("train", root=data), None, augment=aug)}
    for name in ("fractal", "bc_z", "taco_play", "droid", "so100_v1", "so100_v2", "so100_v3", "droid_fail", "soar_fail"):
        if (store / name / "meta" / "stats.json").exists():
            sources[name] = V2Source(V2Frames(name, "train", root=store), augment=aug)
    mix = V2Mix(sources, {n: 1.0 for n in sources})
    # stage 5's guards when the model code has them (v2.STAGE5_V2; V2.md, section 5b)
    s = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32,
                                  **getattr(W, "STAGE5_V2", {})))
    ds = W.V2Samples(mix, p, s, seed=0)
    sampler = iter(W.PairedNumbered(np.arange(len(mix)), 0, mix.partner, 0))
    keys = [next(sampler) for _ in range(64)]
    paired = sum(1 for a, b in zip(keys[::2], keys[1::2]) if mix.partner(a[0]) == b[0])
    batch = W.collate([ds[k] for k in keys])
    seen = {mix.names[mix.locate(k[0])[0]] for k in keys}
    print(f"collated {len(keys)} samples from {sorted(seen)}: ids {tuple(batch['ids'].shape)}, "
          f"actions {tuple(batch['actions'].shape)}, {paired} of 32 pairs are TD partners", flush=True)
    assert batch["actions"].shape[-1] == 32 and torch.isfinite(batch["actions"]).all()
    for name in sources:
        if name == "bridge":
            continue
        i = int(mix.offsets[mix.names.index(name)])
        ex = ds[(i, 5)]
        text = p.tok.decode([t for t, k in zip(ex["ids"], ex["kind"]) if k == V.KIND_TEXT])
        assert "Robot:" in text and "Task:" in text, text
    if hasattr(W, "STAGE5_V2"):
        for name in ("droid_fail", "soar_fail"):
            if name not in sources:
                continue
            i = int(mix.offsets[mix.names.index(name)])
            ex = W.V2Samples(mix, p, dict(s, wrong_instruction=0.0), seed=0)[(i, 5)]
            assert ex["v_has"] and not ex["v_success"] and ex["v_fail_q"] == (s["fail_policy"] == "low_q") and ex["v_domain"] == "real", name
            assert ex["n_codes"] == -1 and not any(t >= 0 for t in ex["reason_tgt"]), name
            print(f"{name}: a real failure, value data kept, policy {'only at low q' if ex['v_fail_q'] else 'untouched'} (key {ex['v_key']}, "
                  f"return {ex['v_return']:.3f}, t_ref {mix.get(i)['value']['t_ref']:.1f} s)", flush=True)
        negs = [b for b in [ds[(int(k[0]), 1000 + n)] for n, k in enumerate(keys)] if b["v_neg"]]
        print(f"wrong-instruction negatives: {len(negs)} of {len(keys)} draws (setting {s['wrong_instruction']})",
              flush=True)
        assert all(not np.asarray(b["action_mask"]).any() and not b["v_success"] for b in negs)
    if os.environ.get("OPI_V2_FAST"):              # a folder written by fast_refit.py
        from fast_refit import MultiFast
        mf = MultiFast(os.environ["OPI_V2_FAST"])
        for name in sources:
            if name == "bridge":
                continue
            raw = V2Source(V2Frames(name, "train", root=store), fast=mf).get(0)
            assert raw["codes"] and all(0 <= c < 1024 for c in raw["codes"]), (name, raw["codes"])
            back = mf.decode([raw["codes"]], raw["embodiment"])[0]
            err = float(np.abs(back - raw["actions"][:, raw["action_dim_mask"]]).max())
            print(f"{name}: {len(raw['codes'])} FAST codes from the refit tokenizer, round-trip error {err:.3f}", flush=True)
    print("contract check passed", flush=True)


if __name__ == "__main__":
    main()
