"""Small helpers for pipeline.sh. Standard library only, except `bf16`, which needs torch (run it
with the stage-2 environment's Python).

  python3 pipeline_tools.py segments FIRST TOTAL EVERY       the step targets: 5000 10000 20000 30000
  python3 pipeline_tools.py gate OUT_DIR                     "pass|fail|none" TAB a one-line summary
  python3 pipeline_tools.py eval RESULTS STAGE RUN STEP KIND one JSON line for evals.jsonl
  python3 pipeline_tools.py nan LOG OFFSET                   exit 0 if a step line after OFFSET has nan or inf
  $PY pipeline_tools.py bf16 SRC DST                         the weights of SRC in bfloat16 (half the size)
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path


def segments(first: int, total: int, every: int) -> list[int]:
    out = [min(first, total)]
    k = every
    while k < total:
        if k > out[-1]:
            out.append(k)
        k += every
    if total > out[-1]:
        out.append(total)
    return out


def gate(out_dir: str) -> str:
    # not the evaluation EMA's (gate.py --ema): stage 2b starts from the raw weights
    fs = [f for f in Path(out_dir).glob("gate-*.json") if f.name != "gate-baseline.json" and not f.stem.endswith("-ema")]
    if not fs:
        return "none\tno gate result yet"
    f = max(fs, key=lambda f: f.stat().st_mtime)
    r = json.loads(f.read_text())
    pct = lambda k: f"{100 * r[k]:.1f}%" if isinstance(r.get(k), (int, float)) else "n/a"
    b = r.get("baseline") or {}
    bp = lambda k: f"{100 * b[k]:.1f}%" if isinstance(b.get(k), (int, float)) else "n/a"
    s = (f"{f.name} ({r.get('weights', 'raw')} weights): VQAv2 {pct('vqa')} (baseline {bp('vqa')}, shuffled {pct('vqa_shuffled')}), "
         f"boxes IoU>=0.5 {pct('box_iou50')} (baseline {bp('box_iou50')}, shuffled {pct('box_iou50_shuffled')}); "
         f"rule: {r.get('rule', '?')}")
    if r.get("why"):
        s += "; why: " + "; ".join(r["why"])
    return ("pass" if r.get("pass") else "fail") + "\t" + s


def eval_line(results: str, stage: str, run: str, step: str, kind: str) -> str:
    r = json.loads(Path(results).read_text())
    tasks = {k: round(float(v["success"]), 4) for k, v in r.get("tasks", {}).items()}
    return json.dumps(dict(stage=stage, run=run, step=int(step), kind=kind, tasks=tasks,
                           overall=round(float(r.get("mean_success", float("nan"))), 4),
                           episodes=len(r.get("episodes", [])), nonfinite_calls=r.get("nonfinite_calls"),
                           weights=r.get("weights", "raw"), grasp=r.get("grasp"),
                           time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))


def has_nan(log: str, offset: str) -> bool:
    with open(log, "rb") as f:
        f.seek(int(offset))
        text = f.read().decode(errors="replace")
    pat = re.compile(r"\b(nan|inf)\b", re.IGNORECASE)
    return any(line.startswith("step ") and pat.search(line) for line in text.splitlines())


def bf16(src: str, dst: str):
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    for key in ("model", "ema"):       # "ema": the evaluation EMA of train.py --eval-ema, if saved
        if key in ck:
            ck[key] = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in ck[key].items()}
    ck["note"] = "weights stored in bfloat16 to save space; they load into the float32 model as usual"
    tmp = Path(dst).with_suffix(".tmp")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, tmp)
    tmp.replace(dst)


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "segments":
        print(" ".join(map(str, segments(*map(int, args)))))
    elif cmd == "gate":
        print(gate(*args))
    elif cmd == "eval":
        print(eval_line(*args))
    elif cmd == "nan":
        sys.exit(0 if has_nan(*args) else 1)
    elif cmd == "bf16":
        bf16(*args)
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
