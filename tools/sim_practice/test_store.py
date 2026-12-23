# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""The packed practice runs through the v2 loader itself (branch v2, stages/06-v2-data).

  git archive v2 | tar -x -C /tmp/v2tree
  uv run tools/sim_practice/test_store.py --code /tmp/v2tree --store $OPI_DATA/datasets/v2

--code is a checkout of a v2 branch, never changed here. The loader knows its sources by name, so
the test adds the entry a branch without sim_practice_v2.patch still needs (SOURCE_ENTRY and TAG) in memory.
Tests:
  loads       V2Frames opens train and val; every episode is there, val holds whole layouts
  samples     V2Source samples have the contract's keys, shapes and ranges; past frames, chunk masks and
              the TD partner are right; no wrist view
  labels      success is the recorded outcome; both outcomes on every task in train; a value-only source
              (bc False), ranked as widowx/practice per task, t_ref from the task's own wins
  actions     a row's raw arm action is the next state minus this one, 0 at the last row
  separate    only the 8 practice tasks, layouts 1100 and up, no test instruction, no test photo
  mix         V2Mix gives the source its share: FAILURE_MIX's, or 2 points of droid_fail where it has none
  domain      with DOMAIN_LINE in place of the loader's line, samples say domain "sim" (and "real" before)
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

NAME = "sim_practice"
SOURCE_ENTRY = dict(name=NAME, kind="sim", repo="tarat122/open-pi-sim-practice", revision="main",
                    licence="private: ManiSkill assets, treated as CC BY-NC 4.0", embodiment="widowx_bridge", camera="3rd_view_camera",
                    fps=5, step=1, horizon=8, action="delta_eef", gb_download=2.5, role="value", family="practice",
                    stats_from="bridge_v1", redistribute=False)
TAG = "widowx"
DOMAIN_LINE = ('domain="real"', 'domain=f.info.get("domain", "real")')
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", required=True, help="a checkout of a v2 branch")
    ap.add_argument("--store", required=True, help="the folder that holds sim_practice/")
    a = ap.parse_args()
    data = Path(a.code) / "stages" / "06-v2-data"
    sys.path[:0] = [str(data), str(HERE.parents[1] / "stages" / "02-base-vla")]
    import sources
    if NAME not in sources.SOURCES:
        sources.SOURCES[NAME] = sources.Source(**SOURCE_ENTRY)
        sources.TAGS[NAME] = TAG
        if hasattr(sources, "SPLIT_TAGS"):
            sources.SPLIT_TAGS[NAME] = TAG
    import practice_tasks as P
    import v2_frames as F
    store = Path(a.store)
    eps = pq.read_table(store / NAME / "meta" / "episodes.parquet").to_pylist()
    by = {e["episode"]: e for e in eps}

    fr = {s: F.V2Frames(NAME, s, root=store) for s in ("train", "val")}
    assert sum(len(f.ep_start) for f in fr.values()) == len(eps) and sum(map(len, fr.values())) == sum(e["n_rows"] for e in eps)
    where = {s: {(e["task_id"], e["layout"]) for e in eps if e["split"] == s} for s in fr}
    assert not where["train"] & where["val"]
    print(f"ok  loads: {len(fr['train'].ep_start)} train and {len(fr['val'].ep_start)} val episodes, {sum(map(len, fr.values())):,} rows")

    rng = np.random.default_rng(0)
    seen = Counter()
    for split, f in fr.items():
        src = F.V2Source(f)
        rows = rng.choice(len(f), min(400, len(f)), replace=False).tolist() + [f.ep_start[e] for e in list(f.ep_start)[:20]]
        rows += [f.ep_start[e] + f.ep_len[e] - 1 for e in list(f.ep_start)[:20]]
        for i in rows:
            s = src.get(int(i), 3)
            e, r, n = by[s["episode"]], s["frame"], by[s["episode"]]["n_rows"]
            assert s["image"].shape == (256, 256, 3) and s["image"].dtype == np.uint8 and s["image"].std() > 5
            assert s["past_images"].shape == (5, 256, 256, 3) and s["past_valid"].tolist() == [r >= k for k in (25, 20, 15, 10, 5)]
            assert s["state"].shape == (7,) and np.abs(s["state"]).max() <= 1.2 and s["state_dim_mask"].all()
            assert s["actions"].shape == (8, 7) and np.abs(s["actions"]).max() <= 1 and s["action_mask"].sum() == min(8, n - r)
            assert s["embodiment"] == TAG and s["fps"] == 5.0 and s["codes"] is None and s["reason"] is None
            assert src.partner(int(i)) == (i + 4 if r + 4 < n else -1) and not s.get("has_wrist", False)
            v = s["value"]
            assert v["success"] is e["success"] and v["bc"] is False and v["key"] == "widowx/practice" and v["ep_len"] == n
            assert v["task"] == s["instruction"] == e["instruction"]
            seen[split, v["domain"]] += 1
    if "wrist" in F.V2Source.__init__.__code__.co_varnames:
        assert F.V2Source(fr["train"], wrist=True).get(0)["has_wrist"] is False
    print(f"ok  samples: {sum(seen.values())} drawn")

    for task in P.PRACTICE_TASKS:
        es = [e for e in eps if e["task_id"] == task]
        assert {e["success"] for e in es if e["split"] == "train"} == {True, False}, task
        assert all(e["match_group"] == task and e["sim_data"] for e in es)
        med = float(np.median([(e["n_rows"] - 1) / 5 for e in es if e["success"]]))
        first = next(e for e in es if e["split"] == "train")["episode"]
        assert abs(fr["train"].t_ref[first] - med) < 1e-6
    print("ok  labels: both outcomes on all 8 tasks, t_ref from each task's own wins")

    f = fr["train"]
    for e in rng.choice(list(f.ep_start), 100).tolist():
        i, n = f.ep_start[e], f.ep_len[e]
        d = f.state[i + 1:i + n, :6] - f.state[i:i + n - 1, :6]
        d[:, 3:] = (d[:, 3:] + np.pi) % (2 * np.pi) - np.pi
        assert np.abs(d - f.action[i:i + n - 1, :6]).max() < 1e-5 and not f.action[i + n - 1, :6].any()
        assert set(np.unique(f.action[i:i + n, 6]).tolist()) <= {0.0, 1.0}
    print("ok  actions")

    assert {e["task_id"] for e in eps} == set(P.PRACTICE_TASKS) and min(e["layout"] for e in eps) >= P.ROLLOUT_START
    assert not {e["instruction"] for e in eps} & {P.REGISTRY[t]["instruction"] for t in P.TEST_TASKS + P.VALUE_CHECK_TASKS}
    assert all(re.fullmatch(r"bg-\d\d", e["background"]) for e in eps)
    print(f"ok  separate: {len({e['background'] for e in eps})} table photos, layouts "
          f"{min(e['layout'] for e in eps)} to {max(e['layout'] for e in eps)}")

    plan = dict(F.FAILURE_MIX)
    if NAME not in plan:
        plan.update({"droid_fail": plan["droid_fail"] - 0.02, NAME: 0.02})
    w = F.with_failures({"bridge": 1.0}, plan)
    class Fake:
        def __len__(self): return 50_000
    mix = F.V2Mix({k: F.V2Source(f) if k == NAME else Fake() for k in w}, w)
    draws = Counter(mix.names[mix.locate(int(i))[0]] for i in rng.integers(0, len(mix), 40_000))
    assert abs(mix.share[NAME] - plan[NAME] / sum(w.values())) < 1e-3 and abs(draws[NAME] / 40_000 - plan[NAME]) < 0.004
    print(f"ok  mix: {100 * mix.share[NAME]:.2f}% of draws")

    text = (data / "v2_frames.py").read_text()
    if not hasattr(fr["train"], "domain"):               # sim_practice_v2.patch is not applied
        assert text.count(DOMAIN_LINE[0]) == 1
        mod = type(sys)("v2_frames_domain")
        mod.__file__ = str(data / "v2_frames.py")
        sys.modules[mod.__name__] = mod
        exec(compile(text.replace(*DOMAIN_LINE), mod.__file__, "exec"), mod.__dict__)
        assert {d for _, d in seen} == {"real"} and mod.V2Source(mod.V2Frames(NAME, "val", root=store)).get(0)["value"]["domain"] == "sim"
        print('ok  domain: "sim" with the one-line change; this branch as it stands calls these runs REAL')
    else:
        assert {d for _, d in seen} == {"sim"}
        print('ok  domain: "sim"')


if __name__ == "__main__":
    main()
