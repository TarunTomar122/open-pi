# /// script
# requires-python = ">=3.12,<3.13"
# ///
"""One rule per community SO-100/101 set from the check of its text against its video
(docs/pilots/2026-12-24-ivy-labels.md): a vision model (Ivy, GPT 6.1 Sol) looked at up to 5 episodes of
every set in so100_v1 and so100_v2 and said whether the stored text fits what the arm does. so100_v3 was
checked the same way with Qwen 3.5 397B (so100_audit.py: Ivy's question and rule, 8 frames per episode).

  verdict       rule   what the loader does (OPI_V2_SO100_SETS=ivy, v2_frames.V2Frames._set_rules)
  label_ok      keep   the set stays, also where its text is the recording tool's default ("grasp a lego
                       block and put it in the bin"), which filter_v2.py otherwise drops (label_template)
  label_loose   half   samples start at every other row, so the set gets half the draws per row
  label_wrong   drop   every episode leaves
  unclear       drop   every episode leaves
A loose set whose text is the default one still leaves with filter_v2.py's lists (4 sets, 230 episodes).
Every other rule (filter_v2.py's lists, the calibration check, sources.label_problem) applies as before.
A set the file does not name is left alone. so100_v4 has no such check: its 6 rows (checked 0) are sets left out by hand, 4 after
the run of 1 January 2027 and 2 on 2 January, kamada-riku's, whose gripper counts the other way (shut at 96, wide open at 58 to 71).

so100_ivy_sets.csv, next to this file, holds the verdicts. To make it again from the labels
(open-pi-ivy-labels on the Hub, so100_label_check_sets.json):
  uv run stages/06-v2-data/so100_sets.py --labels <so100_label_check_sets.json>
(the sources the labels do not cover keep their rows; so100_audit.py's sets file goes in the same way)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILE = HERE / "so100_ivy_sets.csv"
RULE = {"label_ok": "keep", "label_loose": "half", "label_wrong": "drop", "unclear": "drop"}
COLUMNS = ("source", "set", "verdict", "rule", "episodes", "checked", "fits_yes", "fits_partly", "fits_no", "fits_unclear")


def load_rules(path: str, source: str) -> dict[str, str]:
    """{set: keep | half | drop} for one community source; path "ivy" is so100_ivy_sets.csv."""
    p = FILE if path == "ivy" else Path(path).expanduser()
    with open(p, newline="") as f:
        out = {r["set"]: r["rule"] for r in csv.DictReader(f) if r["source"] == source}
    bad = sorted(set(out.values()) - {"keep", "half", "drop"})
    if bad:
        raise ValueError(f"{p}: unknown rule(s) {bad}; use keep, half or drop")
    return out


def build(labels: Path, out: Path = FILE) -> list[dict]:
    rows = [dict(source=r["set"], set=r["repo"], verdict=r["verdict"], rule=RULE[r["verdict"]],
                 episodes=r["episodes_in_set"], checked=r["episodes_checked"],
                 **{k: r[k] for k in COLUMNS if k.startswith("fits_")}) for r in json.loads(Path(labels).read_text())]
    if Path(out).exists():                    # keep the verdicts of the sources these labels do not cover
        new = {r["source"] for r in rows}
        with open(out, newline="") as f:
            rows += [r for r in csv.DictReader(f) if r["source"] not in new]
    rows.sort(key=lambda r: (r["source"], r["set"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", required=True, help="so100_label_check_sets.json of open-pi-ivy-labels on the Hub, or so100_audit.py's sets file")
    ap.add_argument("--out", default=str(FILE))
    a = ap.parse_args()
    rows = build(Path(a.labels).expanduser(), Path(a.out).expanduser())
    for v, rule in RULE.items():
        hit = [r for r in rows if r["verdict"] == v]
        print(f"{v:<12} {rule:<5} {len(hit):>4} sets {sum(int(r['episodes']) for r in hit):>7,} episodes")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
