# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0"]
# ///
"""P13 compare: one self-contained HTML page that shows two labelling runs side by side (docs/reasoning.md).

Picks --n task keyframes (default 10) at random from chains that came out valid in both runs, and
shows for each one the frame (512 px, with every filled point drawn), the chain's instructions,
the memory going in, and then each run's output: effort, think, subtask, memory out and motion.
Under each pair it also shows the chain-level fields (chain task, objects) and the run's quality
numbers from quality.json. Run p13_check.py on both runs first.

Output: derived/reason/compare-<a>-<b>.html

Run from the repo root:
  uv run stages/00-set-the-table/data/p13_compare.py --a off --b medium
"""
import argparse
import base64
import html
import io
import json
import random

import pyarrow.parquet as pq

from common import Paths, banner
from reason_io import FrameStore, reason_dir

SEED = 0
W = 512


def frame_png(fs: FrameStore, r, points) -> str:
    from PIL import Image, ImageDraw
    im = Image.fromarray(fs.image(r["episode_index"], r["frame"])).resize((W, W))
    d = ImageDraw.Draw(im)
    for name, p in points.items():
        x, y = p[0] * W / 1000, p[1] * W / 1000
        col = "yellow" if name == "gripper" else "red"
        d.ellipse((x - 6, y - 6, x + 6, y + 6), outline=col, width=3)
        d.text((x + 8, y - 6), name, fill=col)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def used_points(*rows):
    pts = {}
    for r in rows:
        u = json.loads(r["points"])
        for name, p in u["think"] + u["motion"]:
            if p is not None:
                pts[name] = p
    return pts


def block(r, q) -> str:
    e = html.escape
    return (f"<div class='lbl'>effort</div><div>{e(r['effort'] or '')}</div>"
            f"<div class='lbl'>think</div><div>{e(r['think'] or '')}</div>"
            f"<div class='lbl'>subtask</div><div><b>{e(r['subtask'] or '')}</b></div>"
            f"<div class='lbl'>memory out</div><pre>{e(r['memory_out'] or '')}</pre>"
            f"<div class='lbl'>motion</div><div>{e(r['motion'] or '')}</div>")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", default="off")
    ap.add_argument("--b", default="medium")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    paths = Paths()
    banner("P13 compare", paths)
    out = reason_dir(paths)
    runs = {k: out / f"label-{k}" for k in (args.a, args.b)}
    rows = {k: {(r["chain_id"], r["step_id"]): r for r in pq.read_table(d / "reasoning.parquet").to_pylist()}
            for k, d in runs.items()}
    quality = {k: json.load(open(d / "quality.json")) for k, d in runs.items()}
    both = sorted(k for k in rows[args.a] if k in rows[args.b] and rows[args.a][k]["is_task"])
    rng = random.Random(args.seed)
    # At most two keyframes per chain, so the page covers many scenes.
    by_chain = {}
    for k in rng.sample(both, len(both)):
        by_chain.setdefault(k[0], [])
        if len(by_chain[k[0]]) < 2:
            by_chain[k[0]].append(k)
    pick = []
    for ks in by_chain.values():
        pick += ks[:1]
    for ks in by_chain.values():
        pick += ks[1:]
    pick = sorted(pick[:args.n])
    fs = FrameStore(paths)
    e = html.escape

    def summary(k):
        q = quality[k]
        c, a, m = q["cost"], q["agreement"], q["coordinates"]
        return (f"<b>{e(k)}</b>: {q['schema']['valid_after_repair']} of {q['schema']['chains']} chains valid; "
                f"points from the detector {m['share_from_detector']:.0%}, dropped {m['share_dropped']:.0%}; "
                f"{c['per_episode']['input']:,} input and {c['per_episode']['output']:,} output tokens per episode; "
                f"median {c['seconds_per_reply']['median']} s per reply; agreement {e(json.dumps(a))[:300]}")

    parts = [f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>P13 labels: {e(args.a)} vs {e(args.b)}</title>
<style>body{{font-family:Georgia,serif;background:#fbfaf7;color:#222;max-width:1500px;margin:24px auto;padding:0 16px}}
h1{{font-weight:normal}} .ex{{display:grid;grid-template-columns:{W}px 1fr 1fr;gap:16px;border-top:1px solid #ccc;padding:16px 0}}
.lbl{{font:11px sans-serif;color:#888;text-transform:uppercase;margin-top:6px}} pre{{white-space:pre-wrap;font:12px monospace;margin:2px 0}}
.col h3{{margin:0 0 4px 0;font-weight:normal}} .meta{{font-size:13px;color:#444}} .sum{{font-size:13px;margin:4px 0}}</style></head><body>
<h1>Reasoning labels: thinking {e(args.a)} vs thinking {e(args.b)}</h1>
<p class='meta'>Labeller: Qwen 3.5 397B (open weights). Each row shows one task keyframe: the frame with the filled points
(red: objects, yellow: gripper), what the robot knew going in, and each run's output. Coordinates are filled by our code from
the detector and the gripper track; the model only names objects.</p>
<p class='sum'>{summary(args.a)}</p><p class='sum'>{summary(args.b)}</p>"""]
    for k in pick:
        ra, rb = rows[args.a][k], rows[args.b][k]
        img = frame_png(fs, ra, used_points(ra, rb))
        ctx = (f"<div class='meta'><b>{e(k[0])} {e(k[1])}</b> · episode {ra['position'] + 1} of {ra['chain_len']} · "
               f"frame {ra['frame']}<br>instruction: {e(ra['instruction'])}<br>steering subtask: {e(ra['steer_subtask'] or '')}"
               f"<br>ECoT subtask: {e(ra['ecot_subtask'] or '')}</div>")
        cols = []
        for name, r in ((args.a, ra), (args.b, rb)):
            cols.append(f"<div class='col'><h3>thinking {e(name)}</h3><div class='meta'>chain task: {e(r['chain_task'])}"
                        f"<br>objects: {e(', '.join(r['objects']))}</div><div class='lbl'>memory in</div>"
                        f"<pre>{e(r['memory_in'] or '')}</pre>{block(r, None)}</div>")
        parts.append(f"<div class='ex'><div><img src='data:image/jpeg;base64,{img}' width='{W}'>{ctx}</div>{''.join(cols)}</div>")
    parts.append("</body></html>")
    f = out / f"compare-{args.a}-{args.b}.html"
    f.write_text("\n".join(parts))
    print(f"P13 compare: {len(pick)} keyframes from {len({k[0] for k in pick})} chains -> {f}")


if __name__ == "__main__":
    main()
