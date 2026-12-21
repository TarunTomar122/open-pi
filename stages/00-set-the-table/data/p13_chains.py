# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0"]
# ///
"""P13 chains: join Bridge episodes recorded back to back in the same scene into multi-step chains (docs/reasoning.md).

BridgeData V2 was recorded as continuous teleoperated play: one recording session holds about 20
trajectories in a row, often with no reset between them. The P14 sessions table
(derived/sessions/sessions.parquet, from p14_sessions.py) gives every trajectory's session, its place
in the session and the class of the link to the next one: "continuous" when the arm did not move
across the gap, "arm_jump" when it did, "end" at the end of a session. With that table, A is followed
by B when B is the next trajectory of A's session, both are in our store, both have an instruction
and the instructions differ. A link is kept when it is continuous (or, with --loose, an arm jump)
and the image test below shows the scene unchanged (at most --max-change-session, 0.10): this only
catches a scene reset by hand while the arm stood still.

Without the table (or with --ecot-order) we fall back to the old rule, consecutive episode ids in
one ECoT file, with the strict image test (--max-change, 0.035). P14 showed that this order is
shuffled within each session, so consecutive ids are rarely neighbours in time; the old rule kept 8
of 83 candidates on the first pilot. The session order kept 39 of 39 on the second.

The image test masks the robot arm (dark pixels in either frame, grown by two cells) and measures
the share of the remaining 64 x 64 cells whose brightness changed by more than 25 levels between A's
last frame and B's first, after the exposure is matched.

Linked episodes form chains, cut to at most --max-len episodes. Every other episode is a chain of
one, so every episode is labelled; single episodes still carry memory over their own subtasks.

Outputs, in derived/reason/:
  links.parquet     every candidate link with its change score and verdict
  chains.parquet    chain_id, position, episode_index, for every episode the pipeline labels
  chains.json       the counts: candidates, links, chains of each length
  chains_sheet.png  24 kept and 24 rejected links: A first, A last, B first, B last

Run from the repo root:
  uv run stages/00-set-the-table/data/p13_chains.py
"""
import argparse
import collections
import random
import time
from pathlib import Path

import numpy as np
import pyarrow as pa

from common import Checks, Paths, atomic_write_json, banner, normalise_instruction
from reason_io import FrameStore, episode_table, reason_dir, write_table

MAX_CHANGE = 0.035
MAX_CHANGE_SESSION = 0.10   # looser: the session order already says the episodes are neighbours
MAX_LEN = 4
DARK = 60          # brightness under which a pixel counts as the black arm
STEP = 25          # brightness change that counts as a change
SEED = 0


def gray64(im: np.ndarray) -> np.ndarray:
    from PIL import Image, ImageFilter
    g = Image.fromarray(im).convert("L").filter(ImageFilter.GaussianBlur(2)).resize((64, 64), Image.BILINEAR)
    g = np.asarray(g, np.float32)
    return g - np.median(g) + 128          # match the exposure


def grow(mask: np.ndarray, n: int) -> np.ndarray:
    m = mask.copy()
    for _ in range(n):
        p = np.pad(m, 1)
        m = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return m


def change(a: np.ndarray, b: np.ndarray) -> float:
    """Share of non-arm cells that changed between two frames (see the module notes)."""
    ga, gb = gray64(a), gray64(b)
    keep = ~grow((ga < DARK) | (gb < DARK), 2)
    return float(((np.abs(ga - gb) > STEP) & keep).sum() / max(1, keep.sum()))


def draw_sheet(fs: FrameStore, links, out, n=24, seed=SEED):
    from PIL import Image, ImageDraw
    rng = random.Random(seed)
    kept = [x for x in links if x["linked"]]
    rej = [x for x in links if not x["linked"]]
    pick = rng.sample(kept, min(n, len(kept))) + rng.sample(rej, min(n, len(rej)))
    W, cap = 128, 26
    sheet = Image.new("RGB", (2 * (4 * W + 6), ((len(pick) + 1) // 2) * (W + cap)), "white")
    d = ImageDraw.Draw(sheet)
    for i, x in enumerate(pick):
        X, Y = (i % 2) * (4 * W + 6), (i // 2) * (W + cap)
        la, lb = len(fs.rows(x["a"])), len(fs.rows(x["b"]))
        for k, (ep, j) in enumerate([(x["a"], 0), (x["a"], la - 1), (x["b"], 0), (x["b"], lb - 1)]):
            sheet.paste(Image.fromarray(fs.image(ep, j)).resize((W, W)), (X + k * W, Y))
        d.text((X + 2, Y + W + 1), f"{'LINK' if x['linked'] else 'no'} {x['change']:.3f} A: {x['a_instruction'][:46]}", fill="black")
        d.text((X + 2, Y + W + 13), f"B: {x['b_instruction'][:60]}", fill="black")
    sheet.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-change", type=float, default=MAX_CHANGE)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--splits", default="train,val", help="splits to label")
    ap.add_argument("--sessions", type=Path, default=None,
                    help="P14 sessions.parquet (default derived/sessions/sessions.parquet if present)")
    ap.add_argument("--ecot-order", action="store_true", help="ignore the sessions table: old consecutive-id rule")
    ap.add_argument("--max-change-session", type=float, default=MAX_CHANGE_SESSION,
                    help="with sessions: image change above which a link counts as a scene reset")
    ap.add_argument("--loose", action="store_true", help="with sessions: also join arm_jump links")
    args = ap.parse_args()
    paths = Paths()
    banner("P13 chains", paths)
    checks = Checks("p13_chains", paths)
    t0 = time.time()
    splits = set(args.splits.split(","))
    et = [r for r in episode_table(paths) if r["split"] in splits and r["src"] == "bridge_teleop" and r["has_instruction"]]
    by_key = {}
    for r in et:
        rel, eid = r["ecot_key"].rsplit("#", 1)
        by_key[(rel, int(eid))] = r
    fs = FrameStore(paths)
    cand, info = [], {}
    stable = args.sessions or (paths.root / "derived" / "sessions" / "sessions.parquet")
    use_sessions = stable.exists() and not args.ecot_order
    if use_sessions:
        # True recording order from P14: A is followed by B when B is the next trajectory of A's
        # session. The arm class decides; the image test only catches a scene reset by hand.
        import pyarrow.parquet as pq
        srows = pq.read_table(stable).to_pylist()
        by_ecot = {r["ecot_key"]: r for r in srows if r["ecot_key"]}
        by_order = {(r["session_id"], r["order"]): r for r in srows}
        in_store = {r["ecot_key"]: r for r in et}
        for a in et:
            sa = by_ecot.get(a["ecot_key"])
            sb = sa and by_order.get((sa["session_id"], sa["order"] + 1))
            b = sb and in_store.get(sb["ecot_key"])
            if b and a["split"] == b["split"] and normalise_instruction(a["instruction"]) != normalise_instruction(b["instruction"]):
                cand.append((a, b))
                info[(a["episode_index"], b["episode_index"])] = dict(
                    kind=sa["link_next"], gap_s=sa["gap_s"], arm_dist_m=sa["arm_dist_m"], arm_rot_rad=sa["arm_rot_rad"])
    else:
        for (rel, eid), a in by_key.items():
            b = by_key.get((rel, eid + 1))
            if b and a["split"] == b["split"] and normalise_instruction(a["instruction"]) != normalise_instruction(b["instruction"]):
                cand.append((a, b))
    # Read the frames in chunk order: A's last frame and B's first frame.
    need = sorted({(a["episode_index"], -1) for a, _ in cand} | {(b["episode_index"], 0) for _, b in cand})
    img = {}
    for ep, j in need:
        rows = fs.rows(ep)
        img[(ep, j)] = fs.image(ep, (len(rows) - 1) if j < 0 else 0)
    links = []
    for a, b in cand:
        c = change(img[(a["episode_index"], -1)], img[(b["episode_index"], 0)])
        x = info.get((a["episode_index"], b["episode_index"]), {})
        if use_sessions:
            ok = (x["kind"] == "continuous" or (args.loose and x["kind"] == "arm_jump")) and c <= args.max_change_session
        else:
            ok = c <= args.max_change
        links.append(dict(a=a["episode_index"], b=b["episode_index"], a_key=a["ecot_key"], b_key=b["ecot_key"],
                          a_instruction=a["instruction"], b_instruction=b["instruction"], split=a["split"],
                          kind=x.get("kind", "ecot_order"), gap_s=x.get("gap_s"), arm_dist_m=x.get("arm_dist_m"),
                          change=round(c, 4), linked=bool(ok)))
    out = reason_dir(paths)
    write_table(links, out / "links.parquet")

    # Chains: follow the kept links; an episode has at most one link out and one link in.
    nxt = {x["a"]: x["b"] for x in links if x["linked"]}
    has_prev = set(nxt.values())
    chains, seen = [], set()
    for r in sorted(et, key=lambda r: r["episode_index"]):
        ep = r["episode_index"]
        if ep in has_prev or ep in seen:
            continue
        run = [ep]
        while run[-1] in nxt:
            run.append(nxt[run[-1]])
        seen.update(run)
        for s in range(0, len(run), args.max_len):
            chains.append(run[s:s + args.max_len])
    rows = [dict(chain_id=f"c{ch[0]:06d}", position=i, episode_index=ep, chain_len=len(ch))
            for ch in chains for i, ep in enumerate(ch)]
    write_table(rows, out / "chains.parquet", pa.schema([("chain_id", pa.string()), ("position", pa.int16()),
                                                         ("episode_index", pa.int64()), ("chain_len", pa.int16())]))
    lengths = collections.Counter(len(c) for c in chains)
    report = dict(order="sessions" if use_sessions else "ecot_ids",
                  kinds=dict(collections.Counter(x["kind"] for x in links)), episodes=len(et), candidate_links=len(cand), links=sum(x["linked"] for x in links),
                  link_share=round(sum(x["linked"] for x in links) / max(1, len(cand)), 4),
                  chains_by_length={str(k): lengths[k] for k in sorted(lengths)},
                  episodes_in_chains=sum(len(c) for c in chains if len(c) > 1), max_change=args.max_change,
                  change_quantiles=np.quantile([x["change"] for x in links], [0.1, 0.25, 0.5, 0.75, 0.9]).round(4).tolist()
                  if links else [], seconds=round(time.time() - t0))
    atomic_write_json(out / "chains.json", report)
    checks.check("every episode is in exactly one chain", len(rows) == len(et) == len({r["episode_index"] for r in rows}),
                 dict(rows=len(rows), episodes=len(et)))
    checks.info("chains", report)
    if links:
        draw_sheet(fs, links, out / "chains_sheet.png")
        checks.look("chains sheet", "derived/reason/chains_sheet.png: kept links should continue the scene")
    checks.finish(report)


if __name__ == "__main__":
    main()
