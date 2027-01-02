"""The Tier-1 sets: which episodes each one packs, with which instruction, and how its rows convert
(README, "Tier-1 sets" and "Rules for sets not converted yet"). pack_v2.py calls list_units and
pack_episode here for every source of kind tier1_v2, tier1_v3 or roboarena.

  molmoact_household, molmoact_tabletop   every episode; the operator's task merged by a small
                                          synonym map (M2) first, Ai2's per-episode annotation second
                                          when it is a usable sentence of at most 30 words; the
                                          measured pose's change as the action, wrapped (M1)
  fmb                                     only the multi-stage clips (F1: the clips labelled "Insert
                                          the X object." are insert-only and left out), relabelled
                                          "pick up the X object and insert it into the board" (F2;
                                          no object name, no episode)
  hydra                                   every episode
  armnetbench, armnetbench_fail           the wins (success_class successful) and the failures
                                          (failure); "suboptimal" (task done badly, 52) in neither
  roboarena_fail                          roboarena.py (binary_success 0, metadata stripped on arrival)
  so101_sim                               every episode: our own simulated demonstrations, successes only

Only numpy and pyarrow at import; PyAV and Pillow inside the packing worker, as pack_v2.py.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
import convert  # noqa: E402
from common import normalise_instruction  # noqa: E402
from lerobot_io import LeRobotSet, column  # noqa: E402
from sources import label_problem  # noqa: E402

ANNOTATION_MAX_WORDS = 30

# ---------- M2: MolmoAct's duplicate instructions ----------
# Whole strings (after normalise_instruction) and verbs only, never objects. Every merge is printed
# once when a plan is made (merge_log), so the map can be read against what it did.
SAME_TASK = {
    "close door": "close the door",
    "flush an the toilet": "flush the toilet",
    "cover the lid of food container": "cover the lid of the food container",
    "turn_on_the_stove_on_the_bottom_left": "turn on the stove on the bottom left",
    "unload a mug from dishwasher": "unload a mug from the dishwasher",
    "remove a mug cup out of the dishwasher": "unload a mug from the dishwasher",
}
SAME_VERB = {"shut": "close"}
# Spelling slips that would split one task in two; the same text on wins and failures (ArmnetBench).
TYPOS = {"palce": "place", "colouful": "colourful"}


def merge_task(text: str, log: dict | None = None) -> str:
    """M2: one string per task. text: a raw instruction; returns it normalised and merged."""
    t = normalise_instruction(text)
    out = SAME_TASK.get(t, t)
    words = out.split()
    if words and words[0] in SAME_VERB:
        out = " ".join([SAME_VERB[words[0]]] + words[1:])
    out = fix_typos(out)
    if log is not None and out != t:
        log[t] = out
    return out


def fix_typos(text: str) -> str:
    return " ".join(TYPOS.get(w, w) for w in text.split())


def annotation_ok(text: str, primary: str) -> str:
    """Ai2's per-episode annotation as a second phrasing, or "" when it is not a usable sentence, longer
    than ANNOTATION_MAX_WORDS (a step-by-step script the task field would cut short) or the same text."""
    t = normalise_instruction(text or "")
    if not t or t == primary or label_problem(t) or len(t.split()) > ANNOTATION_MAX_WORDS:
        return ""
    return t


def read_annotations(root: Path) -> dict[int, str]:
    p = Path(root) / "meta" / "tasks_annotated.parquet"
    if not p.exists():
        return {}
    t = pq.read_table(p)
    return {int(e): str(x) for e, x in zip(t["episode_index"].to_pylist(), t["task"].to_pylist()) if x}


# ---------- F1, F2: FMB ----------
FMB_PICK = re.compile(r"^pick up the (.+?) object$")
FMB_INSERT = re.compile(r"^insert the (.+?) object$")


def fmb_clip(text: str) -> tuple[str, str]:
    """(kind, instruction) of an FMB clip from its own label (F1): kind "insert" for an insert-only clip
    (left out), "multi" for a multi-stage clip with its F2 instruction, "unnamed" for a multi-stage clip
    with no object name (left out), "other" for a label we do not know (left out)."""
    t = normalise_instruction(text)
    if FMB_INSERT.match(t):
        return "insert", ""
    m = FMB_PICK.match(t)
    if m:
        name = m.group(1).strip()
        if not name or name in ("the", "an", "a"):
            return "unnamed", ""
        return "multi", f"pick up the {name} object and insert it into the board"
    return "other", ""


# ---------- listing ----------
def list_units(src, raw: Path, max_episodes: int | None) -> tuple[list[dict], dict]:
    """(units, report) for one Tier-1 source: every episode to pack with its instruction(s), success
    flag and extra episode columns, and what was left out and why."""
    if src.kind == "roboarena":
        import roboarena
        return roboarena.list_units(src, raw, max_episodes)
    root = raw / (src.raw_from or src.name)
    cam = src.camera
    ds = LeRobotSet(root, cameras=(cam,) if src.kind == "tier1_v3" else ())
    step = src.step
    if abs(ds.fps / step - 5.0) > 1e-6:
        raise SystemExit(f"{src.name}: {ds.fps} fps with step {step} is not the 5 Hz grid")
    eps = [e for e in ds.episodes if ds.available(e["episode_index"], cam)]
    missing = len(ds.episodes) - len(eps)
    units, report, merges = [], dict(listed=len(ds.episodes), no_video=missing, left_out={}), {}

    def leave(why):
        report["left_out"][why] = report["left_out"].get(why, 0) + 1

    extra_cols = {}
    if src.name.startswith("armnetbench"):
        extra_cols = armnet_outcomes(root)
    notes = read_annotations(root) if src.name.startswith("molmoact") else {}
    lengths = {"insert": [], "multi": []}
    for e in eps:
        ep = e["episode_index"]
        raw_text = e["tasks"][0] if e["tasks"] else ""
        extra, success = {}, True
        if src.name.startswith("molmoact"):
            primary = merge_task(raw_text, merges)
            texts = [primary] + [x for x in [annotation_ok(notes.get(ep, ""), primary)] if x]
        elif src.name == "fmb":
            kind, text = fmb_clip(raw_text)
            if kind in lengths:
                lengths[kind].append(e["length"] / ds.fps)
            if kind != "multi":
                leave(f"fmb_{kind}")
                continue
            texts = [text]
        elif src.name in ("hydra", "so101_sim"):
            texts = [merge_task(raw_text, merges)]
        elif src.name.startswith("armnetbench"):
            o = extra_cols.get(ep)
            if o is None:
                leave("no_outcome")
                continue
            want = "successful" if src.role == "bc" else "failure"
            if o["success_class"] != want:
                leave(f"armnet_{o['success_class']}")
                continue
            success = src.role == "bc"
            extra = dict(policy_type=o["policy_type"], success_class=o["success_class"])
            texts = [merge_task(raw_text, merges)]
        else:
            raise SystemExit(f"{src.name}: no Tier-1 rules")
        texts = [t for t in texts if t]
        if not texts:
            leave("no_instruction")
            continue
        units.append(dict(set="", root=str(root), robot=src.embodiment if src.embodiment != "so100" else "so101",
                          camera=cam, src_episode=ep, length=e["length"], fps=ds.fps, step=step,
                          instructions=texts, success=success, extra=extra))
        if max_episodes and len(units) >= max_episodes:
            break
    report["merges"] = merges
    if src.name == "fmb":
        report["clip_seconds"] = {k: dict(n=len(v), median=round(float(np.median(v)), 2) if v else None,
                                          p05=round(float(np.percentile(v, 5)), 2) if v else None,
                                          p95=round(float(np.percentile(v, 95)), 2) if v else None)
                                  for k, v in lengths.items()}
        # F1: the length only confirms the label. Clips whose length argues against their label:
        report["insert_over_8s"] = int(sum(x > 8 for x in lengths["insert"]))
        report["multi_under_6s"] = int(sum(x < 6 for x in lengths["multi"]))
    return units, report


def armnet_outcomes(root: Path) -> dict[int, dict]:
    """{episode: success_class, policy_type} from ArmnetBench's per-episode table."""
    import pyarrow as pa
    files = sorted((Path(root) / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    t = pa.concat_tables([pq.read_table(f, columns=["episode_index", "success_class", "policy_type"]) for f in files])
    return {int(e): dict(success_class=str(c), policy_type=str(p or ""))
            for e, c, p in zip(t["episode_index"].to_pylist(), t["success_class"].to_pylist(), t["policy_type"].to_pylist())}


# ---------- packing (in a worker process) ----------
def convert_episode(src, u) -> tuple[np.ndarray, np.ndarray]:
    ds = LeRobotSet(u["root"], cameras=(u["camera"],) if src.kind == "tier1_v3" else ())
    ep, step = u["src_episode"], u["step"]
    if src.name.startswith("molmoact"):
        t = ds.table(ep, ["observation.state", "action.del_ee_action"])
        return convert.molmoact(column(t, "observation.state"), column(t, "action.del_ee_action"), step)
    t = ds.table(ep, ["observation.state", "action"])
    S, A = column(t, "observation.state"), column(t, "action")
    if src.name == "fmb":
        return convert.fmb(S, A, step)
    if src.name == "hydra":
        return convert.hydra(S, A, step)
    if src.name.startswith("armnetbench") or src.name == "so101_sim":
        return convert.so100(S, A, step)
    raise ValueError(src.name)


def pack_episode(src, u) -> dict:
    """pack_v2.pack_episode for a Tier-1 source: the converted rows and the JPEG grid frames."""
    from lerobot_io import decode_range
    from pack_v2 import encode_frames
    from sources import IMAGE_SIZE
    if src.kind == "roboarena":
        import roboarena
        return roboarena.pack_episode(src, u)
    L, step = u["length"], u["step"]
    try:
        state, action = convert_episode(src, u)
        ds = LeRobotSet(u["root"], cameras=(u["camera"],) if src.kind == "tier1_v3" else ())
        path, t0 = ds.video(u["src_episode"], u["camera"])
        frames = convert.grid(L, step)
        try:
            imgs = decode_range(path, t0, L, ds.fps, IMAGE_SIZE, keep=frames)
            short = 0
        except ValueError:
            imgs = decode_range(path, t0, L, ds.fps, IMAGE_SIZE, keep=frames[:-1])
            imgs.append(imgs[-1])
            short = 1
    except Exception as e:
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = encode_frames(imgs)
    return dict(episode=u["episode"], frames=frames, state=state, action=action, jpegs=jpegs, std=std, short=short)
