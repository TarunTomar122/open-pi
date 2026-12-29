"""Tests of stage5.py's direct-mode tail rule on made-up episodes (no simulator, no GPU). From the repo root:
  <training python> stages/02-base-vla/test_stage5_tail.py"""
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage5 as S5  # noqa: E402

D = S5.D
STACK, SPOON = "widowx_stack_cube", "widowx_spoon_on_towel"


def state_of(task, i=0):
    """A practice state of the task (not near any standard one)."""
    return D.draw(task, i + 1, "practice", [D.test_states(task)])[i].tolist()


def episode(folder, task, layout, n=60, win=20, knocked=None, guided=False, yaw=None):
    """A made-up direct win: the task holds from step `win` on; knocked: a step after which it is lost again."""
    success = np.zeros(n + 1, bool)
    success[win:] = True
    if knocked is not None:
        success[knocked:] = False
    jpegs = []
    for k in range(n + 1):
        b = io.BytesIO()
        Image.fromarray(np.full((256, 256, 3), (k * 4 % 256, 40, 90), np.uint8)).save(b, format="JPEG", quality=90)
        jpegs.append(b.getvalue())
    st = state_of(task, layout - 100000)
    if yaw is not None:
        st[4] = yaw
        if D.near(np.asarray(st)[None], D.test_states(task), task).any():
            st[0] += 0.03                                  # keep it away from a standard state
    meta = dict(task=task, instruction="x", policy="2b", layout=layout, seed=0, direct=True, split="practice",
                state=st, background="simpler standard", success=bool(success[-1]), sim_data=True,
                **({"guided": True} if guided else {}))
    f = Path(folder) / "2b" / task / f"{layout}-0.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, jpeg=np.frombuffer(b"".join(jpegs), np.uint8), jpeg_size=np.array([len(j) for j in jpegs], np.int32),
             state=np.zeros((n + 1, 7), np.float32), command=np.c_[np.zeros((n, 6)), np.ones(n)].astype(np.float32),
             actor=np.zeros(n, np.uint8), success=success, meta=np.array(json.dumps(meta)))
    return meta, success


def main():
    act = np.zeros(60, np.uint8)
    # segment: the cut by default, the whole tail with keep_tail, only for the named tasks
    m, ok = episode(tempfile.mkdtemp(), STACK, 100000)
    assert S5.segment(m, ok, act) == ("auto", 0, 20 + S5.AFTER)
    assert S5.segment(m, ok, act, (STACK,)) == ("auto", 0, 60)
    ms, oks = episode(tempfile.mkdtemp(), SPOON, 100001)
    assert S5.segment(ms, oks, act, (STACK,)) == ("auto", 0, 20 + S5.AFTER)
    # a stack knocked over before the end is no win, with or without the tail
    mk, okk = episode(tempfile.mkdtemp(), STACK, 100002, knocked=45)
    assert S5.segment(mk, okk, act, (STACK,))[0] == "failed"
    # a guided win keeps its kind
    mg, okg = episode(tempfile.mkdtemp(), SPOON, 100003, guided=True)
    assert S5.segment(mg, okg, act)[0] == "guided"
    # pack: steps and the recorded rule
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        episode(t / "raw", STACK, 100004)
        episode(t / "raw", SPOON, 100005)
        episode(t / "raw", STACK, 100006, knocked=50)
        a = S5.pack(t / "raw", t / "cut", 1)
        b = S5.pack(t / "raw", t / "tail", 1, (STACK,))
        assert a["keep_tail"] == [] and b["keep_tail"] == [STACK], (a, b)
        assert a["kept"] == b["kept"] == 2 and a["outcomes"].get("failed") == 1, a
        assert a["steps"] == 2 * (20 + S5.AFTER) and b["steps"] == 60 + 20 + S5.AFTER, (a["steps"], b["steps"])
        eps = json.loads((t / "tail" / "episodes.json").read_text())
        assert {e["task"]: e["steps"] for e in eps} == {STACK: 60, SPOON: 25}, eps
    # the eggplant's hard starts (yaw under +15 degrees) form their own draw pool
    EGG = "widowx_put_eggplant_in_basket"
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for i, y in enumerate([0.7, 0.7, 0.7, 0.7, -0.6]):
            episode(t / "raw", EGG, 100010 + i, yaw=y)
        S5.pack(t / "raw", t / "root" / "practice-01", 1)
        eps = json.loads((t / "root" / "practice-01" / "episodes.json").read_text())
        assert sorted(round(e["yaw"], 1) for e in eps) == [-0.6, 0.7, 0.7, 0.7, 0.7], eps

        class Norm:
            action = state7 = staticmethod(lambda x: np.asarray(x, np.float32))
        f = S5.PracticeFrames(t / "root", Norm)
        w = f.weights(False)
        hard = np.array([e["yaw"] < S5.EGG_EASY for e in f.episodes])[f.of]
        # one hard win against four easy ones: in one pool it gets 1/5 of the draws; as a pool of its own (shares grow with the
        # square root of a pool's steps) sqrt(1)/(sqrt(1)+sqrt(4)) = 1/3
        assert abs(w[hard].sum() - 1 / 3) < 0.02, w[hard].sum()
    print("PASS tail rule: cut by default, whole tail only for --keep-tail tasks, knocked stacks never kept, pack records the rule")


if __name__ == "__main__":
    main()
