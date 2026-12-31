"""--diag-breakdown 1 (off by default; V2.md, section 5s): the action expert's flow error in parts, on the steps that write a log line and in validation. Numbers for
the log alone: they are read off the velocity that the loss has made already, without a gradient, a forward pass or a random number, so the training is the same to the last bit.

  position, rotation   the hand's x, y, z and its roll, pitch, yaw (slots 0-2 and 3-5 of an arm), of the robots that act in poses
  joints               the arm slots of the robots that act in joint angles (SO-100 and SO-101: slots 0-4, since 5 is empty; YAM, FineART, Galaxea: 0-5).
                       Their slots 0-2 are no position, so they never count as one
  gripper              slot 6, and 13 on a two-arm robot
  moving, still        the arm slots of every arm whose recorded chunk moves somewhere by MOVES or more, and of the others. Each arm of a two-arm robot
                       counts for itself; two_arm_moving and two_arm_still are those arms alone. moving_share: the share of moving arms
A policy that only holds still gets `still` down while `moving` stays up.

Each part is a mean over the robot's own numbers of that part, then over the valid steps, weighted as the flow loss weighs them, so for one arm in poses flow = (3 position
+ 3 rotation + gripper) / 7. In training it is the last step's batch over all GPUs, with all its noise draws; in validation the whole set, with its fixed draws."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

import vla as V

V06 = str(Path(__file__).resolve().parent.parent / "06-v2-data")
ARM, GRIPPER, SIDES = 6, 6, 2          # the shared layout: six arm numbers and a gripper, the left arm first
# The model's units, 1 being a large move of that robot (V2.md, OPI_V2_ACTION_SCALE): no movement is 0 there, for steps and for targets relative to the state.
MOVES = 0.1
NAMES = ("position", "rotation", "joints", "gripper", "moving", "still", "two_arm_moving", "two_arm_still")


def add_arguments(ap):
    ap.add_argument("--diag-breakdown", type=int, default=0, choices=[0, 1],
                    help="1: log the flow error by position, rotation, joints and gripper, and for the arms that move and those that stand still, on the steps with a log "
                         "line and in validation (flow_parts.py). The training does not change; 0 (default): not logged")


def settle_arguments(a, error):
    if a.diag_breakdown and (a.stage != "2b" or a.recipe != "v2" or a.action_scale != "symmetric"):
        error("--diag-breakdown belongs to stage 2b with --recipe v2 and actions scaled around no movement (OPI_V2_ACTION_SCALE=symmetric)")


def in_joints(source: str, tag: str = "") -> bool:
    """Whether this source's arm numbers are joint angles, by its entry in sources.py; a source without one (Bridge's own loader, practice) goes by its robot tag."""
    sys.path.insert(0, V06) if V06 not in sys.path else None
    from convert import ROTATIONS
    from sources import SOURCES, SPLIT_TAGS, TAGS
    joints = lambda s: s.action == "joint_abs" and s.embodiment not in ROTATIONS          # those with rotations are poses that are stored as absolute targets
    s = SOURCES.get(source.split("+")[0])
    if s is not None:
        return joints(s)
    return tag in ("so100", "so101") or any(tag in (TAGS.get(n), SPLIT_TAGS.get(n)) for n, x in SOURCES.items() if joints(x))



class FlowParts:
    """The sums of the parts. vla.flow_terms hands add() every velocity while `on`; take() gives the sums and starts again."""

    def __init__(self, vla):
        self.on, self.sums, self.known = False, None, {}
        vla.flow_parts = self

    def joints(self, b):
        """[B] on the CPU: in_joints of each sample."""
        tags = b.get("embodiment") or [""] * len(b["actions"])
        keys = list(zip(b.get("source") or tags, tags))
        for k in set(keys) - self.known.keys():
            self.known[k] = in_joints(*k)
        return torch.tensor([self.known[k] for k in keys])

    @torch.no_grad()
    def add(self, v, target, b, draws=1):
        """v, target [B, draws * chunk, D]: the velocity of the flow loss and what it should have been."""
        true, steps = b["actions"].float(), b["action_mask"].float()
        B, C, D = true.shape
        err = (v.detach().float() - target.float()) ** 2
        if draws > 1:
            err = err.unflatten(1, (draws, C)).mean(1)
        own = b.get("action_dim_mask")
        own = true.new_ones(B, D) if own is None else own.to(true)
        slot = torch.arange(D, device=true.device)
        at, side = slot % V.ACT_DIM, slot // V.ACT_DIM
        joints = V.up(self.joints(b).to(true.dtype), true.device)[:, None]
        arms = [own * ((side == s) & (at < ARM)) for s in range(SIDES)]          # the padding behind the second arm is in no part
        arm = sum(arms)
        used = steps.sum(1)
        size = (true.abs() * steps[..., None]).amax(1)                              # [B, D] the largest movement of each number in the valid steps
        moves = [((size * m).amax(1) >= MOVES).to(true) for m in arms]
        two = (arms[1].sum(1) > 0).to(true)

        def part(of, rows=1.0):
            """[the error over the numbers `of` [B, D], the steps that count], both summed over the samples (rows: a weight for each)."""
            n = of.sum(1)
            count = used * (n > 0) * rows
            mean = ((err * of[:, None]).sum(-1) * steps).sum(1) / n.clamp(min=1)
            return torch.stack([(mean * (n > 0) * rows).sum(), count.sum()])
        each = lambda want, rows=1.0: sum(part(m, (go if want else 1 - go) * rows) for m, go in zip(arms, moves))
        got = torch.stack([part(arm * (at < 3) * (1 - joints)), part(arm * (at >= 3) * (1 - joints)), part(arm * joints),
                           part(own * ((at == GRIPPER) & (side < SIDES))), each(True), each(False), each(True, two), each(False, two)])
        self.sums = got if self.sums is None else self.sums + got

    def take(self) -> list[float]:
        """The sums as 2 x len(NAMES) numbers, zeros where nothing was added."""
        out, self.sums = [0.0] * (2 * len(NAMES)) if self.sums is None else self.sums.flatten().tolist(), None
        return out


def means(sums) -> dict:
    """take()'s numbers, or their sum over the GPUs, as the log has them; a part that no sample had is left out."""
    err, n = dict(zip(NAMES, sums[::2])), dict(zip(NAMES, sums[1::2]))
    out = {k: round(err[k] / n[k], 5) for k in NAMES if n[k]}
    if n["moving"] + n["still"]:
        out["moving_share"] = round(n["moving"] / (n["moving"] + n["still"]), 4)
    return out


def line(parts) -> str:
    return "flow by part: " + " | ".join(f"{k} {v:.4f}" for k, v in parts.items())
