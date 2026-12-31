"""Test-time scaling for sim_server.py, off by default (V2.md, "Serving run v2"): N chunks from N noises in one batched flow after one pass of the
language model, as --best-of draws them, and one of them picked without a value expert. No weight changes and nothing is trained.

--tts-n N, --tts-pick:
  medoid    the chunk with the least mean distance to the other N - 1. It is one of the draws, never an average of two ways to do the task.
  cluster   the mean of the tightest half of the draws (the draw whose N/2 - 1 nearest others are nearest, with them); the gripper of each step by
            their majority, because a half-shut gripper is no action. Only draws that agree are averaged.
  coherent  the draw nearest to what the last chunk of this episode still had planned for these steps (Bidirectional Decoding's backward coherence,
            arXiv 2408.17355). The first call of an episode, or one with nothing left to compare, takes the medoid.
  jepa      a --jepa-bidir checkpoint: the draw whose own predicted future (rows that read it) is nearest to the future predicted without an action.
            Both are least-squares predictions, so the second is the mean of the first over the policy's own draws, E_a[z(a)] = z: this picks the most
            typical outcome, a medoid seen through V-JEPA 2. It knows no goal beyond the instruction, and nothing of success.

All four look for agreement. They remove draws that differ from the rest by chance; where most draws make the same mistake they keep it.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

import vla as V

PICKS = ("medoid", "cluster", "coherent", "jepa")


def distances(x, y=None):
    """[N, M] the distance of chunks x [N, steps, numbers] and y [M, steps, numbers]: per step the L2 norm over the numbers (the model's units; the gripper
    is 0 ... 1), averaged over the steps, so one far step does not outweigh the rest."""
    x, y = x.float(), (x if y is None else y).float()
    return (x[:, None] - y[None]).pow(2).sum(-1).sqrt().mean(-1)


def medoid(d):
    """(the row with the least mean distance to the others, minus that mean for every row). d [N, N]."""
    cost = d.sum(1) / max(1, len(d) - 1)
    return int(cost.argmin()), -cost


def cluster(d):
    """(the rows of the tightest half, its centre first, minus every row's mean distance to its nearest ones)."""
    k = max(2, (len(d) + 1) // 2)
    near = d.topk(k, dim=1, largest=False)                      # a row is nearest to itself
    cost = near.values.sum(1) / (k - 1)
    c = int(cost.argmin())
    rows = near.indices[c].tolist()
    return [c, *(r for r in rows if r != c)][:k], -cost


def hide_rows(vla):
    """--jepa-hide-serve 1: from here on the actions of this model do not read the rows that predict the future, as in the closed samples of training
    (1 - jepa_future.OPEN of them). Put in front of the plain step, so a compiled one holds it too."""
    plain = vla.action_velocity
    vla.action_velocity = lambda ctx, x, tau, b: plain(ctx, x, tau, dict(b, jepa_open=torch.zeros(len(b["act_pos"]), dtype=torch.bool, device=x.device)))


@contextmanager
def watched(vla):
    """The context and the batch, one row a draw, that the flow's steps read: seen["ctx"], seen["b"]. The steps themselves are unchanged."""
    seen, plain = {}, vla.action_velocity

    def velocity(ctx, x, tau, b):
        seen.update(ctx=ctx, b=b)
        return plain(ctx, x, tau, b)
    own = "action_velocity" in vars(vla)                # the compiled flow stands there already
    vla.action_velocity = velocity
    try:
        yield seen
    finally:
        if own:
            vla.action_velocity = plain
        else:
            del vla.action_velocity


def futures(vla, chunks, ctx, b):
    """(z(a) [N, frames, tokens, dim] the predicted change when the rows read each finished chunk, z [the same shape] when they read none). Two passes of
    the expert, as jepa_future.validate makes them: the chunks are given at the least noise time that training draws."""
    n = len(chunks)
    tau = chunks.new_full((n,), V.S1.TAU_MIN)
    flag = lambda v: torch.full((n,), v, dtype=torch.bool, device=chunks.device)
    return tuple(vla.jepa.predict(vla.jepa_pass(ctx, chunks, tau, dict(b, jepa_bidir=flag(two)))[1]) for two in (True, False))


class Chooser:
    """--tts-pick for one server. pick() is called once a call with all the draws of that call."""

    def __init__(self, vla, n, how, slots, grippers, horizon):
        self.vla, self.n, self.how, self.horizon = vla, int(n), how, int(horizon)
        self.slots, self.grippers = list(slots), list(grippers)       # the numbers this robot has; the grippers among them
        self.last = {}                                                # coherent: {episode: (step, the chunk sent)}, the newest 64

    def pick(self, chunks, seen, episode="", step=0):
        """(the chunk to send [steps, D], the draw it is or is centred on, each draw's score, higher is better)."""
        x = torch.nan_to_num(chunks.float())[:, :self.horizon, self.slots]
        d = distances(x)
        if not torch.isfinite(chunks).all():                 # a draw with a missing number is never the one that is sent, if another is whole
            bad = ~torch.isfinite(chunks.flatten(1)).all(1)
            d = d + 1e6 * (bad[:, None] | bad[None]).float() * (1 - torch.eye(len(d), device=d.device))
        best, score = medoid(d)
        out = chunks[best]
        if self.how == "cluster" and len(d) > 2:
            rows, score = cluster(d)
            best, out = rows[0], chunks[rows].mean(0)
            for g in self.grippers:
                out[:, g] = self.vote(chunks[rows][:, :, g], chunks[best][:, g])
        elif self.how == "coherent":
            left = self.planned(episode, step)
            if left is not None:
                score = -distances(x[:, :len(left)], left[None].to(x))[:, 0] - 1e6 * (~torch.isfinite(chunks.flatten(1)).all(1)).float()
                best = int(score.argmax())
                out = chunks[best]
            self.last.pop(str(episode), None)
            self.last[str(episode)] = (int(step), out[:self.horizon, self.slots].float().cpu())
            if len(self.last) > 64:
                self.last.pop(next(iter(self.last)))
        elif self.how == "jepa":
            own, mean = futures(self.vla, chunks, seen["ctx"], seen["b"])
            score = -(own.float() - mean.float()).pow(2).flatten(1).mean(1)
            score = torch.nan_to_num(score, nan=-1e6) - 1e6 * (~torch.isfinite(chunks.flatten(1)).all(1)).float()
            best = int(score.argmax())
            out = chunks[best]
        return out, best, score

    @staticmethod
    def vote(g, centre):
        """[steps] the gripper of each step: open or shut by the majority of g [K, steps], the centre's own where they are even; the mean of those that agree."""
        up = g > 0.5
        n = up.sum(0)
        side = torch.where(2 * n == len(g), centre > 0.5, 2 * n > len(g))
        w = (up == side).float()
        return (g * w).sum(0) / w.sum(0).clamp(min=1)

    def planned(self, episode, step):
        """What the last chunk sent in this episode had for the steps from now on, or None."""
        at, chunk = self.last.get(str(episode), (int(step), ()))
        done = int(step) - at
        return chunk[done:] if 0 < done < len(chunk) else None
