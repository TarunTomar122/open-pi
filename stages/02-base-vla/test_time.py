"""Test-time scaling for sim_server.py, off by default (V2.md, "Serving run v2"): N chunks from N noises in one batched flow after one pass of the
language model, as --best-of draws them, and one of them (or a mean) picked without a value expert. No weight changes and nothing is trained.

--tts-n N, --tts-pick:
  medoid    the chunk with the least mean distance to the other N - 1. It is one of the draws, never an average of two ways to do the task.
  cluster   the mean of the tightest half of the draws (the draw whose N/2 - 1 nearest others are nearest, with them); the gripper of each step by
            their majority, because a half-shut gripper is no action. Only draws that agree are averaged.
  coherent  the draw nearest to what the last chunk of this episode still had planned for these steps (Bidirectional Decoding's backward coherence,
            arXiv 2408.17355). The first call of an episode, or one with nothing left to compare, takes the medoid.
  jepa      a --jepa-bidir checkpoint: the draw whose own predicted future (rows that read it) is nearest to the future predicted without an action.
            Both are least-squares predictions, so the second is the mean of the first over the policy's own draws, E_a[z(a)] = z: this picks the most
            typical outcome, a medoid seen through V-JEPA 2. It knows no goal beyond the instruction, and nothing of success.
  mean      the mean of all the draws; the gripper as in cluster, even votes going to the medoid. Where the draws show two ways to do the task it goes
            between them, which cluster does not.

--tts-mirror 1 (mirrored, turned_back, halved): an SO-100/101 call is answered a second time for its mirror image, and the two answers are averaged.

A draw with an infinite or missing number is taken out before any of them looks; when no draw is whole the call stops (NothingWhole).
All of them look for agreement. They remove draws that differ from the rest by chance; where most draws make the same mistake they keep it.
"""
from __future__ import annotations

from contextlib import contextmanager

from types import SimpleNamespace

import torch

import so100_aug as SA
import vla as V

PICKS = ("medoid", "cluster", "coherent", "jepa", "mean")


class NothingWhole(RuntimeError):
    """Every draw of a call has an infinite or missing number: there is no chunk to send."""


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


def mirrored(raw):
    """The raw sample of a call (sim_server.raw_v2) as --so100-mirror shows it in training, or None where training leaves a sample alone: another robot, a
    text that names a side or a chess square, written reasoning. It is training's own code (so100_aug.Mirror, at probability 1), so the two cannot differ."""
    out = SA.Mirror(SimpleNamespace(get=lambda i, draw: raw), 1, 0, None).get(0, 0)
    return None if out is raw else out


def turned_back(x):
    """Chunks [..., numbers] in the model's units of the mirrored arm as the arm's own, or the other way round: shoulder_pan and wrist_roll change sign."""
    x = x.clone()
    x[..., SA.MIRROR] *= -1
    return x


def halved(plain, other, grippers):
    """The mean of the plain chunk and the mirrored call's, turned back [steps, numbers]; where one opens a gripper and the other shuts it, the plain one's."""
    both = torch.stack([plain, other])
    out = both.mean(0)
    for g in grippers:
        out[:, g] = Chooser.vote(both[:, :, g], plain[:, g])
    return out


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
        """(the chunk to send [steps, D], the draw it is or is centred on, each draw's score, higher is better). Only the draws
        without an infinite or missing number are looked at; the others' score is -1e6. NothingWhole when there is none."""
        whole = torch.isfinite(chunks.flatten(1)).all(1).nonzero()[:, 0]
        if not len(whole):
            raise NothingWhole(f"--tts-n {len(chunks)}: every draw has infinite or missing numbers, so there is no chunk to send")
        out, best, some = self.among(chunks, whole, seen, episode, step)
        score = some.new_full((len(chunks),), -1e6)
        score[whole] = some
        return out, int(whole[best]), score

    def among(self, given, whole, seen, episode, step):
        """pick() among the draws given[whole], all finite: the draw and the scores count in these."""
        chunks = given[whole]
        x = chunks.float()[:, :self.horizon, self.slots]
        d = distances(x)
        best, score = medoid(d)
        out = chunks[best]
        if self.how == "mean" or self.how == "cluster" and len(d) > 2:
            if self.how == "mean":
                rows = list(range(len(d)))
            else:
                rows, score = cluster(d)
                best = rows[0]
            out = chunks[rows].mean(0)
            for g in self.grippers:
                out[:, g] = self.vote(chunks[rows][:, :, g], chunks[best][:, g])
        elif self.how == "coherent":
            left = self.planned(episode, step)
            if left is not None:
                score = -distances(x[:, :len(left)], left[None].to(x))[:, 0]
                best = int(score.argmax())
                out = chunks[best]
            self.last.pop(str(episode), None)
            self.last[str(episode)] = (int(step), out[:self.horizon, self.slots].float().cpu())
            if len(self.last) > 64:
                self.last.pop(next(iter(self.last)))
        elif self.how == "jepa":
            every = chunks[:1].repeat(len(given), 1, 1)          # the context has a row a draw: a whole draw stands in for the broken ones
            every[whole] = chunks
            own, mean = (z[whole].float() for z in futures(self.vla, every, seen["ctx"], seen["b"]))
            score = torch.nan_to_num(-(own - mean).pow(2).flatten(1).mean(1), nan=-1e6)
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
