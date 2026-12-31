"""Forward only for the rows that no loss trains the LM on (train.py --lm-nograd-split 1; V2.md, section 6h).

About one robot row in five gives the LM, SigLIP 2, the projector and the LM's own inputs a gradient of exactly zero: value-only rows and demonstrations
under a wrong instruction. They have no FAST token, no written text, no ViT-head target and no future frame, and the experts read the LM's keys and values
behind a stop-gradient (v2.Trainer.robot_loss). Without the flag the LM and SigLIP still keep, recompute and differentiate them. With it they run forward alone:

  LM       inside each layer's one call the rows with a loss run first, as ever, then the quiet ones without a graph (fast_lm.Quiet)
  SigLIP   the quiet rows' pictures go into the call without a graph that the past frames have already (image_tokens)
  prices   --balance-ranks and --sort-buckets count such a row at what is left of its cost (Costs), or the GPUs would no longer finish together

The same function and the same gradient in every weight. Not bit for bit: other rows share a matrix product, which rounds in another way.

Which rows are quiet is read from the batch's own targets (with_loss), never from where a row came from. A new loss that reaches the LM or SigLIP has to be
added there: tests/test_lm_nograd_split.py compares every gradient, and fails without it.

Several GPUs (FSDP2). A GPU whose rows are all quiet keeps the two shortest in the graph, where their loss counts zero: every layer then has a backward pass, and sends
its gradient, on every GPU. SigLIP is called twice on every GPU, a GPU without any quiet or past picture taking one whose features count nothing.

It stands here and not in v2.py because the mix cache's name holds that file's contents (mix_cache.CODE), and the mix is the same with and without it:
install() puts image_tokens in the place of v2.image_tokens for the batches that carry a Split or --fuse-text-lm's rows (text_in.py); every other batch takes v2's.
"""
from __future__ import annotations

import numpy as np
import torch

import fast_lm as FL
import jepa_future as JF
import v2 as W
import vla as V

LEAST = 2                # rows in the graph, whatever they train: one alone would be compiled apart (torch.compile fixes a size of 1)


def with_loss(b, vit, ask=None):
    """[B], on the CPU: the rows of a robot batch from which some loss reaches the LM, SigLIP 2 or the parts before them. Those losses are: the FAST tokens and the written
    text (any <name>_tgt), the ViT action head's (vit: whether this step has it) on the steps of action_mask, and --jepa-lm-queries' (ask: the batch's request, or None).
    All others start at the experts, which read detached keys and values: flow, value, --jepa-future's own rows, the Wan video part and self-flow."""
    want = torch.zeros(len(b["ids"]), dtype=torch.bool)
    for k in b:
        if k.endswith("_tgt"):
            want |= (b[k] >= 0).any(1)
    if vit:
        want |= b["action_mask"].bool().any(1)
    if ask is not None:
        want |= JF.lm_ok(b).any(1)
        if isinstance(ask, JF.Picked):          # a sequence that only makes up the number has rows behind it too
            want[ask.which] = True
    return want.numpy()


class Split:
    """The two parts of one micro-batch: the rows `loss` with a graph and `quiet` without (their numbers, in order). b: the batch on the CPU; sparse: --sparse-last-lm."""

    def __init__(self, b, vit, ask=None, sparse=False, device="cpu"):
        self.all, self.L = np.asarray(b["attn"].sum(1).tolist(), np.int64), b["attn"].shape[1]
        want, short = with_loss(b, vit, ask), np.argsort(self.all, kind="stable")
        self.none = int((~want).sum())           # for the log: before any is kept for LEAST
        short = short[~want[short]]
        want[short[:max(0, LEAST - int(want.sum()))]] = True
        self.want, self.loss, self.quiet = want, np.flatnonzero(want), np.flatnonzero(~want)
        self.lengths = self.all[self.loss]
        self.place = np.cumsum(want) - 1         # a row's number among those with a loss
        self.device = device
        self.at, self.reads = self.up(self.loss), None
        if sparse and len(self.quiet):
            self.reads = tuple(self.up(x) for x in self.read_places(b))

    def up(self, x):
        return V.up(torch.from_numpy(np.asarray(x, np.int64)), self.device)

    def read_places(self, b):
        """vla.read_places for the list of the rows with a loss: the places in [B * L], and those in the list, of the tokens whose last output a loss reads."""
        want = np.any([(b[k] >= 0).numpy() for k in b if k.endswith("_tgt")], 0)
        if want.sum() < 2:                       # as there; the two tokens have to be in the graph
            want[self.loss[0], :2] = True
        row, col = np.nonzero(want)
        start = np.cumsum(self.lengths) - self.lengths
        return row * self.L + col, start[self.place[row]] + col

    def flat(self, rows, device):
        """(the Flat of these rows, their tokens' places in the whole padded batch [B * L])."""
        f = FL.Flat(self.all[rows], device)
        f.own_size = True
        return f, self.up(np.concatenate([i * self.L + np.arange(self.all[i]) for i in rows]))

    def lm(self, model, embeds, lengths, capture, sparse, ask=None, text=None):
        """vla.LanguageModel.forward with this split: the same last output and the same keys and values, in the whole batch's padded layout.
        text (--fuse-text-lm; text_in.TextRows): its sequences stand behind those with a loss."""
        if list(lengths) != self.all.tolist() or embeds.shape[1] != self.L:
            raise RuntimeError("--lm-nograd-split: the batch is not the one its split was made from")
        size, tokens = embeds.shape[:2], embeds.flatten(0, 1)
        (f, at), (g, at_quiet) = (self.flat(r, embeds.device) for r in (self.loss, self.quiet))
        still, x = FL.Quiet(tokens.detach().index_select(0, at_quiet), g), FL.Take.apply(tokens, at)
        if text is not None:
            h, kv = text.run(model, x, self.lengths, self.reads[1] if sparse else None, still, None if ask is None else lambda more: ask.start(embeds, lengths, self, more))
        else:
            if ask is not None:
                f.behind = ask.start(embeds, lengths, self)
            if sparse:
                f.reads = self.reads[1]
            f.quiet = still
            h, kv = model.hf.model(inputs_embeds=x, flat=f)
        last, quiet = still.take()
        put = lambda x, places: FL.Put.apply(x, places, size[0] * size[1]).unflatten(0, size)
        both = torch.cat([at, at_quiet])
        h = put(h, self.reads[0]) if sparse else put(torch.cat([h, last]), both)
        return h, [[put(torch.cat(x), both) for x in zip(a, b)] for a, b in zip(kv, quiet, strict=True)] if capture else None


PLAIN = []               # v2.image_tokens itself, once install() has taken its place


def install():
    if W.image_tokens is not image_tokens:
        PLAIN[:] = [W.image_tokens]
        W.image_tokens = image_tokens


def image_tokens(vla, b, train_vision=True):
    """v2.image_tokens for a batch with b["lm_split"]: the same features and tokens in the same order. The pictures of the rows with a loss, current and wrist, are the call
    with a graph; the quiet rows' are in the other one, with the past frames. A step in which SigLIP stands still, and --history-grad, whose past frames have a graph, take v2's own.
    With b["text_in"] (--fuse-text-lm) the image-text pictures are in the call with a graph too, with or without a split."""
    if "text_in" in b:
        return b["text_in"].pictures(vla, b, train_vision, image_tokens)
    split = b.get("lm_split")
    if split is None or not train_vision or vla.v2.s.get("history_grad"):
        return PLAIN[0](vla, b, train_vision)
    Bn, c = b["image"].shape[0], V.on_cpu(b)
    counts, n_wrist = c["past_count"].tolist(), c["wrist_count"].tolist() if "wrist_count" in b else [0] * b["image"].shape[0]
    pics = torch.cat([b["image"], b["wrist_images"]]) if sum(n_wrist) else b["image"]
    want = split.want[np.concatenate([np.arange(Bn), np.repeat(np.arange(Bn), n_wrist)])]
    want[len(want) - b.get("text_pics", 0):] = True          # they stand last, as views of the last sample, which may be quiet
    at, at_quiet = split.up(np.flatnonzero(want)), split.up(np.flatnonzero(~want))
    f = vla.vision_features(pics.index_select(0, at), True)
    t, still = vla.projector(f), []              # with a graph first: autocast remembers a weight as it first met it
    if len(at_quiet):
        still.append(pics.index_select(0, at_quiet))
    if sum(counts):
        still.append(b["past_images"])
    if not still and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        still.append(b["image"][:1])             # every GPU makes this call too (v2.image_tokens)
    past = None
    if still:
        with torch.no_grad():
            g = vla.vision(pixel_values=V.prepare_image(torch.cat(still))).last_hidden_state
            g, past = g[:len(at_quiet)], g[len(at_quiet):]
            u = vla.projector(g) if len(g) else None
    if len(at_quiet):
        order = torch.cat([at, at_quiet])
        f, t = (FL.Put.apply(torch.cat([x, y.to(x.dtype)]), order, len(pics)) for x, y in ((f, g), (t, u)))
    wrist = torch.split(t[Bn:], n_wrist) if sum(n_wrist) else None
    view = lambda i: [t[i], *wrist[i]] if wrist else [t[i]]          # slot order: external, wrist (left, right)
    if sum(counts):
        pt = vla.v2.pool(vla.projector(past))
        pt = pt + vla.v2.time_embedding(b["past_seconds"]).to(pt.dtype)[:, None]
        per = torch.split(pt, counts)
        img = torch.cat([torch.cat([per[i].flatten(0, 1), *view(i)]) for i in range(Bn)])
    else:
        img = torch.cat([x for i in range(Bn) for x in view(i)])
    return f[:Bn], img


class Costs(W.DrawCosts):
    """v2.DrawCosts with a lower price for a quiet draw. Its pictures and tokens cost their forward pass alone. The current picture, which every sample has and v2's prices
    therefore leave out, is then cheaper than another sample's, and that difference is taken off here. ask: --jepa-lm-queries is on.
    Which draws are quiet follows v2.v2_example, from the same tables and draws as the rest of the price. A row that is quiet for a rarer reason (human video without a
    text and without the queries, a text or codes that are too long) keeps its full price, and a draw for a wrong instruction from a source that has no other one is
    priced as quiet, as v2's prices take it for swapped too: a poor estimate costs time and nothing else."""
    FORWARD = 1 / 3.9        # the LM's forward pass over all that it does for a token: forward, recompute, backward

    class Once:
        """A source that remembers the last outline it gave: measure() asks for each twice."""

        def __init__(self, src):
            self.src, self.last = src, (None, None)

        def outline(self, i, draw=None):
            if self.last[0] != (i, draw):
                self.last = (i, draw), self.src.outline(i, draw)
            return self.last[1]

    def __init__(self, src, settings, seed=0, n_image=256, ask=False):
        super().__init__(self.Once(src), settings, seed, n_image)
        self.ask = bool(ask)

    def quiet(self, i, draw) -> bool:
        s, o = self.s, self.src.outline(i, draw)
        p = W.wrong_text_rate(o["value"], s)[0]
        if o["value"] is not None and p > 0 and self._draw(61, draw).random() < p:          # a wrong instruction: no target of any kind
            return True
        return not W.policy_role(o["value"], s)[0] and not (self.ask and o["video"] and s.get("fail_policy") != "none")

    def measure(self, i, draw):
        cost, length = super().measure(i, draw)
        if not self.quiet(i, draw):
            return cost, length
        s, n = self.s, self.src.outline(i, draw)["n_wrist"] if self.s.get("wrist") else 0
        if n and s.get("wrist_dropout", 0.0) > 0 and self._draw(W.WRIST_STREAM, draw).random() < s["wrist_dropout"]:
            n = 0
        return cost - (1 - self.FORWARD) * length - (1 + n) * (self.PICTURE - self.PAST), length
