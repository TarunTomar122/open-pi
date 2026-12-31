"""The image-text rows inside the robot rows' LM pass (train.py --fuse-text-lm 1; V2.md, section 6i).

Every --text-every-th step also trains the LM on image-text rows. Without the flag they are a second micro-batch with calls of its own: SigLIP 2, the LM and a backward
pass through both, for which FSDP2 sends every gradient once more and, without --keep-gathered 1, gathers every weight once more. With it they stand in the robot micro-batch's calls:

  SigLIP   their pictures behind the robot rows' current and wrist ones, in the one call with a graph (TextRows.pictures)
  LM       their tokens behind the robot rows' in the packed list, as sequences of their own (TextRows.run): no sequence reads another
  loss     the term of vla.text_loss, from their own last output, added where the LM's other losses are (--two-backward: to the first backward pass)

What comes back to v2.Trainer.robot_loss is cut to the robot rows, so no expert, no head and no future row ever meets an image-text row, and no count but the text's own
has them. The same function and the same gradient in every weight; not bit for bit, since other rows share a matrix product, which rounds in another way.

With --lm-nograd-split 1 they stand among the rows with a loss: every image-text row has one. train.py puts one TextRows into a robot batch as b["text_in"], each of the step's
image-text micro-batches into a robot one; any that are left over run alone as without the flag. The hooks are lm_split.image_tokens (install() it) and vla.LanguageModel.forward.
"""
from __future__ import annotations

import numpy as np
import torch

import fast_lm as FL
import vla as V


class TextRows:
    """One image-text micro-batch, on the model's device, with vla.host_parts' keys (--pack 1). terms: what vla.text_loss returns, once the LM has run."""

    def __init__(self, b):
        self.b, self.lengths = b, np.asarray(b["lengths"], np.int64)
        self.emb = self.terms = None

    def pictures(self, vla, b, train_vision, tokens):
        """The robot batch's image_tokens (tokens: the function that makes them) with this batch's pictures in the same call, as further wrist views of its last sample: those
        come last in the list of image tokens, where they are cut off again."""
        n, own = len(self.b["image"]), {k: v for k, v in b.items() if k != "text_in"}
        count = V.on_cpu(b)["wrist_count"].clone() if "wrist_count" in b else torch.zeros(len(b["image"]), dtype=torch.long)
        count[-1] += n
        own.update(wrist_images=torch.cat([b["wrist_images"], self.b["image"]]) if "wrist_images" in b else self.b["image"], wrist_count=count, text_pics=n)
        if "host" in b:
            own["host"] = dict(b["host"], wrist_count=count)
        feats, img = tokens(vla, own, train_vision)
        cut = len(img) - n * vla.n_image
        self.emb = vla.lm_inputs(self.b, img=img[cut:].unflatten(0, (n, vla.n_image)))
        return feats, img[:cut]

    def run(self, lm, x, lengths, reads=None, quiet=None, start=None):
        """The LM on the robot tokens x [T, width] (sequences of `lengths`) and this batch's behind them. reads (--sparse-last-lm): the places in x whose last output is needed;
        quiet: --lm-nograd-split's fast_lm.Quiet; start: makes --jepa-lm-queries' rows, given the lengths of the sequences behind x.
        Returns the last output and each layer's keys and values as the LM gives them for x alone, and sets terms."""
        if self.emb is None:
            raise RuntimeError("--fuse-text-lm: the image-text pictures have not been through SigLIP (lm_split.install)")
        T, b, own = len(x), self.b, FL.Flat(self.lengths, x.device)
        f = FL.Flat(np.concatenate([np.asarray(lengths, np.int64), self.lengths]), x.device)
        f.own_size, f.quiet = True, quiet
        if start is not None:
            f.behind = start(self.lengths)
            if not isinstance(f.behind, FL.Joined):
                f.front = FL.Flat(lengths, x.device)
        n, few = T, reads is not None and "reads_in" in b
        if reads is not None:
            n, f.reads = len(reads), torch.cat([reads, T + (b["reads_in"] if few else torch.arange(own.T, device=x.device))])
        h, kv = lm.hf.model(inputs_embeds=torch.cat([x, own.take(self.emb).to(x.dtype)]), flat=f)
        self.emb, size = None, b["ids"].shape
        mine = FL.Put.apply(h[n:], b["reads_at"], size[0] * size[1]).unflatten(0, size) if few else own.pad(h[n:], size[1])
        self.terms = V.text_terms(lm, b, mine)
        return h[:n], [(k[:T], v[:T]) for k, v in kv]

    def take(self):
        """terms, once."""
        if self.terms is None:
            raise RuntimeError("--fuse-text-lm: the LM has not run on this batch (vla.lm_reads)")
        out, self.terms = self.terms, None
        return out
