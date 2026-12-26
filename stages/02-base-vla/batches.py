"""Token sequences and batches for stage 2 (docs/architecture.md, section 1.3).

Robot example (stage 2b):
    [start] [n_image image tokens] [end] Task: <instruction>\\n [STATE] [FAST codes]
  The prefix is everything up to and including the state token. The LM predicts the first FAST
  code from the state token, each next code from the one before, and the end token from the last
  code. A chunk with more than 48 codes gets no FAST tokens at all and no FAST loss (its share is
  logged). The action expert reads only the prefix.
Image-text example (stages 2a and 2b):
    [start] [n_image image tokens] [end] Question: <q1>\\nAnswer: <a1>\\nQuestion: <q2>\\nAnswer: <a2>\\n ...
  The loss falls on the answer tokens only, including the newline that ends each answer (it is the
  stop signal when the model writes an answer). The turns of a record are shuffled for each draw
  and as many as fit in --text-max-len tokens are kept; a first answer that alone is too long is cut.

[start] and [end] are <|vision_start|> and <|vision_end|> for Qwen3 (architecture.md, section 1.3)
and two unused special tokens for Granite, whose tokenizer has no image markers. Both are rows of
the frozen word table that the text-only LMs never trained (with Qwen3-4B they have trained rows of
their own: vla.LMS, own_rows). Image tokens always sit at positions
1 ... n_image, so they are placed by position, not by a token id. n_image is the model's image
tokens per frame: 256 with the per-patch projector (vla.N_IMAGE), 64 with v1's 2 x 2 merge
(vla.N_IMAGE_MERGE); the Prompter carries it. Text is tokenized piece by piece
(the prompt, each question, each answer), so the answer tokens are known exactly; training and the
gate evaluation tokenize the same way.

Every function here works on numpy and lists. collate() makes the tensors.
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from vla import (CHUNK, FAST_END, FAST_MAX, KIND_FAST, KIND_IMAGE, KIND_PAD, KIND_STATE, KIND_TEXT, LMS,
                 PROJECTOR_TOKENS)
from latents import LATENT_SHAPE  # noqa: E402  (vla puts the stage-0 data folder on the path)

TASK_CAP = 32          # tokens of "Task: <instruction>\n" (architecture.md, section 1.3)


class Prompter:
    """Token ids of the prompt pieces. n_image: image tokens per frame (VLA.n_image); default the
    LM's own projector's count (vla.LMS)."""

    def __init__(self, tokenizer, lm_key, n_image=None):
        self.tok = tokenizer
        self.n_image = int(n_image or PROJECTOR_TOKENS[LMS[lm_key]["projector"]])
        ids = tokenizer.convert_tokens_to_ids(list(LMS[lm_key]["markers"]))
        if any(i is None or i == tokenizer.unk_token_id for i in ids):
            raise ValueError(f"the tokenizer has no marker tokens {LMS[lm_key]['markers']}")
        self.start_id, self.end_id = ids
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.eos_id = tokenizer.eos_token_id

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def image_head(self):
        ids = [self.start_id] + [self.pad_id] * self.n_image + [self.end_id]
        kind = [KIND_TEXT] + [KIND_IMAGE] * self.n_image + [KIND_TEXT]
        return ids, kind

    def question(self, q: str) -> list[int]:
        return self.ids(f"Question: {q}\nAnswer:")

    def answer(self, a: str) -> list[int]:
        return self.ids(f" {a}\n")


def make_prompter(lm_key, n_image=None) -> Prompter:
    """The Prompter of an LM with its pinned tokenizer (vla.tokenizer_repo); n_image as Prompter."""
    from transformers import AutoTokenizer
    from common import REVISIONS
    from vla import tokenizer_repo
    repo = tokenizer_repo(lm_key)
    return Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), lm_key, n_image)


def robot_example(p: Prompter, instruction: str, codes: list[int] | None) -> dict:
    ids, kind = p.image_head()
    task = p.ids(f"Task: {instruction}\n")[:TASK_CAP]
    ids += task + [p.pad_id]
    kind += [KIND_TEXT] * len(task) + [KIND_STATE]
    prefix_len = len(ids)
    fast_code = [-1] * len(ids)
    fast_tgt = [-100] * len(ids)
    dropped = codes is None or len(codes) > FAST_MAX
    if codes is not None and any(not 0 <= c < FAST_END for c in codes):
        raise ValueError(f"a FAST code is outside 0 ... {FAST_END - 1}: {codes}")
    if not dropped:
        n = len(codes)
        ids += [p.pad_id] * n
        kind += [KIND_FAST] * n
        fast_code += list(codes)
        fast_tgt[prefix_len - 1] = codes[0] if n else FAST_END
        fast_tgt += list(codes[1:]) + [FAST_END] if n else []
    return dict(ids=ids, kind=kind, fast_code=fast_code, fast_tgt=fast_tgt, prefix_len=prefix_len,
                fast_dropped=bool(dropped), n_codes=-1 if codes is None else len(codes))


def text_example(p: Prompter, turns, max_len: int, rng: np.random.Generator | None) -> dict:
    ids, kind = p.image_head()
    tgt = [-100] * len(ids)
    order = rng.permutation(len(turns)) if rng is not None else range(len(turns))
    kept = 0
    for t in order:
        q, a = turns[t]
        qi, ai = p.question(q), p.answer(a)
        room = max_len - len(ids)
        if len(qi) + len(ai) > room:
            if kept:
                break
            qi = qi[: max(1, room - 8)]               # only if the first turn alone does not fit
            ai = ai[: max(1, room - len(qi))]
        ids += qi
        start = len(ids)
        ids += ai
        kind += [KIND_TEXT] * (len(qi) + len(ai))
        tgt += [-100] * (len(qi) + len(ai))
        for j, tok in enumerate(ai):                  # position start + j - 1 predicts answer token j
            tgt[start + j - 1] = tok
        kept += 1
    return dict(ids=ids, kind=kind, text_tgt=tgt, turns_kept=kept, turns_total=len(turns))


def pad_to(rows, L, fill):
    return [r + [fill] * (L - len(r)) for r in rows]


def collate(samples):
    """Right-pad to the longest sequence of the batch and make tensors."""
    L = max(len(s["ids"]) for s in samples)
    pad_id = samples[0]["pad_id"]
    out = dict(
        ids=torch.tensor(pad_to([s["ids"] for s in samples], L, pad_id), dtype=torch.long),
        kind=torch.tensor(pad_to([s["kind"] for s in samples], L, KIND_PAD), dtype=torch.long),
        image=torch.from_numpy(np.stack([s["image"] for s in samples])),
        index=torch.tensor([s["index"] for s in samples], dtype=torch.long),
    )
    out["attn"] = (out["kind"] != KIND_PAD).long()
    out["pos"] = torch.arange(L).expand(len(samples), L).contiguous()
    if "text_tgt" in samples[0]:
        out["text_tgt"] = torch.tensor(pad_to([s["text_tgt"] for s in samples], L, -100), dtype=torch.long)
        out["turns_kept"] = torch.tensor([s["turns_kept"] for s in samples])
        out["turns_total"] = torch.tensor([s["turns_total"] for s in samples])
    if "fast_tgt" in samples[0]:
        out["fast_tgt"] = torch.tensor(pad_to([s["fast_tgt"] for s in samples], L, -100), dtype=torch.long)
        out["fast_code"] = torch.tensor(pad_to([s["fast_code"] for s in samples], L, -1), dtype=torch.long)
        out["fast_dropped"] = torch.tensor([s["fast_dropped"] for s in samples])
        out["n_codes"] = torch.tensor([s["n_codes"] for s in samples])
        prefix = torch.tensor([s["prefix_len"] for s in samples])
        out["prefix_len"] = prefix
        out["read_mask"] = torch.arange(L)[None] < prefix[:, None]
        out["act_pos"] = prefix[:, None] + torch.arange(CHUNK)[None]   # p + 1 + k, with p = prefix_len - 1
        out["state"] = torch.from_numpy(np.stack([s["state"] for s in samples]))
        out["actions"] = torch.from_numpy(np.stack([s["actions"] for s in samples]))
        out["action_mask"] = torch.from_numpy(np.stack([s["action_mask"] for s in samples]))
    if "text_emb" in samples[0]:      # the ViT head's instruction embedding (train.py --vit-head-text)
        out["text_emb"] = torch.from_numpy(np.stack([s["text_emb"] for s in samples]))
        out["has_text"] = torch.tensor([bool(s["has_text"]) for s in samples])
    if "latents" in samples[0]:
        out["latents"] = torch.from_numpy(np.stack([s["latents"] for s in samples]))
        out["has_video"] = torch.tensor([s["has_video"] for s in samples])
    if any("substituted" in s for s in samples):      # read_or_replace: samples in the place of unreadable ones
        out["substituted"] = sum(bool(s.get("substituted")) for s in samples)
    return out


def regroup_by_length(bs, micro: int, pad_id: int):
    """The examples of the image-text micro-batches bs, sorted by length and cut again into
    micro-batches of `micro`, each padded only to its own longest example. A random draw pads most
    micro-batches to near the longest example of the whole batch; sorted, the shorter ones shrink.
    The text loss of a step is a sum over answer tokens divided by the batch's token count, so the
    step's gradient stays the same up to rounding; only the padding, and so the compute, shrinks."""
    L = max(b["ids"].shape[1] for b in bs)
    fills = dict(ids=pad_id, kind=KIND_PAD, attn=0, text_tgt=-100)
    cat = {k: torch.cat([F.pad(b[k], (0, L - b[k].shape[1]), value=v) for b in bs]) for k, v in fills.items()}
    for k in ("image", "index", "turns_kept", "turns_total"):
        cat[k] = torch.cat([b[k] for b in bs])
    if set(cat) | {"pos"} != set(bs[0]):
        raise ValueError(f"regroup_by_length takes image-text batches only, not {sorted(bs[0])}")
    lengths = cat["attn"].sum(1)
    order = torch.sort(lengths, stable=True).indices
    out = []
    for s in range(0, len(order), micro):
        sel = order[s:s + micro]
        n = int(lengths[sel].max())
        b = {k: (v[sel, :n] if k in fills else v[sel]) for k, v in cat.items()}
        b["pos"] = torch.arange(n).expand(len(sel), n).contiguous()
        out.append(b)
    return out


def to_device(b, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


# ---------- Datasets ----------
class ImageAug:
    """Crop and colour jitter for robot training frames, as Bridge policies are usually trained for
    the simulator (Octo and open-pi-zero style): a random crop of 80 to 100% of the area with a shape
    ratio of 0.9 to 1.1 (open-pi-zero's and Octo's values; 21 Dec 2026, was 90 to 100% and 0.95 to
    1.05, which train.py --recipe old keeps), resized back to 256 x 256 (bicubic, antialiased: the
    resize the image-text pictures had, imagetext.to_256), then brightness, contrast and saturation
    factors in 0.9 ... 1.1 and a hue shift in -0.05 ... 0.05, in that order. uint8 frames in, uint8
    frames out; the model's own image function (vla.prepare_image) comes after, as for every other
    picture. Evaluation always sees the whole frame.

    The draws come from (seed, draw number), so a resumed run sees the same pictures, and one draw
    serves every frame of a sample (__call__ takes one frame [H, W, 3] or several [F, H, W, 3])."""

    def __init__(self, seed=0, scale=(0.8, 1.0), ratio=(0.9, 1.1), brightness=0.1, contrast=0.1, saturation=0.1,
                 hue=0.05):
        self.seed, self.scale, self.ratio = seed, scale, ratio
        self.brightness, self.contrast, self.saturation, self.hue = brightness, contrast, saturation, hue

    def params(self, draw, H, W):
        rng = np.random.default_rng((self.seed, 4242, int(draw)))
        for _ in range(10):                       # torchvision's RandomResizedCrop rule
            area = H * W * rng.uniform(*self.scale)
            r = np.exp(rng.uniform(np.log(self.ratio[0]), np.log(self.ratio[1])))
            w, h = int(round(np.sqrt(area * r))), int(round(np.sqrt(area / r)))
            if 0 < w <= W and 0 < h <= H:
                break
        else:
            w, h = W, H
        top, left = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        u = lambda d: float(rng.uniform(1 - d, 1 + d))
        return dict(box=(left, top, left + w, top + h), brightness=u(self.brightness), contrast=u(self.contrast),
                    saturation=u(self.saturation), hue=float(rng.uniform(-self.hue, self.hue)))

    def apply(self, frame, q):
        import torchvision.transforms.functional as TF
        from PIL import Image
        H, W = frame.shape[:2]
        im = Image.fromarray(frame).crop(q["box"]).resize((W, H), Image.Resampling.BICUBIC)
        im = TF.adjust_brightness(im, q["brightness"])
        im = TF.adjust_contrast(im, q["contrast"])
        im = TF.adjust_saturation(im, q["saturation"])
        im = TF.adjust_hue(im, q["hue"])
        return np.asarray(im, np.uint8)

    def __call__(self, frames, draw):
        frames = np.asarray(frames)
        one = frames.ndim == 3
        stack = frames[None] if one else frames
        q = self.params(draw, *stack.shape[1:3])
        out = np.stack([self.apply(f, q) for f in stack])
        return out[0] if one else out


def load_text_table(paths):
    """The cached SigLIP 2 text embeddings of the Bridge instructions (stage 0, P7), [rows, 768]
    float32, or None if the cache is not built. BridgeFrames reads the matching instruction -> row
    file (text_siglip2_base.parquet) and gives each frame its row."""
    f = paths.store_meta / "text_siglip2_base.npy"
    if not f.exists() or not (paths.store_meta / "text_siglip2_base.parquet").exists():
        return None
    t = np.load(f).astype(np.float32)
    if t.ndim != 2 or not np.isfinite(t).all():
        raise ValueError(f"{f}: expected finite [rows, 768] embeddings, got {t.shape}")
    return t


def require_text_table(frames, smoke=False):
    """load_text_table for a run whose ViT head reads the instruction (--vit-head-text): SystemExit when the
    cache is missing, or when an instruction of these Bridge frames has no row in it. Without this such frames
    would train the head on its null vector and nothing would say so. smoke: the made-up data leaves one
    instruction out on purpose, so missing rows only warn."""
    meta = frames.paths.store_meta
    fix = ("Copy text_siglip2_base.npy and text_siglip2_base.parquet there, or build them with stages/00-set-the-table/data/"
           "p7_text.py (a CPU is enough) and then, for the texts v2 shows without their scene's name, stages/06-v2-data/text_embed.py "
           "--sources bridge; or train without them (--no-vit-head-text)")
    table = load_text_table(frames.paths)
    if table is None:
        raise SystemExit(f"--vit-head-text: Bridge needs its cached instruction embeddings and {meta} does not have them "
                         f"(text_siglip2_base.npy and .parquet). {fix}")
    texts = sorted(set(frames.episode_instruction.values()))
    none = [t for t in texts if not 0 <= frames.text_row.get(t, -1) < len(table)]
    if none:
        msg = f"--vit-head-text: {len(none):,} of Bridge's {len(texts):,} instructions have no cached embedding in {meta}, e.g. {none[0]!r}"
        if not smoke:
            raise SystemExit(f"{msg}. {fix}")
        print(f"WARNING {msg}; their frames get the null vector (--smoke)", flush=True)
    return table


class RobotSamples(Dataset):
    """BridgeFrames samples as robot examples. fast: a fast_tokens.Fast, or None (no FAST tokens).
    codes: the precomputed FAST codes of these frames (fast_codes.FastCodes), used instead of
    encoding each chunk while loading; the same codes, see fast_codes.py.
    augment: an ImageAug for the training frames, or None (validation, evaluation). A key may be
    (index, draw number), as Numbered gives; the draw number seeds the augmentation.
    latents (stage 3, train.py --video): a latents.LatentCache. Every example then carries the
    Wan 2.1 latents of frames j, j + 5 and j + 10 (clamped to the episode's last frame), [3, 16,
    32, 32], and has_video; an episode outside the cache gets zeros and has_video False, so the
    sampler and the data order stay those of the plain run. The latents are of the frames as
    recorded: the augmentation changes only the picture the model reads.
    text (the ViT head's instruction, train.py --vit-head-text): the cached SigLIP 2 text
    embeddings, one row per instruction (stage 0, P7: meta/text_siglip2_base.npy; BridgeFrames
    gives each frame's row). Every example then carries text_emb [768] and has_text; a frame whose
    instruction has no row gets zeros and has_text False (the head's null vector). With
    text_dropout > 0, a numbered draw (training) also loses its text with that probability, drawn
    from (text_seed, draw number), so a resumed run drops the same ones."""

    def __init__(self, frames, prompter: Prompter, fast=None, latents=None, codes=None, augment=None, text=None,
                 text_dropout=0.0, text_seed=0):
        self.frames, self.p, self.fast, self.latents = frames, prompter, fast, latents
        self.codes, self.augment = codes, augment
        self.text, self.text_dropout, self.text_seed = text, float(text_dropout), int(text_seed)
        if codes is not None and len(codes) != len(frames):
            raise ValueError(f"{len(codes)} precomputed FAST code rows for {len(frames)} frames")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, key):
        i, draw = (int(key[0]), int(key[1])) if isinstance(key, tuple) else (int(key), None)
        s = self.frames[i]
        if self.fast is None:
            codes = None
        elif self.codes is not None:
            codes = self.codes[i]
        else:
            codes = self.fast.encode(s["actions"])
        ex = robot_example(self.p, s["instruction"], codes)
        image = s["image"]
        if self.augment is not None:
            image = self.augment(image, i if draw is None else draw)
        ex.update(image=image, state=s["state"], actions=s["actions"], action_mask=s["action_mask"],
                  index=i, pad_id=self.p.pad_id)
        if self.text is not None:
            row = int(s.get("text_row", -1))
            has = 0 <= row < len(self.text)
            if has and self.text_dropout > 0 and draw is not None:
                has = np.random.default_rng((self.text_seed, 5151, draw)).random() >= self.text_dropout
            ex["text_emb"] = np.asarray(self.text[row], np.float32) if has else np.zeros(self.text.shape[1], np.float32)
            ex["has_text"] = has
        if self.latents is not None:
            ep, j = s["episode"], s["frame"]
            has = ep in self.latents
            if has and self.latents.length(ep) != int(self.frames.row_len[i]):
                raise ValueError(f"episode {ep}: {self.latents.length(ep)} cached latents, {self.frames.row_len[i]} frames")
            ex["latents"] = (self.latents.frames(ep, np.r_[j, s["future_frames"]]) if has
                             else np.zeros((1 + len(s["future_frames"]), *LATENT_SHAPE), np.float16))
            ex["has_video"] = has
        return ex


READ_TRIES, SUBSTITUTES = 2, 8      # reads of one sample, then other samples tried in its place


def read_or_replace(read, i, other, key):
    """(index, read(index)): sample i, or, if it cannot be read or decoded twice in a row, the sample other(generator)
    names, chosen by key (the draw, so a resumed run takes the same one), with a line in the log. Only OSError counts
    (a failed or short read, a file that is gone, PIL's decoding errors): anything else is a bug and stops the run, and
    so do SUBSTITUTES replacements in a row that cannot be read. train.py counts the replacements over all GPUs and
    stops above --max-bad-samples."""
    g, j, err = None, i, None
    for _ in range(1 + SUBSTITUTES):
        for _ in range(READ_TRIES):
            try:
                x = read(j)
                if j != i:
                    print(f"WARNING sample {i} (draw {key[-1]}) could not be read ({type(err).__name__}: {err}); sample {j} "
                          f"of {x.get('source', 'the same source')} takes its place", file=sys.stderr, flush=True)
                return j, x
            except OSError as e:
                err = err or e
        g = np.random.default_rng((*key[:-1], 83, key[-1])) if g is None else g
        j = int(other(g))
    raise RuntimeError(f"sample {i} and {SUBSTITUTES} others in its place cannot be read: is the store whole?") from err


class TextSamples(Dataset):
    """ImageTextRecords as image-text examples. A key is (record, draw number); the draw number
    seeds the turn order, so a resumed run sees the same sequences."""

    def __init__(self, records, prompter: Prompter, max_len=384, seed=0, shuffle_turns=True):
        self.records, self.p, self.max_len, self.seed, self.shuffle = records, prompter, max_len, seed, shuffle_turns

    def __len__(self):
        return len(self.records)

    def __getitem__(self, key):
        i, draw = (key if isinstance(key, tuple) else (key, 0))
        asked = int(i)
        i, r = read_or_replace(self.records.__getitem__, asked, lambda g: g.integers(len(self.records)),
                               (self.seed, int(draw) if isinstance(key, tuple) else asked))
        rng = np.random.default_rng((self.seed, int(draw))) if self.shuffle else None
        ex = text_example(self.p, r["turns"], self.max_len, rng)
        ex.update(image=r["image"], index=int(i), pad_id=self.p.pad_id)
        if i != asked:
            ex["substituted"] = True
        return ex


# ---------- Samplers that can start at any position (so a resumed run continues the data order) ----------
class Numbered(Sampler):
    """Wraps an endless index stream and numbers each draw: yields (index, draw number)."""

    def __init__(self, inner, start=0):
        self.inner, self.start = inner, int(start)

    def __iter__(self):
        for k, i in enumerate(self.inner):
            yield (int(i), self.start + k)


class RankSlice(Sampler):
    """One GPU's share of a stream of draws (train.py on several GPUs). The stream must start at an
    optimiser step: position step * per_step. Of each step's per_step draws, rank r takes the r-th
    of world equal, consecutive slices. Every rank walks the same global stream, seeded by the run's
    seed alone, so the ranks never draw the same position, a step's draws are the same whatever the
    number of GPUs, and a resumed run continues exactly where it stopped (deterministic per seed,
    rank and step). The draw numbers (Numbered, v2.PairedNumbered) stay global, so augmentation does
    not depend on the rank either. world = 1 passes the stream through unchanged. With
    v2.PairedNumbered the slices are even in length, so a pair (t, t + 0.8 s) stays on one rank."""

    def __init__(self, inner, per_step, rank=0, world=1):
        if per_step % world:
            raise ValueError(f"{per_step} draws per step do not split over {world} GPUs")
        if not 0 <= rank < world:
            raise ValueError(f"rank {rank} of {world}")
        self.inner, self.per_step, self.rank, self.world = inner, int(per_step), int(rank), int(world)

    def __iter__(self):
        if self.world == 1:
            yield from self.inner
            return
        n = self.per_step // self.world
        lo, hi = self.rank * n, (self.rank + 1) * n
        for k, x in enumerate(self.inner):
            if lo <= k % self.per_step < hi:
                yield x


def even_shares(cost, world, group=1):
    """Splits len(cost) draws into `world` equally long parts whose summed costs are as even as a simple rule makes
    them: the longest first, each to the least loaded part that still has room (LPT scheduling). `group`
    consecutive draws stay together (a TD pair: 2). Ties go to the earlier draw and the lower part, so the answer is a
    function of the costs alone. Returns the draws' places of each part, in their old order."""
    c = np.asarray(cost, np.float64).reshape(-1, group).sum(1)
    room = len(c) // world
    if room * world != len(c):
        raise ValueError(f"{len(c)} groups of {group} draws do not split over {world} GPUs")
    load, parts = [0.0] * world, [[] for _ in range(world)]
    for g in np.argsort(-c, kind="stable").tolist():
        r = min((k for k in range(world) if len(parts[k]) < room), key=load.__getitem__)
        parts[r].append(g)
        load[r] += float(c[g])
    return [[g * group + j for g in sorted(p) for j in range(group)] for p in parts]


class RankBalance(RankSlice):
    """RankSlice, with the same draws in every step, but shared out by estimated cost and not by position
    (train.py --balance-ranks 1): under FSDP every GPU waits for the slowest one, so a step takes as long as the
    GPU with the most tokens. cost(draws) -> one number per draw of a step (v2.DrawCosts), a function of the
    draws alone: every GPU computes all shares itself, without a message, and a resumed run gets the same ones.
    Every GPU still takes per_step / world draws, and `group` consecutive draws (a TD pair) stay on one GPU, side by side."""

    def __init__(self, inner, per_step, rank=0, world=1, cost=None, group=2):
        super().__init__(inner, per_step, rank, world)
        if (self.per_step // self.world) % group:
            raise ValueError(f"{self.per_step // self.world} draws per GPU do not split into groups of {group}")
        self.cost, self.group = cost, int(group)

    def __iter__(self):
        if self.world == 1:
            yield from self.inner
            return
        it, n = iter(self.inner), self.per_step // self.world
        while True:
            step = list(itertools.islice(it, self.per_step))
            if len(step) < self.per_step:                      # the end of a finite stream: RankSlice's slices
                yield from step[self.rank * n:(self.rank + 1) * n]
                return
            for j in even_shares(self.cost(step), self.world, self.group)[self.rank]:
                yield step[j]


class ResumableWeighted(Sampler):
    """An endless stream of indices drawn with replacement with the given weights, in blocks of
    `block` draws, each block from its own seeded generator. Starts at draw `start`."""

    def __init__(self, weights, seed, start=0, block=1 << 16):
        w = np.asarray(weights, np.float64)
        self.p, self.seed, self.start, self.block = w / w.sum(), seed, int(start), block

    def __iter__(self):
        b, k = divmod(self.start, self.block)
        while True:
            draws = np.random.default_rng((self.seed, 7, b)).choice(len(self.p), self.block, p=self.p)
            for i in draws[k:]:
                yield int(i)
            b, k = b + 1, 0
