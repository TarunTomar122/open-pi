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

import contextlib
import itertools
import sys
from concurrent.futures import ThreadPoolExecutor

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
                fast_dropped=codes is not None and bool(dropped), n_codes=-1 if codes is None else len(codes))      # too long; not: none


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


class Share:
    """Who measures which batch of a validation. One process (the default): this one, every batch, in order. With a group
    (multigpu.Dist, train.py --parallel-val): batch i belongs to GPU i % world. Each GPU reads and measures its own (mine), and
    every GPU gets all the answers in the batches' order (map). The caller then adds them up as one GPU would have, one
    batch after the other, so the sums, the lists behind an AUROC and the last digit are the same."""

    def __init__(self, dist=None):
        self.dist = dist if dist is not None and dist.on else None
        self.rank, self.world = (dist.rank, dist.world) if self.dist else (0, 1)

    def mine(self, batches) -> list:
        """This GPU's part of a list with one entry a batch."""
        return list(batches)[self.rank::self.world]

    def map(self, f, own):
        """f(i, batch) for every batch, in order. own: the batches of mine(), or what a loader makes of them. f's answers travel
        between the GPUs, so they are plain numbers and lists."""
        numbered = ((self.rank + k * self.world, b) for k, b in enumerate(own))
        if self.dist is None:
            for i, b in numbered:
                yield f(i, b)
            return
        got = dict(x for part in self.dist.gather([(i, f(i, b)) for i, b in numbered]) for x in part)
        if sorted(got) != list(range(len(got))):
            raise RuntimeError(f"validation batches {sorted(got)}: the GPUs did not share out one list")
        for i in range(len(got)):
            yield got[i]

    def each(self, fs) -> list:
        """The answers of a few whole jobs, one after the other; with a group each on a GPU of its own, the last ones first (the
        first ones have the odd batches of map)."""
        if self.dist is None:
            return [f() for f in fs]
        got = {}
        for part in self.dist.gather({i: f() for i, f in enumerate(fs) if self.world - 1 - i % self.world == self.rank}):
            got.update(part)
        return [got[i] for i in range(len(fs))]


class DeviceFeed:
    """The step's next batches fetched, prepared and copied to the GPU by one thread while the step before them runs
    (train.py --device-prefetch 1). The batches, their order and their numbers are those of a plain next(): the thread only
    starts earlier what the loop would do anyway.

        feed.line("robot", fetch, prepare)     # fetch() -> CPU batches; prepare(batches) -> (CPU batches, those for the GPU)
                                               # finish(batch), if given: more work on each batch once it is on the GPU
        cpu, gpu = feed.next("robot")          # and the fetch of the batches after these begins

    finish runs on the feed's own stream, after the copy and before the event the step waits for, so its kernels run beside
    the step's (--wan-prefetch: the frozen video encoder). Each of its results is an ordinary tensor of the batch.

    One thread serves every line, so nothing that is fetched in this process (0 workers: the tokenizer, the stores) runs twice
    at once. idle() waits for it: call it before anything else in this process reads samples or starts processes (a
    validation). An error in the thread is raised by the next next() of that line. close() waits for the fetch that runs and
    drops the rest; after it the loaders may be shut down."""

    def __init__(self, device):
        self.device, self.lines, self.closed = torch.device(device), {}, False
        self.cuda = self.device.type == "cuda"
        self.stream = None
        if self.cuda:      # the copies go on a stream of their own, beside the step's kernels
            self.device = torch.device("cuda", torch.cuda.current_device() if self.device.index is None else self.device.index)
            self.stream = torch.cuda.Stream(self.device)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="device-feed")

    def line(self, name, fetch, prepare=lambda bs: (bs, bs), finish=None):
        """A new line, or a new source for one (the cool-down's stream): what was fetched ahead from the old one is dropped."""
        self.drop(name)
        self.lines[name] = [fetch, prepare, None, finish]

    def drop(self, name):
        old = self.lines.pop(name, None)
        if old is not None and old[2] is not None and not old[2].cancel():
            old[2].exception()                  # wait for it: its loader is about to be closed

    def _copy(self, b):
        if not self.cuda:
            return to_device(b, self.device)
        with torch.cuda.stream(self.stream):
            return {k: ((v if v.is_pinned() else v.pin_memory()).to(self.device, non_blocking=True)
                        if torch.is_tensor(v) and v.device.type == "cpu" else v) for k, v in b.items()}

    def _run(self, fetch, prepare, finish):
        if self.cuda:
            torch.cuda.set_device(self.device)      # the current device is each thread's own
        cpu, gpu = prepare(fetch())
        gpu = [self._copy(b) for b in gpu]
        if finish is not None:
            with torch.cuda.stream(self.stream) if self.cuda else contextlib.nullcontext():
                gpu = [finish(b) for b in gpu]
        return cpu, gpu, self.stream.record_event() if self.cuda else None

    def next(self, name):
        if self.closed:
            raise RuntimeError("the device feed is closed")
        line = self.lines[name]
        fetch, prepare, ahead, finish = line
        cpu, gpu, copied = (ahead or self.pool.submit(self._run, fetch, prepare, finish)).result()
        line[2] = self.pool.submit(self._run, fetch, prepare, finish)
        if self.cuda:
            here = torch.cuda.current_stream(self.device)
            here.wait_event(copied)                 # the step's kernels start after the copies
            for b in gpu:
                for v in b.values():
                    if torch.is_tensor(v) and v.is_cuda:
                        v.record_stream(here)       # and their memory is free again only after the kernels
        return cpu, gpu

    def idle(self):
        """Returns once the thread has nothing to do. What it fetched stays, for the next next(); so does its error."""
        for line in self.lines.values():
            if line[2] is not None:
                line[2].exception()

    def close(self):
        """Ends the thread; twice is once. Safe in the middle of an error."""
        if not self.closed:
            self.closed = True
            for name in list(self.lines):
                self.drop(name)
            self.pool.shutdown(wait=True, cancel_futures=True)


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


def equal_runs(cost, length, rows, world, grid, row, most):
    """Cuts a list of units that is sorted by length into `world` runs so that the dearest run is as cheap as it can be.
    A run costs its units' `cost`, plus `grid` for each place of its padded table (its rows times its longest unit), plus
    `row` for each row. most: no run holds more rows than this (memory). Exact, by dynamic programming over the cuts;
    of equal answers the first, so it is a function of the numbers alone. Returns the runs' limits [0, ..., len(cost)]."""
    n = len(cost)
    S, R = np.concatenate([[0.0], np.cumsum(cost)]), np.concatenate([[0], np.cumsum(rows)])
    best = np.full(n + 1, np.inf)
    best[0], cuts = 0.0, []
    for _ in range(world):
        nxt, at = np.full(n + 1, np.inf), np.zeros(n + 1, np.int64)
        for j in range(1, n + 1):
            k = R[j] - R[:j]
            c = np.maximum(best[:j], np.where(k <= most, S[j] - S[:j] + k * (grid * length[j - 1] + row), np.inf))
            at[j] = int(np.argmin(c))
            nxt[j] = c[at[j]]
        best = nxt
        cuts.append(at)
    if not np.isfinite(best[n]):
        raise ValueError(f"{int(R[-1])} rows do not fit in {world} runs of at most {most}")
    out = [n]
    for at in reversed(cuts):
        out.append(int(at[out[-1]]))
    return out[::-1]


class SortBuckets(RankSlice):
    """RankSlice's draws, every step the same ones, but shared out by length (train.py --sort-buckets 1): the step's TD pairs
    are sorted by their estimated length and cut into one run per GPU, the runs' estimated costs as equal as a cut allows
    (equal_runs). A GPU then pads to rows about as long as its own, and takes more short rows or fewer long ones: its number of
    rows varies, so this is a batch sampler (one micro-batch a GPU and step), and a loss must be a sum over rows divided by the
    whole step's count, as train.py's are. Then every sample weighs in the step's gradient what it weighs without the flag.

    What does depend on which samples lie together is worked out over the micro-batches of the same command without
    --sort-buckets (even_shares' with balance, else consecutive slices): the negatives' partners, the outcome weights, the order
    of the advantages. So a draw brings its place there, its home: a key is (index, draw number, home micro-batch, place in it).

    cost.both(draws) -> (costs, lengths), one number a draw (v2.DrawCosts). A TD pair stays on one GPU, side by side; so do
    two pairs that lie side by side at home when the second starts where partner() says the first ends, since collate would
    link them too. base(index) -> the index of the frame a draw shows (v2.Pruned.base: a pruned step's draws carry numbers of
    a second range); without it an index is its own.

    most: no GPU gets more than this many times the rows of an even share (train.py --sort-buckets-cap), which bounds its
    memory. Where a step's linked pairs do not fit under it (a cap of nearly 1), that step takes the lowest cap that they
    fit. forced: the last GPU gets that many rows in every step, the step's longest ones, whatever they cost: the worst case
    for memory, to try before a run (OPI_TEST_FULL_BUCKET=1)."""
    GRID = 0.35        # the time of a padded place, real or not, over that of a real token (0.0189 and 0.0545 ms, V2.md 6c)
    ROW = 60.0         # what a row costs whatever its length: the experts' own rows, SigLIP's first picture

    def __init__(self, inner, per_step, rank=0, world=1, cost=None, partner=None, balance=False, group=2, most=1.5, base=None, forced=False):
        super().__init__(inner, per_step, rank, world)
        self.cost, self.partner, self.balance, self.group = cost, partner, bool(balance), int(group)
        if most < 1:
            raise ValueError(f"a cap of {most:g} times an even share leaves rows over")
        self.most, self.base, self.forced = int(most * (self.per_step // self.world)), base or int, bool(forced)

    def homes(self, cost):
        """The step's micro-batches without the flag: places in the step, in each micro-batch's own order."""
        n = self.per_step // self.world
        return even_shares(cost, self.world, self.group) if self.balance else [list(range(r * n, (r + 1) * n)) for r in range(self.world)]

    def shares(self, step):
        """(each GPU's places in the step, {place: (home micro-batch, place in it)}, costs, lengths)."""
        cost, length = self.cost.both(step)
        homes = self.homes(cost)
        home = {j: (p, at) for p, part in enumerate(homes) for at, j in enumerate(part)}
        units = []
        for part in homes:
            for k in range(0, len(part), self.group):
                pair = part[k:k + self.group]
                if k and self.partner is not None and self.partner(int(step[part[k - 1]][0])) == self.base(step[pair[0]][0]):
                    units[-1] = units[-1] + pair
                else:
                    units.append(pair)
        units.sort(key=lambda u: (max(length[j] for j in u), u[0]))
        at = self.cut(units, cost, length)
        return [[j for u in sorted(units[lo:hi]) for j in u] for lo, hi in zip(at, at[1:])], home, cost, length

    def cut(self, units, cost, length):
        """The runs' limits in the sorted units."""
        c, n, r = [sum(cost[j] for j in u) for u in units], [max(length[j] for j in u) for u in units], [len(u) for u in units]
        world, end = self.world, []
        if self.forced and world > 1:
            k = len(units)
            while k > world - 1 and sum(r[k - 1:]) <= self.most:
                k -= 1
            c, n, r, world, end = c[:k], n[:k], r[:k], world - 1, [len(units)]
        for most in itertools.count(self.most):
            try:
                runs = equal_runs(c, n, r, world, self.GRID, self.ROW, most) + end
                if most != self.most and not getattr(self, "warned_cap", False):     # once, so the log shows the cap was passed
                    self.warned_cap = True
                    print(f"WARNING --sort-buckets-cap: the linked pairs did not fit under {self.most} rows a GPU; a step gave one GPU up to {most} "
                          "(shown once)", flush=True)
                return runs
            except ValueError:
                if most >= sum(r):
                    raise

    def load(self, places, cost, length):
        """(the estimated cost of a GPU with these places, its places in the padded table, those that hold a token)."""
        slots = len(places) * max(length[j] for j in places)
        return sum(cost[j] for j in places) + self.GRID * slots + self.ROW * len(places), slots, sum(length[j] for j in places)

    def __iter__(self):
        it = iter(self.inner)
        while True:
            step = list(itertools.islice(it, self.per_step))
            if len(step) < self.per_step:
                return
            shares, home, *_ = self.shares(step)
            yield [(*step[j], *home[j]) for j in shares[self.rank]]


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
