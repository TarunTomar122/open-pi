"""What changes next, in one pass (train.py --jepa-future 1; V2.md, section 5n). In the place of the Wan latents and their flow
matching, 64 learned rows in the action expert predict how the frozen video encoder V-JEPA 2 will see the next two frames differ from
the current one, and the action tokens read those rows, in training and on the robot alike. The design follows FLARE (arXiv
2505.15659), with a target that is a change and rows that look at no action, but on the samples of --jepa-bidir.

  target          z = V-JEPA 2 ViT-L (Meta; MIT licence), frozen and outside the model, on one frame at a time, given twice to fill its
                  tubelet of two (as Meta's V-JEPA 2-AC does; a clip of three frames would lose the third without an error). Its 256
                  patch features of width 1,024 are normalised per patch (LayerNorm without weights) and averaged to --jepa-tokens (64:
                  8 x 8). The target is z(future) - z(now), so predicting 0 is copying the current frame. Only the training step and
                  validation run the encoder. The policy server never loads it, and it is never an input of the model: the pictures
                  reach the model through SigLIP 2 alone. --jepa-target-layer 12 takes z from an earlier layer, --jepa-steps 4,8 sets how
                  far ahead the two frames are on --v2-data bridge. --jepa-model apiantonio/vjepa2.1-vit-large-384 takes V-JEPA 2.1 in its place
                  (vjepa21.py), --jepa-compile and --jepa-async-stream only change how the encoder runs (V2.md, section 5q).
  rows            one learned query, a learned place in the grid and (--jepa-look 1) what the LM sees now in the row's own cell of the current
                  picture (JepaRows.look), in the slot of the clean Wan latent (vla.ActionExpert, n_clean). Without that look all 64 rows start
                  as the same vector but for a place of size 0.02, read the same average of the prefix and stay copies of each other (a mean
                  cosine of 0.99 after layer 21), while the change differs from cell to cell: nothing they say in common can explain it, and
                  the first A100 run stood at an FVU of 0.9998 after 2,950 steps (V2.md). They
                  read the LM's keys and values, behind the stop-gradient, and each other. Without --jepa-bidir they never read an action row: with
                  --flow-draws K the first draw's actions would reach the others through them. An MLP on their state after three
                  quarters of the layers (21 of 28) gives the change of both frames. Its last layer starts at zero.
  loss            the squared error over the squared size of the change, summed over a micro-batch, one ratio for each of the two frames: the
                  fraction of the change left unexplained (FVU). It is exactly 1 at step 0, and below 1 is better than a copy.
  route           the action rows read the rows' states in every layer, and the action loss trains the rows through it (no detach).
                  Each sample's route is open or closed: the open share grows from 0 to 85% over --jepa-action-warm-steps and stays
                  there, so that a policy without the rows stays trained and "hidden" in validation is a fair comparison.
  two ways        --jepa-bidir p (0: never, the default): in a share p of the samples that have actions, the rows also read the action rows, so they
                  predict what this action changes (prompted by TAPESTRY, arXiv 2610.36823, which trains on both together). They read the first
                  noise draw, at its own noise time, which is what they read in the server's Euler steps too. In these samples the draws
                  2 to K of --flow-draws read no row, as with a closed route: the first draw's actions would reach them through the rows.
                  The other samples stay as above, and the server serves that way unless --jepa-bidir-serve 1 asks for both.

Three more, each off by default (V2.md, section 5p). None of them adds anything to what the policy server runs.
  joint target    --jepa-joint s: a second head on the same rows predicts V-JEPA 2's features of [now, future] encoded together as one clip of two
                  frames, one clip for each future frame. The loss is (1 - s) x the change's + s x this one's (joint_terms).
  LM queries      --jepa-lm-queries w: rows of their own behind the LM's sequence predict the same targets from a middle-to-late LM layer, so this
                  loss trains the LM, the projector and SigLIP 2, which the rows in the expert cannot (LmQueries). The LM's tokens and the
                  experts never read them.
  clean actions   --jepa-clean-action p: in a share p of the samples with actions, the rows read a clean copy of the actions, and the actions read
                  no row (in place of --jepa-bidir's noisy ones). In --jepa-blind-text of those, the rows and the copy see no instruction.

Nothing of a future frame can reach an action: the rows are a function of the LM's prefix (current and past pictures, instruction,
state) and, with --jepa-bidir, of the noisy actions that read them; with --jepa-clean-action also of the clean ones, in samples whose
actions read no row. The targets enter in VLA.flow_terms and lm_terms only, after the passes, for the loss.
"""
from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# The encoders we have checked: the pinned revision, the feature width, the licence on the Hub (read 29 December 2026).
# ViT-L: 325,971,328 weights in the file, 303,885,312 of them the encoder's (0.61 GB in bfloat16); the rest is V-JEPA's own
# predictor, which we do not load onto the GPU.
# side: the encoder's picture (none: SIDE). V-JEPA 2.1 (vjepa21.py): Meta publishes it as a 5.2 GB training checkpoint alone; this file is a copy of its encoder in
# safetensors, 303,886,336 weights (0.61 GB), checked against Meta's own (V2.md, section 5q; licence read 30 December 2026).
MODELS = {"facebook/vjepa2-vitl-fpc64-256": dict(revision="b3c1679b7c34d3255ef3547f27c7b226aefab26f", dim=1024, licence="mit"),
          "apiantonio/vjepa2.1-vit-large-384": dict(revision="d6cfdbdd818754f22eaa72e5320d97724765f099", dim=1024, licence="mit", version="2.1", side=384)}
DEFAULT_MODEL = "facebook/vjepa2-vitl-fpc64-256"
SIDE, GRID = 256, 16                      # the picture, and V-JEPA 2's grid of patches on it
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)       # its video processor's
OPEN = 0.85                               # the share of the samples whose actions read the rows, after the warm-up
HUMAN = frozenset(("ssv2", "egodex", "human1m_real", "human1m_studio", "epic_kitchens", "holoassist"))          # the human video sources (v2_frames.MIX_GROUPS)
N_FUTURE = 2                              # the loader's future frames (load_options: 0.8 and 1.6 s; human video 0.6 and 1.2 s)
TINY_DIM = 48
LAYERS = 24                               # the encoder's
KEYS = ("jepa_sum", *(f"jepa_{k}{f}" for k in ("num", "den", "num_moving", "den_moving") for f in range(N_FUTURE)), "jepa_cells", "jepa_frames", "jepa_beat",
        "jepa_flow_open", "jepa_n_open", "jepa_flow_closed", "jepa_n_closed", *(f"jepa_{k}_bidir{f}" for k in ("num", "den") for f in range(N_FUTURE)),
        "jepa_flow_bidir", "jepa_n_bidir")          # what terms() adds up
JOINT_KEYS = ("jepa_joint_sum", "jepa_joint_n", "jepa_joint_cos", "jepa_joint_copy_cos")                 # joint_terms()
CLEAN_KEYS = tuple(f"jepa_{k}_clean{f}" for k in ("num", "den") for f in range(N_FUTURE))                  # terms(), with --jepa-clean-action
CAP_KEYS = ("jepa_capped", "jepa_capped_human", "jepa_human_frames")                                      # terms(), with --jepa-sample-cap
OF_SAMPLES = ("jepa_delta", "jepa_both", "jepa_now", "jepa_human", "jepa_cap_human")                      # what lm_terms() reads of a batch sample by sample: Picked takes its own out of them
LM_KEYS = ("jepa_lm_sum", "jepa_lm_n", "jepa_lm_frames", *(f"jepa_lm_{k}{m}{f}" for k in ("num", "den") for m in ("", "_moving", "_hidden", "_seen") for f in range(N_FUTURE)))    # lm_terms()


def side_of(model, side=0) -> int:
    """The picture that the encoder gets: side (--jepa-side), or the size it was published for."""
    own = MODELS.get(model, {}).get("side", SIDE)
    if side and side != own and (own == SIDE or side != SIDE):
        raise ValueError(f"--jepa-side {side}: {model} takes pictures of {own}" + (f" or {SIDE}" if own != SIDE else " alone"))
    return side or own


def check_tokens(n, model=None, side=0) -> int:
    """The side of the grid of n tokens a frame. model, side: also one that divides this encoder's own grid (V-JEPA 2.1's 24 x 24 at 384: not 256)."""
    own = side_of(model, side) // (SIDE // GRID)
    g = math.isqrt(int(n)) if int(n) > 0 else 0
    if g and g * g == int(n) and not GRID % g and own % g:
        raise ValueError(f"--jepa-tokens {n}: 1, 4, 16 or 64 with {model}, whose grid is {own} x {own} at {side_of(model, side)} pixels")
    if g * g != int(n) or not g or GRID % g:
        raise ValueError(f"--jepa-tokens {n}: 1, 4, 16, 64 or 256, a square grid that divides V-JEPA 2's {GRID} x {GRID}")
    return g


def keys(a) -> tuple:
    """What a step of the run a adds up for the log."""
    return KEYS + (JOINT_KEYS if a.jepa_joint else ()) + (CLEAN_KEYS if a.jepa_clean_action else ()) + (CAP_KEYS if a.jepa_sample_cap else ()) + (LM_KEYS if a.jepa_lm_queries else ())


def settings(a) -> dict | None:
    """What shapes the model, from train.py's arguments or a checkpoint's "args"; None without the future predictor (also every
    checkpoint from before it)."""
    a = a if isinstance(a, dict) else vars(a)
    if not a.get("jepa_future"):
        return None
    return dict(tokens=int(a.get("jepa_tokens") or OFF["jepa_tokens"]), dim=TINY_DIM if a.get("tiny") else MODELS[a["jepa_model"]]["dim"],
                look=bool(a.get("jepa_look")),          # none: a checkpoint from before 29 Dec (evening), whose rows are blind
                **(dict(joint=True) if a.get("jepa_joint") else {}),
                **(dict(grasp=int(a.get("act_dim") or 7)) if a.get("grasp_event_weight") else {}),          # --grasp-event-weight (frontier.py)
                **(dict(lm=dict(layer=int(a.get("jepa_lm_layer") or OFF["jepa_lm_layer"]))) if a.get("jepa_lm_queries") else {}))


# ---------- The frozen target encoder ----------
def tiny_config(layers=2):
    from transformers import VJEPA2Config
    return VJEPA2Config(hidden_size=TINY_DIM, num_attention_heads=2, num_hidden_layers=layers, mlp_ratio=2, crop_size=SIDE, patch_size=SIDE // GRID,
                        tubelet_size=2, frames_per_clip=2, pred_hidden_size=24, pred_num_attention_heads=2, pred_num_hidden_layers=1)


def fetch(model):
    from huggingface_hub import snapshot_download
    snapshot_download(model, revision=MODELS[model]["revision"], allow_patterns=["config.json", "model.safetensors"])


def compiling():
    """PyTorch's own lock around all that torch.compile does. With --jepa-prefetch the feed's thread runs the compiled encoder while the main thread compiles the model
    in the first steps, and now and then the encoder's checks then failed for a moment: the same numbers, but the encoder compiled once more each time, and after a few
    times it would have run uncompiled. Under the lock the encoder waits for the compiler (tests/test_4b_master_stack.py). Free when nothing compiles."""
    from torch._dynamo import convert_frame
    return getattr(convert_frame, "compile_lock", None) or nullcontext()


class JepaEncoder:
    """encoder(frames) -> [N, tokens, dim] float32: z. frames: uint8 [N, 256, 256, 3], each given twice, or clips of two [N, 2, 256, 256, 3]
    (--jepa-joint). A plain object and no module, so no weight of
    it is the model's, is trained or gets into a checkpoint. bfloat16 on a GPU (what V-JEPA 2 was trained in), float32 on the CPU.
    layer (--jepa-target-layer): the features after that many of the encoder's layers, in every kind of clip alike; the later layers and the last
    norm are dropped, so they cost no time and no GPU memory. 0: after all of them and the last norm.
    side (--jepa-side): the encoder's picture, to which every frame is scaled; its patches are averaged to the same tokens. 0: the size it was published for.
    compiled (--jepa-compile): through torch.compile, if that works here and agrees with the plain encoder; else the plain one, with a line that says so."""

    def __init__(self, model, tokens, device, tiny=False, chunk=64, layer=0, side=0, compiled=False):
        from transformers import VJEPA2Model
        new = MODELS.get(model, {}).get("version") == "2.1"
        self.grid, self.device, self.chunk = check_tokens(tokens, model, side), torch.device(device), int(chunk)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.side = side_of(model, side)
        self.patches = self.side // (SIDE // GRID)
        if new:
            import vjepa21
            if tiny:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(77)
                    net = vjepa21.Encoder(TINY_DIM, 2, LAYERS if layer else 2, 2)
                    nn.init.normal_(net.kind, std=0.02)
                self.name = "a tiny random V-JEPA 2.1"
            else:
                rev = MODELS[model]["revision"]
                net, self.name = vjepa21.load(model, rev, self.dtype, **MODELS[model].get("shape", {})), f"{model} @ {rev[:8]}"
            self.name += f", pictures of {self.side}"
        elif tiny:                        # fixed random weights, whatever the run's seed
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(77)
                net = VJEPA2Model._from_config(tiny_config(**(dict(layers=LAYERS) if layer else {})), attn_implementation="sdpa")
            self.name = "a tiny random V-JEPA 2"
        else:
            rev = MODELS[model]["revision"]
            net, info = VJEPA2Model.from_pretrained(model, revision=rev, dtype=self.dtype, attn_implementation="sdpa", output_loading_info=True)
            bad = {k: v for k, v in info.items() if k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") and v}
            if bad:
                raise RuntimeError(f"{model} did not load cleanly: {bad}")
            self.name = f"{model} @ {rev[:8]}"
        if not new:
            c = net.config
            if (c.crop_size, c.crop_size // c.patch_size, c.tubelet_size) != (SIDE, GRID, 2):
                raise RuntimeError(f"{self.name}: pictures of {c.crop_size}, patches of {c.patch_size}, tubelets of {c.tubelet_size}, not 256, 16 and 2")
            net = net.encoder
        if layer:                         # no last norm: it belongs to the last layer, and __call__ gives every patch its own
            n = len(net.layer)
            if not 0 < layer < n:
                raise ValueError(f"--jepa-target-layer {layer}: 1 to {n - 1}, or 0 for the last of the {n}")
            net.layer, net.layernorm = net.layer[:layer], nn.Identity()
            self.name += f", layer {layer} of {n}"
        self.net = net.to(self.device, self.dtype).eval().requires_grad_(False)
        self.mean, self.std = (torch.tensor(t, device=self.device)[:, None, None] for t in (MEAN, STD))      # here once: each copy waits for the GPU
        self.clips = torch.tensor(CLIPS, device=self.device)
        self.dim, self.params = self.net.dim if new else c.hidden_size, sum(p.numel() for p in self.net.parameters())
        self.fast = None                  # the compiled encoder
        if compiled:
            self.turn_on_compile()

    def turn_on_compile(self):
        """--jepa-compile: the encoder through torch.compile, checked here on made-up pictures, so that a run meets the wait and any trouble at its start.
        Compiled code joins operations and so rounds otherwise. In bfloat16 the encoder itself is a few percent off float32, so the check is that the compiled one is no
        further off than the plain one, but for a margin."""
        g = torch.Generator().manual_seed(0)
        x = F.interpolate(torch.randn(6, 3, 16, 16, generator=g), size=(self.side, self.side), mode="bilinear").unflatten(0, (3, 2)).to(self.device)
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            exact = self.net.float()(pixel_values_videos=x).last_hidden_state
            self.net.to(self.dtype)       # the same weights again: float32 holds every bfloat16 number
            x = x.to(self.dtype)
            far = lambda got, n: float((got.float() - exact[:n]).norm() / exact[:n].norm())
            plain = far(self.run(x), 3)
            self.fast = torch.compile(self.net, mode="default", dynamic=True)
            for n in (3, 2, 1):           # the first size alone, then any size, then a single clip: no other graph is made later
                off = far(self.run(x[:n].clone()), n)
                if self.fast is not None and not off <= 1.5 * plain + 1e-3:
                    self.give_up(f"its features are {off:.3g} off the float32 encoder's, the plain one's {plain:.3g}")
                if self.fast is None:
                    return
        self.name += ", compiled"

    def give_up(self, why):
        self.fast = None
        self.name = self.name.removesuffix(", compiled")
        print(f"--jepa-compile: {why}; the plain encoder runs from here", flush=True)

    def run(self, x):
        if self.fast is not None:
            try:
                with compiling():
                    return self.fast(pixel_values_videos=x.contiguous()).last_hidden_state      # one layout in memory, or each would be compiled anew
            except torch.OutOfMemoryError:
                raise
            except Exception as e:        # a shape that does not compile, a missing compiler
                self.give_up(f"{type(e).__name__}: {(str(e).splitlines() or ['no message'])[0]}")
        return self.net(pixel_values_videos=x).last_hidden_state

    def describe(self) -> str:
        return (f"{self.name} ({self.params / 1e6:.0f}M frozen weights, {self.params * (2 if self.dtype == torch.bfloat16 else 4) / 1e9:.2f} GB, "
                f"{str(self.dtype).removeprefix('torch.')})")

    @torch.no_grad()
    def features(self, frames):
        """The encoder's own output for one chunk, or what its --jepa-target-layer gives: [N, patches, dim], 256 of them, or 576 from V-JEPA 2.1 at 384."""
        if frames.dtype != torch.uint8 or tuple(frames.shape[-3:]) != (SIDE, SIDE, 3) or frames.dim() not in (4, 5) or frames.dim() == 5 and frames.shape[1] != 2:
            raise ValueError(f"V-JEPA 2 takes uint8 frames of {SIDE} x {SIDE} x 3, got {tuple(frames.shape)} {frames.dtype}")
        x = frames.to(self.device).movedim(-1, -3).float() / 255
        if self.side != SIDE:             # the loader's frames are 256 x 256 (Meta's own evaluations scale bilinearly too)
            x = F.interpolate(x.flatten(0, -4), size=(self.side, self.side), mode="bilinear", align_corners=False).unflatten(0, x.shape[:-3])
        x = ((x - self.mean) / self.std).to(self.dtype)
        with torch.autocast(self.device.type, enabled=False):
            return self.run(x if x.dim() == 5 else x[:, None].expand(-1, 2, -1, -1, -1))

    @torch.no_grad()
    def __call__(self, frames):
        out = []
        for part in frames.split(self.chunk):
            z = self.features(part).float()
            z = F.layer_norm(z, (z.shape[-1],)).transpose(1, 2).unflatten(2, (self.patches, self.patches))
            out.append(F.avg_pool2d(z, self.patches // self.grid).flatten(2).transpose(1, 2))
        return torch.cat(out)


# ---------- The encoder beside the step (--jepa-async-stream) ----------
class Awaited:
    """A tensor that another CUDA stream is still making. It goes into the batch in the tensor's place and is no tensor itself, so code that would read it too early
    fails instead of reading half of it. ready() gives the tensor."""

    def __init__(self, x, event):
        self.x, self.event = x, event

    def take(self):
        here = torch.cuda.current_stream(self.x.device)
        here.wait_event(self.event)           # the GPU waits, not the CPU
        self.x.record_stream(here)            # its memory is free again only after this stream's work on it
        return self.x


def ready(x):
    """A target of the batch, for the kernels that follow on this stream."""
    return x.take() if isinstance(x, Awaited) else x


class Beside:
    """A CUDA stream of its own for the frozen encoder. It starts once the step's stream has done what it was given (the frames are there), and runs beside what the step is
    given next; the loss waits for it (ready). The kernels and their inputs are the same, so the numbers are too."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(self.device)

    def __call__(self, make, *reads):
        """make() -> tensors, on this stream, as Awaited ones. reads: the tensors of the step's stream that it reads."""
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            out = make()
        for x in reads:
            if x.is_cuda:
                x.record_stream(self.stream)
        event = self.stream.record_event()
        return [None if x is None else Awaited(x, event) for x in out]


def beside(a, device):
    """The stream of --jepa-async-stream 1, None without it or without a GPU."""
    return Beside(device) if a.jepa_async_stream and torch.device(device).type == "cuda" else None


# ---------- The batch ----------
class FrameTargets:
    """In the place of the latent cache: the v2 loader brings its future frames when it is handed one (v2_frames.build_mix). It holds no
    episode's latents."""

    def __contains__(self, ep):
        return False


def steps_of(text) -> tuple:
    """--jepa-steps as numbers: () for none, else N_FUTURE growing steps."""
    try:
        steps = tuple(int(x) for x in text.split(",")) if text else ()
    except ValueError:
        steps = (0,)
    if steps and (len(steps) != N_FUTURE or steps[0] < 1 or any(x >= y for x, y in zip(steps, steps[1:]))):
        raise ValueError(f"--jepa-steps {text}: {N_FUTURE} growing whole numbers of steps, such as 4,8")
    return steps


def as_frames(src, steps=()):
    """Bridge on its own (--v2-data bridge) reads its future frames too, with the crop and jitter of the model's picture. steps (--jepa-steps): how
    many steps ahead; none: the loader's own 5 and 10."""
    if type(src).__name__ == "BridgeV2Source":
        src.video = "frames"
        if steps:
            src.f.future = tuple(steps)
    return src


def frame_ok(b):
    """[B, frames] the future frames that count: of a sample with a video target (never a failure, a value-only sample or one with a wrong
    instruction: v2.v2_example), inside its episode (video_valid)."""
    if "has_video" not in b:
        raise RuntimeError("--jepa-future: this batch says nothing about future frames (has_video)")
    has = b["has_video"].bool()[:, None].expand(-1, N_FUTURE)
    return has & b["video_valid"].bool() if "video_valid" in b else has


def lm_ok(b):
    """[B, frames] the same for --jepa-lm-queries. A wrong instruction has no target there either (frame_ok), and here it is looked up once
    more: this loss trains the LM."""
    return frame_ok(b) & ~b["v_neg"].bool()[:, None] if "v_neg" in b else frame_ok(b)


def is_human(source) -> bool:
    """Whether a batch's source is human video; "<source>+reason" is the same source's labelled rows."""
    return source.split("+")[0] in HUMAN


def count(bs, ok=frame_ok, human=None) -> float:
    """The ratios that a step's loss is the mean of: one for each micro-batch and future frame with a target (ok: lm_ok for the LM's). human
    (--jepa-human-weight): what balanced() divides by instead, the future frames with a target, those of human video times that weight."""
    if human is not None:
        return float(sum(torch.where(human_rows(b), float(human), 1.0) @ ok(b).sum(1).cpu().float() for b in bs))
    return float(sum(int(ok(b).any(0).sum()) for b in bs))


def frames_by_kind(bs, ok=frame_ok) -> list[float]:
    """This GPU's future frames with a target in a step: of the robots for each future frame, then of human video. What whole_count() and Whole take once
    they are added up over the GPUs (--jepa-global-denom)."""
    n = sum(torch.stack([ok(b).cpu()[human_rows(b) == h].sum(0) for h in (False, True)]) for b in bs)
    return n.flatten().tolist()


def whole_count(n, human=None) -> float:
    """count() of a whole step from frames_by_kind()'s numbers, added up over the GPUs: one ratio for each future frame that any sample has, whatever the
    micro-batches are; with --jepa-human-weight the frames themselves, as in count()."""
    robots, people = n[:N_FUTURE], n[N_FUTURE:]
    return float(sum(x + y > 0 for x, y in zip(robots, people)) if human is None else sum(robots) + human * sum(people))


class Whole:
    """--jepa-global-denom 1, for one of a step's losses: what its ratios divide by, over the samples of the whole step on all GPUs and not those of one micro-batch. So
    the loss is the same however the step's draws are shared out (--balance-ranks, --lm-nograd-split's prices, --micro-batch, the number of GPUs). No gradient.
      n [2, frames]           the future frames with a target, of the robots and of human video
      den, cap {what: [2, frames]}   the squared size of their change ("change") and joint_terms()'s size ("joint"), after --jepa-sample-cap, and that
                              cap, of each group's median over the step (None without the flag)
    kind [samples, frames]: 1 a robot's with a target, 2 human video's, 0 none. size {what: [samples, frames]}. cells: the numbers in one sample's frame."""

    def __init__(self, kind, size, cells, cap=0.0):
        part = torch.stack([kind == 1, kind == 2])
        self.n, self.den, self.cap = part.sum(1).float(), {}, {}
        for what, x in size.items():
            x = torch.where(part, x, 0.0)
            self.cap[what] = most = cap_of(x, part, cells, cap, 1) if cap else None
            self.den[what] = (x if most is None else torch.minimum(x, most[:, None])).sum(1)

    def of(self, group, what):
        """(den, n) [frames] of the robots (0), of human video (1) or of both (None)."""
        both = lambda x: x.sum(0) if group is None else x[group]
        return both(self.den[what]), both(self.n)


def over_step(bs, dist, slots, cap=0.0) -> dict:
    """--jepa-global-denom: {"jepa_whole": the rows' Whole, "jepa_lm_whole": that of --jepa-lm-queries}, to go into each of this GPU's micro-batches bs (on the
    device, with_targets). One all-reduce of a small table, a line for each of the step's samples; the medians of --jepa-sample-cap need every sample's size and not a
    sum. It stays on the GPU, so nothing waits for it there. slots: a place for each sample that one GPU can have, the whole batch, since
    --sort-buckets gives them unequal numbers."""
    with torch.no_grad():
        lines = []
        for b in bs:
            human = human_rows(b).to(b["jepa_ok"].device)[:, None]
            delta, both = ready(b["jepa_delta"]).float(), ready(b["jepa_both"]).float() if "jepa_both" in b else None
            kind = [torch.where(ok, 1.0 + human, 0.0) for ok in (b["jepa_ok"], lm_ok(b))]
            lines.append(torch.stack([*kind, delta.pow(2).sum((2, 3)), *([] if both is None else [joint_size(both).sum(2)])], -1).float())
        mine = torch.cat(lines)
        table = mine.new_zeros(dist.world, slots, *mine.shape[1:])
        table[dist.rank, :len(mine)] = mine
        table = dist.add(table).flatten(0, 1)
        size = dict(zip(("change", "joint"), table[..., 2:].unbind(-1)))
        return {k: Whole(table[..., i], size, delta.shape[2] * delta.shape[3], cap) for i, k in enumerate(("jepa_whole", "jepa_lm_whole"))}


def human_rows(b):
    """[B], on the CPU: the samples of human video."""
    return torch.tensor([is_human(s) for s in b["source"]], dtype=torch.bool)


def balanced(b, ok, loss, whole=None):
    """A micro-batch's loss, added over the future frames with a target. loss(ok, group) -> [frames]: a ratio over the samples of ok, which are all (group None), the
    robots' (0) or human video's (1).
    Without --jepa-human-weight, one ratio over all samples. The squared errors of all of them are pooled in it, so a sample weighs as much as its picture
    changes, and in human video the camera turns with the head: at --jepa-target-layer 12 its change has about 3.5 times the robots' size (V2.md, 5p).
    With it (b["jepa_human"], b["jepa_human_weight"]) the robots and human video have a ratio each, and each counts for its number of samples,
    human video's times the weight. Either way a prediction of no change scores 1 once it is divided by count().
    whole (Whole, --jepa-global-denom 1): loss() divides by the step's sums, so this is the micro-batch's part of the step's ratios, a group counts for its samples in
    the whole step, and what it is divided by is whole_count()."""
    if "jepa_human" not in b:
        return loss(ok, None).sum()
    human = b["jepa_human"].to(ok.device)[:, None]
    parts = ((ok & ~human, 1.0), (ok & human, float(b["jepa_human_weight"])))
    return sum(w * ((part.sum(0).float() if whole is None else whole.n[g]) * loss(part, g)).sum() for g, (part, w) in enumerate(parts))


def ratios(b, ok, whole=None):
    """What balanced()'s sum is to be divided by for this micro-batch alone: count()'s number for it. whole: its part of whole_count(), for the sums of the log."""
    if whole is None:
        return balanced(b, ok, lambda part, group: part.any(0).float())
    if "jepa_human" not in b:
        return (ok.sum(0).float() / whole.n.sum(0).clamp(min=1)).sum()
    return torch.where(b["jepa_human"].to(ok.device), float(b["jepa_human_weight"]), 1.0) @ ok.sum(1).float()


def pooled(num, size, part, each, whole=None, group=None, what="change"):
    """[frames] explained() over the samples of part: their errors num over the sizes of their changes, both [B, frames, tokens]; each: the numbers in one sample's
    frame. whole: over those of the whole step."""
    w = part[..., None]
    den, n = ((size * w).sum((0, 2)), part.sum(0).float()) if whole is None else whole.of(group, what)
    return explained((num * w).sum((0, 2)), den, n * each)


def cap_of(energy, part, cells, cap, dim):
    """[..., frames] cap times the median of energy over the samples of part (along dim), which is taken as the floor of explained() at least."""
    median = energy.masked_fill(~part, float("nan")).nanmedian(dim).values.nan_to_num(0.0)          # NaN: no sample of the group has this frame
    return float(cap) * median.clamp(min=1e-3 * cells)


def sample_cap(b, ok, size, cells, cap=None):
    """[B, frames] what --jepa-sample-cap multiplies a sample's squared error and the squared size of its change with, or None without the flag: 1, or
    what brings a change above b["jepa_cap"] times the median of its group (robots, human video) in this micro-batch down to that. A copy of now
    still scores 1. The median is the lower one of an even number, so of two samples the larger can be cut. It is taken as the floor of
    explained() at least (cells: the numbers in one sample's frame), so that a group that mostly stands still does not cut its moving samples to 0.
    size [B, frames, tokens], 0 where nothing counts. No gradient. cap [2, frames] (Whole.cap): the two groups' largest sizes, from medians over the whole step."""
    if "jepa_cap" not in b:
        return None
    energy, human = size.detach().sum(2), b["jepa_cap_human"].to(ok.device)[:, None]
    k = torch.ones_like(energy)
    for g, part in enumerate((ok & ~human, ok & human)):
        most = cap_of(energy, part, cells, b["jepa_cap"], 0) if cap is None else cap[g]
        k = torch.where(part & (energy > most), most / energy.clamp(min=1e-12), k)
    return k


def keep_sources(b, name, err, size, at=None):
    """For --source-losses: each sample's squared error over the squared size of its change, for each future frame, so that a source's FVU is the
    ratio of its sums. err, size [B, frames, tokens], 0 where nothing counts. at: the samples they belong to (None: all)."""
    if "rows" in b:
        import vla as V
        for f in range(N_FUTURE):
            V.keep_rows(b, f"{name}{f}", err[:, f].sum(1), size[:, f].sum(1), at)


CLIPS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2))          # --jepa-joint: every frame twice, as without it, then now with each future frame


def targets(frames, rows, n, enc, joint=False):
    """What with_targets puts into a batch of n samples, from its frames [samples with frames, 1 + N_FUTURE, ...] and the samples they belong to: jepa_delta and, with
    joint, jepa_both and jepa_now (else None)."""
    m, k = frames.shape[:2]
    rows = rows.to(enc.device)
    if joint:
        clips = enc.clips if enc.clips.device == frames.device else enc.clips.to(frames.device)
        z = enc(frames[:, clips].flatten(0, 1)).unflatten(0, (m, len(CLIPS)))
    else:
        z = enc(frames.flatten(0, 1)).unflatten(0, (m, k))
    delta = torch.zeros(n, N_FUTURE, enc.grid ** 2, enc.dim, device=enc.device)
    delta[rows] = z[:, 1:k] - z[:, :1]
    if not joint:
        return delta, None, None
    both, now = torch.zeros_like(delta), torch.zeros_like(delta[:, :1])
    both[rows], now[rows] = z[:, k:], z[:, :1]
    return delta, both, now


def with_targets(b, enc, joint=False, stream=None) -> dict:
    """The batch with jepa_delta [B, frames, tokens, dim], each future frame's z minus the current frame's (the model's own picture, under the
    same crop and jitter), and jepa_ok (frame_ok), in the place of its frames. No graph. joint (--jepa-joint): also jepa_both [B, frames,
    tokens, dim], the z of the two-frame clips [now, future frame], and jepa_now [B, 1, tokens, dim], the current frame's own; the encoder
    takes the five clips of every sample in one call. stream (Beside): the encoder runs there, and the three are Awaited."""
    b = dict(b)
    frames, rows = b.pop("video_frames", None), b.pop("video_rows", None)
    for k in ("latents", "video_stats"):
        b.pop(k, None)
    ok, n = frame_ok(b), len(b["ids"])
    if frames is not None:
        if frames.shape[1] != 1 + N_FUTURE:
            raise ValueError(f"--jepa-future predicts {N_FUTURE} future frames, the loader brings {frames.shape[1] - 1}")
        make = lambda: targets(frames, rows, n, enc, joint)
        delta, both, now = make() if stream is None else stream(make, frames, rows)
    elif bool(ok.any()):
        raise RuntimeError("--jepa-future: samples with a video target and no frames")
    else:
        delta = torch.zeros(n, N_FUTURE, enc.grid ** 2, enc.dim, device=enc.device)
        both, now = (torch.zeros_like(delta), torch.zeros_like(delta[:, :1])) if joint else (None, None)
    return dict(b, jepa_delta=delta, jepa_ok=ok, **(dict(jepa_both=both, jepa_now=now) if joint else {}))


def open_share(step, warm) -> float:
    return OPEN * min(1.0, max(step, 0) / warm) if warm else OPEN


def flags(values, b):
    """A yes or no for each sample, beside b's own tensors. The copy does not wait for the GPU, as torch.tensor(..., device=) does."""
    import vla as V
    return V.up(torch.as_tensor(np.asarray(values, bool)), b["ids"].device)


def open_rows(b, step, warm, seed, start=0):
    """[B] which samples' actions read the rows at this step (start: the step their share grows from, first_step). Drawn from the sample's own
    number and the step: the same after a resume and on any number of GPUs, and no other draw of the run moves."""
    index = b.get("host", b)["index"].tolist()
    u = [np.random.default_rng((seed, 5021, step, int(i))).random() for i in index]
    return flags([x < open_share(step - start, warm) for x in u], b)


def bidir_rows(b, step, share, seed):
    """[B] which samples' rows read the actions at this step (--jepa-bidir): a share of those that have actions. Of human video, a failure or a wrong
    instruction there is no action to read. Drawn as open_rows, from a stream of its own."""
    index = b.get("host", b)["index"].tolist()
    u = [np.random.default_rng((seed, 5023, step, int(i))).random() for i in index]
    return flags([x < share for x in u], b) & b["action_mask"].bool().any(1)


def clean_rows(b, step, share, blind, seed) -> dict:
    """--jepa-clean-action: jepa_clean [B], which samples' rows read the clean copy of their actions at this step, a share of those that have
    actions; jepa_blind [B], which of them hide the instruction from the rows and the copy; and jepa_open without them: their actions read no
    row. Drawn as open_rows, from a stream of its own. So the other samples read the rows as often as without the flag, OPEN of them, and all the
    samples with actions together (1 - share) x OPEN."""
    index = b.get("host", b)["index"].tolist()
    u = np.array([np.random.default_rng((seed, 5029, step, int(i))).random(2) for i in index]).reshape(-1, 2)
    on = flags(u[:, 0] < share, b) & b["action_mask"].bool().any(1)
    return dict(jepa_clean=on, jepa_blind=on & flags(u[:, 1] < blind, b), jepa_open=b["jepa_open"] & ~on)


def hidden_fast(b, step, share, seed):
    """[B] the samples whose LM queries do not read the FAST tokens at this step (--jepa-lm-hide-fast)."""
    index = b.get("host", b)["index"].tolist()
    u = [np.random.default_rng((seed, 5027, step, int(i))).random() for i in index]
    return flags([x < share for x in u], b)


def ramp(step, start, warm) -> float:
    """From 1 / warm at step `start` to 1."""
    return min(1.0, (step - start + 1) / warm) if warm else 1.0


def joint_share(a, step) -> float:
    """--jepa-joint at this step: it grows from 0 over --jepa-action-warm-steps, from step 0 or from the resume that added the head."""
    return a.jepa_joint * ramp(step, a.jepa_joint_from, a.jepa_action_warm_steps) if a.jepa_joint else 0.0


def lm_weight(a, step) -> float:
    """--jepa-lm-queries at this step: it grows from 0 over --jepa-lm-warmup, from step 0 or from the resume that added the queries."""
    return a.jepa_lm_queries * ramp(step, a.jepa_lm_from, a.jepa_lm_warmup) if a.jepa_lm_queries else 0.0


# ---------- The part that trains ----------
def explained(num, den, cells):
    """num / den for each future frame, 0 where nothing counts. The floor keeps a batch of frames that stand still from dividing by 0."""
    return num / torch.maximum(den, 1e-3 * cells.clamp(min=1))


def own_cells(v, is_img, n_image, grid):
    """[B, grid^2, kv heads x D] what an LM layer holds at the current picture's tokens (its values v [B, L, kv heads, D]), averaged to a grid x grid
    of cells over the picture, each of unit size. is_img [B, L]: the picture tokens. The current picture is the last n_image tokens of their first
    run, which starts at place 1: the past frames come before it in that run (v2.v2_example), and a wrist view has a run of its own behind it."""
    first = is_img[:, 1:].long().cumprod(1).sum(1) - n_image + 1
    at = first[:, None] + torch.arange(n_image, device=is_img.device)
    side = math.isqrt(n_image)
    x = v.flatten(2).gather(1, at.to(v.device)[..., None].expand(-1, -1, v.shape[2] * v.shape[3])).float()
    x = F.adaptive_avg_pool2d(x.transpose(1, 2).unflatten(2, (side, side)), grid).flatten(2).transpose(1, 2)
    return F.rms_norm(x, (x.shape[-1],))


class JepaRows(nn.Module):
    def __init__(self, width, n_layers, tokens=64, dim=1024, look=False, look_dim=None, joint=False, grasp=0):
        super().__init__()
        check_tokens(tokens)
        self.tokens, self.dim, self.layer = int(tokens), int(dim), max(1, round(0.75 * n_layers))
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.place = nn.Parameter(torch.randn(self.tokens, width) * 0.02)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.head = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, N_FUTURE * self.dim))
        nn.init.normal_(self.head[0].weight, std=0.02)
        nn.init.zeros_(self.head[0].bias)
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)
        self.look = None
        if look:                               # last, so that every weight above starts as without it; its output has unit size, as the expert's states
            self.look = nn.Linear(look_dim, width)
            nn.init.normal_(self.look.weight, std=look_dim ** -0.5)
            nn.init.zeros_(self.look.bias)
        self.joint = None
        if joint:                              # after all the others, for the same reason. Its last layer does not start at zero: a cosine has no slope there
            self.joint = nn.Sequential(nn.RMSNorm(width, eps=1e-6), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, N_FUTURE * self.dim))
            for m in (self.joint[1], self.joint[3]):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.grasp = None
        if grasp:                              # last of all. --grasp-event-weight: how many action slots its head predicts; only training runs it
            from frontier import GraspHead
            self.grasp = GraspHead(width, grasp)

    def rows(self, act_pos, is_open=None, keep=None, given=None, cells=None, two_way=None) -> dict:
        """What ActionExpert.forward takes as `video`: these rows in the clean frame's slot, all at the place after the last action. cells: own_cells
        of the LM's first layer, for a model with a look. two_way [B]: the samples whose rows read the actions (None: none)."""
        B = act_pos.shape[0]
        x = (self.query + self.place).expand(B, -1, -1)
        if self.look is not None:
            x = x + self.look(cells)
        return dict(x=x, pos=(act_pos[:, -1:] + 1).expand(B, self.tokens), mod=lambda i, more=0: None,
                    keep=(self.layer,) if keep is None else keep, n_clean=self.tokens, clean_ok=is_open, given=given, reads_actions=two_way)

    def predict(self, feats):
        """[B, frames, tokens, dim] the predicted change, from the rows' states."""
        return self.head(self.norm(feats[self.layer])).float().unflatten(-1, (N_FUTURE, self.dim)).transpose(1, 2)

    def predict_joint(self, feats):
        """[B, frames, tokens, dim] what V-JEPA 2 makes of now and each future frame as one clip (--jepa-joint)."""
        return self.joint(feats[self.layer]).float().unflatten(-1, (N_FUTURE, self.dim)).transpose(1, 2)

    def predict_grasp(self, feats):
        """[B, action slots] how far the arm moves until its gripper next changes (--grasp-event-weight; frontier.py)."""
        return self.grasp(feats[self.layer])

    def terms(self, pred, b, flow=None, flow_n=None) -> dict:
        """jepa_sum: the micro-batch's FVU, added over the frames with a target (count() is their number); with b["jepa_whole"] (--jepa-global-denom) its part of the step's. For the log: the squared errors and
        the changes behind it, for all cells and for the fifth of each frame's cells that changes most (moving); the frames predicted better
        than a copy (beat); and the action loss (flow, flow_n [B]) apart for the samples whose actions read the rows and the others. The
        two-way samples of --jepa-bidir have both apart (bidir), and are in neither of the last two. Those of --jepa-clean-action have their
        prediction apart (clean); their actions read no row, so their action loss is with the others' (closed)."""
        ok, delta = b["jepa_ok"], ready(b["jepa_delta"]).float()
        w = ok[..., None].float()
        err, size = (pred - delta).pow(2).sum(-1) * w, delta.pow(2).sum(-1) * w                  # [B, frames, tokens]
        cells = ok.sum(0).float() * self.tokens * self.dim
        each, whole = self.tokens * self.dim, b.get("jepa_whole")
        k = sample_cap(b, ok, size, each, whole and whole.cap["change"])
        pair = (err, size) if k is None else (err * k[..., None], size * k[..., None])
        out = dict(jepa_sum=balanced(b, ok, lambda part, group: pooled(*pair, part, each, whole, group), whole))
        with torch.no_grad():
            keep_sources(b, "jepa_fvu", err, size)
            top = torch.zeros_like(size).scatter_(2, size.topk(max(1, round(0.2 * self.tokens)), dim=2).indices, 1.0)
            if k is not None:                  # the numbers above and below are those of the whole changes, so that runs with and without the cap compare
                human = b["jepa_cap_human"].to(ok.device)[:, None]
                out.update(jepa_capped=(k < 1).sum().float(), jepa_capped_human=((k < 1) & human).sum().float(), jepa_human_frames=(ok & human).sum().float())
                if "rows" in b:                # by source: jepa_capped, the share of its future frames that were cut
                    import vla as V
                    V.keep_rows(b, "jepa_capped", (k < 1).sum(1), ok.sum(1))
            for k, x in dict(num=err, den=size, num_moving=err * top, den_moving=size * top).items():
                out.update({f"jepa_{k}{f}": x[:, f].sum() for f in range(N_FUTURE)})
            out.update(jepa_cells=cells.sum(), jepa_frames=ok.sum().float(), jepa_beat=(err.sum(2) < size.sum(2)).sum().float())
            z = pred.new_zeros(len(ok))
            flow, flow_n = (z if x is None else x.float() for x in (flow, flow_n))
            on = (b["jepa_open"] if "jepa_open" in b else torch.ones_like(z)).float()
            two = (b["jepa_bidir"] if "jepa_bidir" in b else z).float()
            one, off = on * (1 - two), (1 - on) * (1 - two)
            out.update(jepa_flow_open=(flow * one).sum(), jepa_n_open=(flow_n * one).sum(), jepa_flow_closed=(flow * off).sum(), jepa_n_closed=(flow_n * off).sum(),
                       jepa_flow_bidir=(flow * two).sum(), jepa_n_bidir=(flow_n * two).sum())
            for k, x in dict(num=err, den=size).items():
                out.update({f"jepa_{k}_bidir{f}": (x[:, f] * two[:, None]).sum() for f in range(N_FUTURE)})
                if "jepa_clean" in b:
                    out.update({f"jepa_{k}_clean{f}": (x[:, f] * b["jepa_clean"][:, None]).sum() for f in range(N_FUTURE)})
        return out


def joint_size(z):
    """[B, frames, tokens] the smooth L1 error of a prediction of 0, which joint_terms() divides by."""
    return F.smooth_l1_loss(torch.zeros_like(z), z, reduction="none").sum(-1)


def joint_terms(pred, b, ok, whole=None) -> dict:
    """--jepa-joint: the loss of a prediction [B, frames, tokens, dim] of V-JEPA 2's features of [now, future frame] as one clip, over the
    frames of ok. For each of the two future frames, half 1 - cosine, averaged over the cells, and half the smooth L1 error over that of a
    prediction of 0. Each half is 1 for a prediction that says nothing, so the sum is on the scale of terms()'s FVU, and as there it is added
    over the frames with a target (jepa_joint_n: their number). The features are of unit size (LayerNorm), so smooth L1's knee is at 1. For the
    log: the cosine, and the one that the current frame's own features, [now, now], would score (copy). Most of a scene stands still,
    so a high cosine says little without the other. whole: the Whole of the loss that asks (--jepa-global-denom)."""
    z = ready(b["jepa_both"]).float()
    w = ok[..., None].float()
    n = ok.sum(0).float() * z.shape[2]                                    # the cells that count, for each of the two frames
    cos = F.cosine_similarity(pred, z, dim=-1, eps=1e-6) * w
    err, size = F.smooth_l1_loss(pred, z, reduction="none").sum(-1) * w, joint_size(z) * w
    k = sample_cap(b, ok, size, z.shape[2] * z.shape[3], whole and whole.cap["joint"])          # seldom below 1: these features have one size whatever moves
    if k is not None:
        err, size = err * k[..., None], size * k[..., None]

    def halves(part, group):
        n_ = part.sum(0).float() * z.shape[2]
        of = n_ if whole is None else whole.of(group, "joint")[1] * z.shape[2]
        return 0.5 * (n_ - (cos * part[..., None]).sum((0, 2))) / of.clamp(min=1) + 0.5 * pooled(err, size, part, z.shape[2] * z.shape[3], whole, group, "joint")
    loss = balanced(b, ok, halves, whole)
    with torch.no_grad():
        copy = F.cosine_similarity(ready(b["jepa_now"]).float().expand_as(z), z, dim=-1, eps=1e-6) * w
        return dict(jepa_joint_sum=loss, jepa_joint_n=ratios(b, ok, whole), jepa_joint_cos=cos.mean(2).sum(), jepa_joint_copy_cos=copy.mean(2).sum())


# ---------- The same loss in the LM (--jepa-lm-queries) ----------
def lm_depth(layer, n_layers) -> int:
    """--jepa-lm-layer as a number of layers: below 0 it counts from the last one. A small test model has too few: its first, then."""
    return max(1, min(n_layers, n_layers + layer if layer < 0 else layer))


class LmQueries(nn.Module):
    """tokens rows (8 x 8) behind each sequence of the LM, in training alone, that predict what JepaRows does. They stand after the last token,
    where the causal mask hides them from all of them, and run through the LM's own first `layer` layers (fast_lm.Behind), so this loss trains
    those layers, the projector and SigLIP 2. The flow loss still does not: the experts read the LM's tokens, detached, and these rows are none.

    What a row reads: every token of its sequence (pictures, instruction, state, memory, the written plan) but, in the samples of `hide`, the FAST
    tokens, and all the rows. The FAST tokens are the recorded actions, so where they are in sight the rows learn what the actions do,
    and where they are not, what usually comes next. Human video has none. A row starts as a learned vector and (look) what the LM reads in the row's own
    cell of the current picture, at the size of a word vector: rows that all start alike learn next to nothing (JepaRows)."""

    def __init__(self, width, n_layers, tokens=64, dim=1024, look=True, joint=False, layer=-6):
        super().__init__()
        self.tokens, self.dim, self.grid, self.layer = int(tokens), int(dim), check_tokens(tokens), lm_depth(layer, n_layers)
        self.query = nn.Parameter(torch.randn(self.tokens, width))
        self.look = nn.Parameter(torch.ones(width)) if look else None
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.trunk = nn.Linear(width, width)
        self.change = nn.Linear(width, N_FUTURE * self.dim)
        self.joint = nn.Linear(width, N_FUTURE * self.dim) if joint else None
        for m in (self.trunk, self.joint):
            if m is not None:
                nn.init.normal_(m.weight, std=0.02 if m is self.joint else width ** -0.5)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.change.weight)          # as the rows': it starts as a copy of now
        nn.init.zeros_(self.change.bias)

    @torch.no_grad()
    def set_size(self, rms):
        """Start at the size of the LM's word vectors."""
        self.query.mul_(rms / self.query.pow(2).mean().sqrt())
        if self.look is not None:
            self.look.fill_(rms)

    def ask(self, b, n_image, hide=None, fast=False, host=None):
        """The request that goes with a batch as b["jepa_lm"] (vla.lm_reads). hide [B]: the samples whose rows do not read the FAST tokens (None: all).
        host (--jepa-lm-fast): the same batch on the CPU and hide there. The rows are then made only behind the sequences with a target (lm_ok): the others'
        have a loss of 0 and no reader. And they run in one list with the tokens (fast_lm.Joined)."""
        if host is not None:
            return Picked(self, b["kind"], n_image, hide, host)
        return Ask(self, b["kind"], n_image, torch.ones(len(b["kind"]), dtype=torch.bool, device=b["kind"].device) if hide is None else hide, fast)


class Ask:
    """One batch's rows: start() is called by the LM's forward pass, take() gives their states after it, once."""

    def __init__(self, part, kind, n_image, hide, fast):
        import vla as V
        self.part, self.n_image, self.hide, self.fast, self.rows = part, n_image, hide.bool(), fast, None
        self.is_img, self.is_fast = kind == V.KIND_IMAGE, kind == V.KIND_FAST
        self.of = None

    def start(self, embeds, lengths, split=None, more=()):
        """split (--lm-nograd-split): the rows are made behind its sequences with a loss alone, where every one with a target is.
        more (--fuse-text-lm): the lengths of the sequences that follow these in the LM's list and have no such rows; only Picked needs them."""
        import fast_lm
        p, hide, is_img, is_fast = self.part, self.hide, self.is_img, self.is_fast
        if split is not None:
            self.of, lengths = (split.at, len(embeds)), split.lengths
            embeds, hide, is_img, is_fast = (t.index_select(0, split.at) for t in (embeds, hide, is_img, is_fast))
        x = p.query.expand(len(embeds), -1, -1)
        if p.look is not None:
            x = x + p.look * own_cells(embeds[:, :, None], is_img, self.n_image, p.grid)
        self.rows = fast_lm.Behind(x.to(embeds.dtype), lengths, ~(hide[:, None] & is_fast), p.layer, self.fast)
        return self.rows

    def take(self):
        if self.rows is None or self.rows.out is None:
            raise RuntimeError("--jepa-lm-queries: the LM has not run on this batch (vla.lm_reads)")
        out, self.rows = self.rows.out, None
        if self.of is not None:            # zeros for the others, whose loss has the weight 0
            at, n = self.of
            out = out.new_zeros(n, *out.shape[1:]).index_copy(0, at, out)
        return out


class Picked(Ask):
    """Ask for the sequences whose rows have a target alone, with fast_lm.Joined. rows: their numbers, two at least (a list of one would be compiled apart;
    a sample without a target adds exactly 0), on the CPU and, as `at`, on the GPU. After it hide, is_fast and is_img hold these samples only."""

    def __init__(self, part, kind, n_image, hide, host):
        import vla as V
        super().__init__(part, kind, n_image, hide, True)
        b, hidden = host
        want = lm_ok(b).any(1).numpy()
        if want.sum() < 2:
            want[np.flatnonzero(~want)[:2 - int(want.sum())]] = True
        self.which, kinds, n = np.flatnonzero(want), b["kind"].numpy(), b["attn"].sum(1).tolist()
        self.reads = [np.flatnonzero(~((kinds[i, :n[i]] == V.KIND_FAST) & bool(hidden[i]))) for i in self.which]
        self.at = V.up(torch.from_numpy(self.which), kind.device)
        self.hide, self.is_img, self.is_fast = (t.index_select(0, self.at) for t in (self.hide, self.is_img, self.is_fast))

    def start(self, embeds, lengths, split=None, more=()):
        import fast_lm
        p, own = self.part, embeds.index_select(0, self.at)
        lengths, which = (lengths, self.which) if split is None else (split.lengths, split.place[self.which])      # their numbers in the list with a loss
        x = p.query.expand(len(own), -1, -1)
        if p.look is not None:
            x = x + p.look * own_cells(own[:, :, None], self.is_img, self.n_image, p.grid)
        self.rows = fast_lm.Joined(x.to(embeds.dtype), [*lengths, *more], which, self.reads, p.layer)
        return self.rows


def lm_terms(b, share=0.0) -> dict:
    """--jepa-lm-queries: the loss of the prediction from b["jepa_lm"]'s states, after the LM's pass: (1 - share) x the FVU of the change + share x
    joint_terms', added over the frames of lm_ok (jepa_lm_n: their number). In float32, whatever the caller's autocast. For the log: the
    change's squared errors and sizes, of all cells, of the fifth that changes most, and apart for the samples whose rows do not read their
    FAST tokens (hidden) and those that do (seen)."""
    ask, ok, whole = b["jepa_lm"], lm_ok(b), b.get("jepa_lm_whole")
    if isinstance(ask, Picked):            # the samples with rows alone; the others' terms are 0
        ok, b = ok.index_select(0, ask.at), {**b, **{k: ready(b[k]).index_select(0, ask.at) for k in OF_SAMPLES if k in b}}
    p, x, delta, w = ask.part, ask.take(), ready(b["jepa_delta"]).float(), ok[..., None].float()
    with torch.autocast(x.device.type, enabled=False):
        h = F.silu(p.trunk(p.norm(x.float())))
        shaped = lambda t: t.unflatten(-1, (N_FUTURE, p.dim)).transpose(1, 2)
        pred, err_joint = shaped(p.change(h)), None
        if p.joint is not None and "jepa_both" in b:
            err_joint = joint_terms(shaped(p.joint(h)), b, ok, whole)["jepa_joint_sum"]
    err, size = (pred - delta).pow(2).sum(-1) * w, delta.pow(2).sum(-1) * w
    k = sample_cap(b, ok, size, p.tokens * p.dim, whole and whole.cap["change"])
    pair = (err, size) if k is None else (err * k[..., None], size * k[..., None])
    total = balanced(b, ok, lambda part, group: pooled(*pair, part, p.tokens * p.dim, whole, group), whole)
    keep_sources(b, "jepa_lm_fvu", err.detach(), size, ask.at if isinstance(ask, Picked) else None)
    out = dict(jepa_lm_sum=total if err_joint is None else (1 - share) * total + share * err_joint)
    with torch.no_grad():
        top = torch.zeros_like(size).scatter_(2, size.topk(max(1, round(0.2 * p.tokens)), dim=2).indices, 1.0)
        coded = ask.is_fast.any(1)
        for m, k in {"": torch.ones_like(size), "_moving": top, "_hidden": (coded & ask.hide)[:, None, None], "_seen": (coded & ~ask.hide)[:, None, None]}.items():
            for name, t in dict(num=err * k, den=size * k).items():
                out.update({f"jepa_lm_{name}{m}{f}": t[:, f].sum() for f in range(N_FUTURE)})
        out.update(jepa_lm_n=ratios(b, ok, whole), jepa_lm_frames=ok.sum().float())
    return out


def make_parts(width, n_layers, look_dim, lm_width, joint=False, lm=None, grasp=0, **s):
    """(JepaRows, LmQueries or None) for settings(): each from a random stream of its own, so nothing else in the model starts differently with
    them, and the rows start alike with and without the later flags. width, n_layers: the expert's; look_dim, lm_width: the LM's."""
    def made(seed, make):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return make()
    return (made(2468, lambda: JepaRows(width, n_layers, look_dim=look_dim, joint=joint, grasp=grasp, **s)),
            None if lm is None else made(8642, lambda: LmQueries(lm_width, n_layers, joint=joint, **s, **lm)))


@contextmanager
def plain_layers():
    """The LM's layers without torch.compile, for a few samples: they are not worth a compiled version of their own."""
    import fast_lm
    kept = dict(fast_lm.COMPILED)
    fast_lm.COMPILED.clear()
    try:
        yield
    finally:
        fast_lm.COMPILED.update(kept)


def lm_gradients(vla, b, share=0.0, n=2):
    """How the future's gradient on the LM lies to the FAST tokens': (their cosine, the future's norm over FAST's), each loss at weight 1, over the
    attention's and the MLP's last matrix of three layers that the queries run through, on the first n samples of a batch with targets
    (with_targets). The queries read the FAST tokens here as in training half the time: the first sample's do, the second's do not. None when these samples have
    no FAST token or no target, or the LM stands still. Nothing is added to a .grad."""
    import v2 as W
    import vla as V
    b = W.head(b, n)
    layers = vla.lm.hf.model.layers
    at = sorted({max(0, round(vla.jepa_lm.layer * x) - 1) for x in (1 / 3, 2 / 3, 1)})
    ps = [p for i in at for p in (layers[i].self_attn.o_proj.weight, layers[i].mlp.down_proj.weight)]
    if not all(p.requires_grad for p in ps) or not bool((b["fast_tgt"] >= 0).any()) or not bool(lm_ok(b).any()):
        return None
    hide = torch.arange(len(b["ids"]), device=b["ids"].device) % 2 == 1
    with torch.enable_grad(), plain_layers():
        b = dict(b, jepa_lm=vla.jepa_lm.ask(b, vla.n_image, hide, vla.expert.fast))
        _, img = W.image_tokens(vla, b, False)
        emb = W.lm_inputs(vla, b, img, torch.zeros(len(b["ids"])) if vla.v2.quality is not None else None)
        h, _ = W.policy_lm(vla, b, emb)
        hs, tgt, _ = V.chosen(h, b, "fast")
        with torch.autocast(h.device.type, enabled=False):
            words, future = F.cross_entropy(vla.fast_head(hs.float()).float(), tgt), lm_terms(b, share)
            g_fast = torch.autograd.grad(words, ps, retain_graph=True)
            g_future = torch.autograd.grad(future["jepa_lm_sum"] / future["jepa_lm_n"], ps)
    x, y = (torch.cat([g.float().flatten() for g in gs]) for gs in (g_future, g_fast))
    if not (float(x.norm()) > 0 and float(y.norm()) > 0):
        return None                         # the prediction's last layer has not left its zeros
    return float(F.cosine_similarity(x, y, dim=0)), float(x.norm() / y.norm())


# ---------- train.py ----------
OFF = dict(jepa_future=0, jepa_tokens=64, jepa_model=DEFAULT_MODEL, jepa_weight=0.1, jepa_action_warm_steps=1000, jepa_look=1, jepa_bidir=0.0,
           jepa_joint=0.0, jepa_lm_queries=0.0, jepa_lm_warmup=1000, jepa_lm_layer=-6, jepa_lm_hide_fast=0.5, jepa_clean_action=0.0, jepa_blind_text=0.5,
           jepa_target_layer=0, jepa_steps="", jepa_side=0, jepa_compile=0, jepa_async_stream=0, jepa_human_weight=None, jepa_sample_cap=0.0,
           jepa_global_denom=0)       # train.py's defaults


def add_arguments(ap):
    g = ap.add_argument_group("what changes next, in one pass (stage 2b, run v2; jepa_future.py, V2.md sections 5n and 5p)")
    g.add_argument("--jepa-future", type=int, default=OFF["jepa_future"], choices=[0, 1],
                   help="1: rows in the action expert predict how a frozen V-JEPA 2 sees the two future frames differ from the current one, in one pass and "
                        "without noise, and the action tokens read them, in training and serving alike. Needs --no-video: no Wan encoder is loaded")
    g.add_argument("--jepa-model", default=OFF["jepa_model"], help="the frozen encoder of the targets: V-JEPA 2 ViT-L at 256 pixels (the default), or apiantonio/vjepa2.1-vit-large-384, Meta's "
                        "V-JEPA 2.1 ViT-L at 384, which has 2.25 times the patches. Both are pinned (jepa_future.MODELS). A run keeps its encoder. --smoke takes a tiny random one")
    g.add_argument("--jepa-weight", type=float, default=OFF["jepa_weight"], help="weight of the prediction's loss against the action loss")
    g.add_argument("--jepa-human-weight", type=float, default=OFF["jepa_human_weight"],
                   help="robots and human video get an FVU each in these losses, and count for their number of samples, human video times this weight (1: as many "
                        "as were drawn; 0: human video trains none of them, and its FVU is still logged). None: one FVU over both, where a sample counts for how much its "
                        "picture changes, and a turning head changes all of it")
    g.add_argument("--jepa-sample-cap", type=float, default=OFF["jepa_sample_cap"],
                   help="1 or more (try 4): in the FVU of the change, a sample whose change is above so many times the median of its group (robots, human video) in the "
                        "micro-batch counts as if it were that large, so that one turning head does not fill the loss. The logged FVU stays that of the whole "
                        "changes. 0: off")
    g.add_argument("--jepa-global-denom", type=int, default=OFF["jepa_global_denom"], choices=[0, 1],
                   help="1: the ratios of these losses (and the medians of --jepa-sample-cap) are over the whole step's samples on all GPUs, so that they do not depend on which "
                        "samples share a micro-batch: --balance-ranks and --lm-nograd-split then leave the loss as it is. 0: a ratio for each micro-batch, as before 2 January. A run keeps it")
    g.add_argument("--jepa-tokens", type=int, default=OFF["jepa_tokens"], help="rows, a square grid over the picture: 64 is 8 x 8; each predicts both frames")
    g.add_argument("--jepa-look", type=int, default=OFF["jepa_look"], choices=[0, 1],
                   help="1: each row starts from what the LM sees in the row's own cell of the current picture. 0: as before 29 Dec (evening), rows that all start "
                        "alike and learn next to nothing. A checkpoint with 0 goes on with 1 under --allow-resume-changes: the rows start again, the rest goes on")
    g.add_argument("--jepa-action-warm-steps", type=int, default=OFF["jepa_action_warm_steps"],
                   help="the share of the samples whose actions read the rows grows from 0 to 85%% over so many steps, and stays there")
    g.add_argument("--jepa-bidir", type=float, default=OFF["jepa_bidir"],
                   help="the share of the samples with actions, 0 to 1, whose rows also read the actions (the first of --flow-draws, whose other draws then read "
                        "no row), so that they predict what this action changes. 0: the rows never read an action. The server serves without it "
                        "unless --jepa-bidir-serve 1")
    g.add_argument("--jepa-joint", type=float, default=OFF["jepa_joint"],
                   help="0 to 1, the share of --jepa-weight (0.5: half) that goes to a second target on the same rows: V-JEPA 2's features of now and each "
                        "future frame encoded together as one clip. The rest stays on the change. 0: the change alone, and no second head. The share "
                        "grows from 0 over --jepa-action-warm-steps, from step 0 or from the resume that adds it")
    g.add_argument("--jepa-lm-queries", type=float, default=OFF["jepa_lm_queries"],
                   help="weight (try 0.1) of the same prediction made by 64 learned rows behind the LM's sequence, in training only, so that it trains the LM "
                        "and SigLIP 2. No token and no expert reads them, and the policy server never makes them. 0: no such rows")
    g.add_argument("--jepa-lm-warmup", type=int, default=OFF["jepa_lm_warmup"],
                   help="that weight grows linearly from 0 over so many steps, from step 0 or from the resume that adds the rows")
    g.add_argument("--jepa-lm-layer", type=int, default=OFF["jepa_lm_layer"],
                   help="the LM layer whose output the prediction is read from; below 0 it counts from the last (-6: layer 22 of 28, 30 of 36). The rows stop there")
    g.add_argument("--jepa-lm-hide-fast", type=float, default=OFF["jepa_lm_hide_fast"],
                   help="the share of the samples whose LM rows do not read the FAST tokens, which are the recorded actions. Human video has none")
    g.add_argument("--jepa-lm-fast", type=int, default=0, choices=[0, 1],
                   help="1: the rows of --jepa-lm-queries run in one list with the tokens, and only behind the sequences that have a target: the same loss and gradients up "
                        "to rounding, for about half of the time. Needs --varlen-lm 1; where that does not work, the run says so and goes on without")
    g.add_argument("--jepa-prefetch", type=int, default=0, choices=[0, 1],
                   help="1: V-JEPA 2 runs on the next step's frames while a step runs, on a GPU stream of its own (the same targets). Needs --device-prefetch 1")
    g.add_argument("--jepa-clean-action", type=float, default=OFF["jepa_clean_action"],
                   help="the share (try 0.25) of the samples with actions whose rows in the action expert read a clean copy of the actions; the actions of "
                        "these samples read no row. Not with --jepa-bidir")
    g.add_argument("--jepa-blind-text", type=float, default=OFF["jepa_blind_text"],
                   help="with --jepa-clean-action: the share of those samples whose rows, and their copy of the actions, see the pictures alone and not the instruction")
    g.add_argument("--jepa-target-layer", type=int, default=OFF["jepa_target_layer"],
                   help=f"the V-JEPA 2 layer that every target is taken from, --jepa-joint's too (try 12); 0: the last of {LAYERS}. On Bridge about half of the last "
                        "layer's change is its reaction to pixel noise, at layer 12 under a third, and the encoder stops there. A run keeps its layer")
    g.add_argument("--jepa-steps", default=OFF["jepa_steps"],
                   help="--v2-data bridge only: how many steps ahead the two future frames are, such as 4,8 (0.8 and 1.6 s, inside the action chunk, as in the mix). "
                        "None: the loader's 5,10. The mix takes OPI_V2_VIDEO_SECONDS")
    g.add_argument("--jepa-side", type=int, default=OFF["jepa_side"],
                   help="the size in pixels of the picture that V-JEPA 2.1 gets: 384, which it was published for (0, the default), or 256, the size of our frames, with "
                        "the cost of V-JEPA 2. A run keeps its size")
    g.add_argument("--jepa-compile", type=int, default=OFF["jepa_compile"], choices=[0, 1],
                   help="1: the frozen encoder through torch.compile. The targets are the same up to rounding. If it does not compile, or is off, the plain one runs")
    g.add_argument("--jepa-async-stream", type=int, default=OFF["jepa_async_stream"], choices=[0, 1],
                   help="1: the frozen encoder on a CUDA stream of its own, beside SigLIP 2 and the LM; the loss waits for it. The same numbers. Nothing changes on the CPU, or "
                        "with --jepa-prefetch 1, which has the encoder on a stream of its own already")


def settle_arguments(a, error):
    """The checks of the flags above, and the loader settings they need."""
    if not 0 <= a.jepa_bidir <= 1:
        error(f"--jepa-bidir {a.jepa_bidir}: a share of the samples, 0 to 1")
    if a.jepa_bidir and not a.jepa_future:
        error("--jepa-bidir needs --jepa-future 1")
    for k in ("jepa_joint", "jepa_lm_hide_fast", "jepa_clean_action", "jepa_blind_text"):
        if not 0 <= getattr(a, k) <= 1:
            error(f"--{k.replace('_', '-')} {getattr(a, k)}: a share, 0 to 1")
    if not (math.isfinite(a.jepa_lm_queries) and a.jepa_lm_queries >= 0) or a.jepa_lm_warmup < 0 or not a.jepa_lm_layer:
        error("--jepa-lm-queries and --jepa-lm-warmup must be 0 or more, and --jepa-lm-layer a layer's number, or below 0 to count from the last")
    for k in ("jepa_joint", "jepa_lm_queries", "jepa_clean_action"):
        if getattr(a, k) and not a.jepa_future:
            error(f"--{k.replace('_', '-')} needs --jepa-future 1")
    for k in ("jepa_target_layer", "jepa_steps", "jepa_side", "jepa_compile", "jepa_async_stream", "jepa_global_denom"):
        if getattr(a, k) and not a.jepa_future:
            error(f"--{k.replace('_', '-')} needs --jepa-future 1")
    if a.jepa_human_weight is not None:
        if not a.jepa_future:
            error("--jepa-human-weight needs --jepa-future 1")
        if not (math.isfinite(a.jepa_human_weight) and a.jepa_human_weight >= 0):
            error(f"--jepa-human-weight {a.jepa_human_weight}: 0 or more")
    if a.jepa_sample_cap:
        if not a.jepa_future:
            error("--jepa-sample-cap needs --jepa-future 1")
        if not (math.isfinite(a.jepa_sample_cap) and a.jepa_sample_cap >= 1):
            error(f"--jepa-sample-cap {a.jepa_sample_cap}: 0 for off, or 1 or more (4: four times the median)")
    if not 0 <= a.jepa_target_layer < LAYERS:
        error(f"--jepa-target-layer {a.jepa_target_layer}: 1 to {LAYERS - 1}, or 0 for the last")
    try:
        a.jepa_steps = ",".join(map(str, steps_of(a.jepa_steps)))
    except ValueError as e:
        error(str(e))
    if a.jepa_steps and a.v2_data != "bridge":
        error("--jepa-steps is for --v2-data bridge; the mix takes its future frames from OPI_V2_VIDEO_SECONDS (0.8,1.6)")
    if a.jepa_clean_action and a.jepa_bidir:
        error("--jepa-clean-action with --jepa-bidir: the rows read a clean copy of the actions or the noisy ones, not both; set one of them to 0")
    if a.jepa_lm_queries and not str(a.lm).startswith("qwen3"):
        error(f"--jepa-lm-queries needs a Qwen3 LM (fast_lm.py), not --lm {a.lm}")
    if a.jepa_lm_fast and not (a.jepa_lm_queries and a.varlen_lm):
        error("--jepa-lm-fast 1 needs --jepa-lm-queries and --varlen-lm 1")
    if a.jepa_prefetch and not (a.jepa_future and a.device_prefetch):
        error("--jepa-prefetch 1 needs --jepa-future 1 and --device-prefetch 1")
    if not a.jepa_future:
        return
    if a.stage != "2b" or a.recipe != "v2" and not any((a.history, a.reasoning, a.value, a.quality)):
        error("--jepa-future 1 belongs to a v2 run of stage 2b (--recipe v2)")
    if a.video or a.recipe == "v2" and not a.no_video:
        error("--jepa-future 1 takes the place of the Wan video prediction: add --no-video (both at once are not built)")
    if a.practice_root:
        error("--jepa-future 1 with --practice-root is not built")
    if a.jepa_model not in MODELS:
        error(f"--jepa-model {a.jepa_model}: only {', '.join(MODELS)} is checked and pinned (jepa_future.MODELS)")
    if not (math.isfinite(a.jepa_weight) and a.jepa_weight >= 0) or a.jepa_action_warm_steps < 0:
        error("--jepa-weight and --jepa-action-warm-steps must be 0 or more")
    try:
        a.jepa_side = 0 if a.jepa_side == side_of(a.jepa_model) else a.jepa_side
        check_tokens(a.jepa_tokens, a.jepa_model, a.jepa_side)
    except ValueError as e:
        error(str(e))
    if a.v2_data != "bridge":              # the loader's switches for future frames that look like the model's picture
        a.video_all = 1 if a.video_all is None else a.video_all
        a.video_augment = 1 if a.video_augment is None else a.video_augment
        if not (a.video_all and a.video_augment):
            error("--jepa-future 1 needs the loader's future frames: not --video-all 0 or --video-augment 0")


SWITCHES = ("jepa_joint", "jepa_lm_queries", "jepa_clean_action")
WITH = dict(jepa_joint=(), jepa_lm_queries=("jepa_lm_warmup", "jepa_lm_layer", "jepa_lm_hide_fast"), jepa_clean_action=("jepa_blind_text",))


def check_resume(a, was: dict):
    """(what a resume may never change, what it may with --allow-resume-changes). A checkpoint without these settings had them off. Another target layer
    is a ValueError that says why."""
    on = int(was.get("jepa_future") or 0)
    if on != a.jepa_future:
        return [f"jepa_future={on}, not {a.jepa_future}"], []
    if not on:
        return [], []
    layer = int(was.get("jepa_target_layer") or 0)          # none: a checkpoint from before the flag, whose targets are the last layer's
    if layer != a.jepa_target_layer:
        name = lambda x: f"{x} ({f'layer {x}' if x else 'the last layer'} of V-JEPA 2)"
        raise ValueError(f"the checkpoint was made with jepa_target_layer={name(layer)}, not {name(a.jepa_target_layer)}: its rows learned to predict that layer's "
                         "features, and another layer's changes have another size and meaning, so its heads would start far off and the FVU would not be comparable; "
                         f"go on with --jepa-target-layer {layer}")
    differ = lambda ks: [f"{k}={was.get(k)}, not {getattr(a, k)}" for k in ks if was.get(k) != getattr(a, k)]
    fixed, free = differ(("jepa_tokens", "jepa_model", "video_all")), differ(("jepa_weight", "jepa_action_warm_steps"))
    if int(was.get("jepa_side") or 0) != a.jepa_side:       # none: a checkpoint from before the flag, whose encoder had its own size
        fixed.append(f"jepa_side={was.get('jepa_side') or 0}, not {a.jepa_side}")
    if int(was.get("jepa_global_denom") or 0) != a.jepa_global_denom:          # likewise: a ratio for each micro-batch. Another loss, so never in the middle of a run
        fixed.append(f"jepa_global_denom={was.get('jepa_global_denom') or 0}, not {a.jepa_global_denom}")
    share = float(was.get("jepa_bidir") or 0)          # none: a checkpoint from before the flag
    if share != a.jepa_bidir:
        free.append(f"jepa_bidir={share:g}, not {a.jepa_bidir:g}")
    for k in SWITCHES:                                      # none: a checkpoint from before 30 Dec (evening), without them
        old, now = float(was.get(k) or 0), getattr(a, k)
        if old != now:
            free.append(f"{k}={old:g}, not {now:g}" + (", which starts here" if not old else ", which ends here" if not now else ""))
        free += differ([x for x in WITH[k] if x in was]) if old and now else []
    if was.get("jepa_human_weight") != a.jepa_human_weight:          # none: also a checkpoint from before the flag
        free.append(f"jepa_human_weight={was.get('jepa_human_weight')}, not {a.jepa_human_weight}")
    if float(was.get("jepa_sample_cap") or 0) != a.jepa_sample_cap:          # likewise
        free.append(f"jepa_sample_cap={float(was.get('jepa_sample_cap') or 0):g}, not {a.jepa_sample_cap:g}")
    if (was.get("jepa_steps") or "") != a.jepa_steps:
        free.append(f"jepa_steps={was.get('jepa_steps') or 'none'}, not {a.jepa_steps or 'none'}")
    if starts_again(a, was):
        free.append("jepa_look=0, not 1: the rows that predict the future start again, every other weight goes on")
        if a.jepa_joint or a.jepa_lm_queries:
            fixed.append("jepa_look=0: go on with --jepa-look 1 alone first, and add --jepa-joint and --jepa-lm-queries at a later resume")
    elif int(was.get("jepa_look") or 0) != a.jepa_look:
        fixed.append(f"jepa_look={was.get('jepa_look') or 0}, not {a.jepa_look}")
    return fixed, free


# ---------- A checkpoint with blind rows goes on with rows that look ----------
def starts_again(a, was: dict) -> bool:
    """Whether a resume gives the checkpoint new rows. Once: the next checkpoint has jepa_look 1 and is resumed as any other."""
    return bool(a.jepa_future and was.get("jepa_future") and a.jepa_look and not was.get("jepa_look"))


def first_step(a, was: dict, step) -> int:
    """The step that the rows' own clock counts from (open_share): 0, or the resume that gave them a new start."""
    return int(step if starts_again(a, was) else was.get("jepa_from") or 0)


def new_rows(ck: dict, vla, opt) -> dict:
    """The checkpoint ck of a run with blind rows, for this model and optimiser: the rows' weights are the model's own fresh ones, in the
    evaluation EMA too, and AdamW knows nothing of them yet. Everything else is the checkpoint's to the last bit."""
    mine, own = {f"jepa.{n}": p for n, p in vla.jepa.named_parameters()}, vla.state_dict()
    keep = lambda d: {k: v for k, v in d.items() if not k.startswith("jepa.")}
    out = dict(ck, model={**keep(ck["model"]), **{k: v for k, v in own.items() if k.startswith("jepa.")}})
    if ck.get("eval_ema"):
        out["eval_ema"] = dict(ck["eval_ema"], shadow={**keep(ck["eval_ema"]["shadow"]), **{k: p.detach().float().cpu().clone() for k, p in mine.items()}})
    # AdamW numbers its weights group by group. In both runs a group ends with its rows' weights (train.groups_of: "jepa" is the last part).
    ids, state, groups, n = {id(p) for p in mine.values()}, {}, [], 0
    was = ck["opt"]["param_groups"]
    if len(was) != len(opt.param_groups):
        raise SystemExit(f"--jepa-look 1 on a checkpoint without it: its optimiser has {len(was)} groups, this run's {len(opt.param_groups)}")
    n_rows = sum(k.startswith("jepa.") for k in ck["model"])
    for old, now in zip(was, opt.param_groups):
        mask = [id(p) in ids for p in now["params"]]
        rest = len(mask) - sum(mask)
        gone = len(old["params"]) - rest
        if any(mask[:rest]) or gone < 0 or bool(gone) != any(mask):
            raise SystemExit("--jepa-look 1 on a checkpoint without it: the optimiser's groups are not the checkpoint's")
        for i, (at, p) in enumerate(zip(old["params"][:rest], now["params"])):
            if at in ck["opt"]["state"]:
                state[n + i] = ck["opt"]["state"][at]
                if state[n + i]["exp_avg"].shape != p.shape:
                    raise SystemExit("--jepa-look 1 on a checkpoint without it: the optimiser's state is not in this model's order")
        groups.append(dict(old, params=list(range(n, n + len(mask)))))
        n, n_rows = n + len(mask), n_rows - gone
    if n_rows:
        raise SystemExit("--jepa-look 1 on a checkpoint without it: the optimiser holds other rows than the model")
    out["opt"] = dict(ck["opt"], state=state, param_groups=groups)
    return out


# ---------- A checkpoint without the joint head or the LM's queries goes on with them, or the other way round ----------
LATER = ("jepa.joint.", "jepa.grasp.", "jepa_lm.")


def part_clock(flag, start, a, was: dict, step) -> int:
    """The step that a part's own warm-up counts from: the resume that switched it on, else what the checkpoint says (0 in a new run)."""
    return int(step if not was.get(flag) else was.get(start) or 0)


def fit_parts(ck: dict, vla, opt, table=None) -> tuple[dict, str]:
    """(ck for this model and optimiser, what was done or ""). The parts of LATER that the checkpoint lacks start new: the weights that a new run gives
    them (make_parts; the queries at the size of the checkpoint's word vectors, table), also in the evaluation EMA, and AdamW knows
    nothing of them yet. Those that the model lacks are dropped. Everything else is the checkpoint's to the last bit. With the
    same parts on both sides ck comes back as it is. On several GPUs each does this to its own file: these parts are whole on every one."""
    has, own = ck["model"], dict(vla.named_parameters())
    later = lambda ks: [k for k in ks if k.startswith(LATER)]
    new, gone = [k for k in later(own) if k not in has], [k for k in later(has) if k not in own]
    if not new and not gone:
        return ck, ""
    rows, asks = make_parts(**vla.jepa_args)
    if asks is not None:
        table = has["lm.hf.model.embed_tokens.weight"] if table is None else table
        asks.set_size(table.float().pow(2).mean().sqrt().item())
    fresh = {f"{at}.{n}": p.detach().float().cpu() for at, m in (("jepa", rows), ("jepa_lm", asks)) if m is not None for n, p in m.named_parameters()}
    fit = lambda d: {**{k: v for k, v in d.items() if k not in gone}, **{k: fresh[k].clone() for k in new}}
    out = dict(ck, model=fit(has))
    if ck.get("eval_ema"):
        out["eval_ema"] = dict(ck["eval_ema"], shadow=fit(ck["eval_ema"]["shadow"]))
    # AdamW numbers its weights group by group. In every run the rows' weights and then the queries' end the groups they are in
    # (train.groups_of), in the order of the state dict; with weight decay the matrices of the linear layers are in a group of their own.
    name = {id(p): n for n, p in own.items()}
    order = lambda ks: [k for at in ("jepa.", "jepa_lm.") for k in ks if k.startswith(at)]
    matrix = lambda k: k.endswith(".weight") and (has[k] if k in has else own[k]).dim() == 2
    groups = [[name[id(p)] for p in g["params"]] for g in opt.param_groups]
    mine = [bool(order(g)) for g in groups]
    before = []
    for g, m in zip(groups, mine):
        rest = [k for k in g if k not in set(order(g))]
        alike = order(has) if sum(mine) == 1 else [k for k in order(has) if matrix(k) == matrix(order(g)[0])] if m else []
        before.append((rest + alike) if m else rest)
    was = [(i, g) for g in ck["opt"]["param_groups"] for i in g["params"]]
    at = {k: x for k, x in zip([k for g in before for k in g], was)}
    if len(was) != sum(map(len, before)) or len(at) != len(was):
        raise SystemExit(f"the checkpoint's optimiser holds {len(was)} weights, not the {sum(map(len, before))} of its model")
    state, param_groups, n = {}, [], 0
    for g, now in zip(groups, opt.param_groups):
        for i, k in enumerate(g):
            if k in at and at[k][0] in ck["opt"]["state"]:
                state[n + i] = ck["opt"]["state"][at[k][0]]
                if state[n + i]["exp_avg"].shape != local(own[k]).shape:
                    raise SystemExit(f"the checkpoint's optimiser is not in this model's order: {k}")
        kept = next(k for k in g if k in at)
        param_groups.append(dict(at[kept][1], params=list(range(n, n + len(g))), name=now["name"]))
        n += len(g)
    out["opt"] = dict(ck["opt"], state=state, param_groups=param_groups)
    what = lambda ks: " and ".join(["the joint target's head"] * any(".joint." in k for k in ks) + ["the next grasp's head"] * any(k.startswith("jepa.grasp.") for k in ks) + ["the LM's queries"] * ("jepa_lm.query" in ks))
    said = "; ".join(f"{what(ks)} {does} ({len(ks)} weights)" for ks, does in ((new, "start new"), (gone, "end here")) if ks)
    return out, said + "; every other weight, average and optimiser state goes on"


def local(p):
    """This GPU's piece of a sharded weight, or the weight."""
    return p.to_local() if hasattr(p, "to_local") else p


def fvu(s: dict, more="", of="jepa_") -> float:
    """The fraction of the change left unexplained, from sums of terms(): the mean over the future frames that have a target."""
    r = [s[f"{of}num{more}{f}"] / s[f"{of}den{more}{f}"] for f in range(N_FUTURE) if s[f"{of}den{more}{f}"] > 0]
    return sum(r) / len(r) if r else float("nan")


def shares(s: dict) -> dict:
    """The log's numbers from sums of terms(). jepa_copy_mse: a copy's squared error for each number of z."""
    out = {}
    if s["jepa_frames"] and any(s[f"jepa_den{f}"] > 0 for f in range(N_FUTURE)):
        out = dict(jepa_fvu=fvu(s), jepa_fvu_moving=fvu(s, "_moving"), jepa_beat_copy=s["jepa_beat"] / s["jepa_frames"],
                   jepa_copy_mse=sum(s[f"jepa_den{f}"] for f in range(N_FUTURE)) / s["jepa_cells"])
        if any(s[f"jepa_den_bidir{f}"] > 0 for f in range(N_FUTURE)):          # --jepa-bidir: the two kinds of samples apart
            rest = {f"jepa_{k}{f}": s[f"jepa_{k}{f}"] - s[f"jepa_{k}_bidir{f}"] for k in ("num", "den") for f in range(N_FUTURE)}
            out.update(jepa_fvu_bidir=fvu(s, "_bidir"))
            if all(rest[f"jepa_den{f}"] > 1e-6 * s[f"jepa_den{f}"] for f in range(N_FUTURE)):
                out.update(jepa_fvu_oneway=fvu(rest))
        if any(s.get(k, 0) > 0 for k in CLEAN_KEYS if "den" in k):          # --jepa-clean-action: likewise
            rest = {f"jepa_{k}{f}": s[f"jepa_{k}{f}"] - s[f"jepa_{k}_clean{f}"] for k in ("num", "den") for f in range(N_FUTURE)}
            out.update(jepa_fvu_clean=fvu(s, "_clean"))
            if all(rest[f"jepa_den{f}"] > 1e-6 * s[f"jepa_den{f}"] for f in range(N_FUTURE)):
                out.update(jepa_fvu_no_action=fvu(rest))
        if "jepa_capped" in s:                  # --jepa-sample-cap: the share of the future frames that it cut, of all and of human video
            out.update(jepa_capped=s["jepa_capped"] / s["jepa_frames"])
            if s["jepa_human_frames"]:
                out.update(jepa_capped_human=s["jepa_capped_human"] / s["jepa_human_frames"])
        if s.get("jepa_joint_n"):
            out.update(jepa_joint_loss=s["jepa_joint_sum"] / s["jepa_joint_n"], jepa_joint_cos=s["jepa_joint_cos"] / s["jepa_frames"],
                       jepa_joint_copy_cos=s["jepa_joint_copy_cos"] / s["jepa_frames"])
    if s.get("jepa_lm_n"):
        out.update(jepa_lm_loss=s["jepa_lm_sum"] / s["jepa_lm_n"])
        out.update({f"jepa_lm_fvu{m}": fvu(s, m, "jepa_lm_") for m in ("", "_moving", "_hidden", "_seen") if any(s[f"jepa_lm_den{m}{f}"] > 0 for f in range(N_FUTURE))})
    out.update({f"flow_jepa_{k}": s[f"jepa_flow_{k}"] / s[f"jepa_n_{k}"] for k in ("open", "closed", "bidir") if s[f"jepa_n_{k}"]})
    return {k: round(float(v), 5) for k, v in out.items()}


def by_source(parts, warm=False, few=64) -> tuple:
    """({"robots" and "human": {n, jepa_fvu, jepa_energy}}, [warnings]) from every GPU's sums by source (train.add_rows). jepa_energy: the share of
    the change's squared size, averaged over the future frames, which without --jepa-human-weight and --jepa-sample-cap is the share of the loss at the start. A warning (warm: the rows
    have had their warm-up): a source with at least `few` samples whose change is predicted worse than by a copy of now."""
    acc = {}
    for part in parts:
        for s, d in part.items():
            for name in (s, "human" if is_human(s) else "robots"):
                t = acc.setdefault(name, dict(n=0, sums=np.zeros((N_FUTURE, 2))))
                t["n"] += d["n"]
                t["sums"] += [d.get(f"jepa_fvu{f}", (0.0, 0.0)) for f in range(N_FUTURE)]
    whole = sum((acc[k]["sums"][:, 1] for k in ("robots", "human") if k in acc), np.zeros(N_FUTURE))
    ratio = lambda x: float((x[:, 0] / np.maximum(x[:, 1], 1e-12))[x[:, 1] > 0].mean())
    seen = {k: t for k, t in acc.items() if t["sums"][:, 1].any()}
    groups = {k: dict(n=t["n"], jepa_fvu=round(ratio(t["sums"]), 5), jepa_energy=round(float((t["sums"][:, 1] / np.maximum(whole, 1e-12)).mean()), 4))
              for k, t in seen.items() if k in ("robots", "human")}
    worse = [f"{k}: {ratio(t['sums']):.3f} of the change unexplained over {t['n']} samples, a copy of now has 1" for k, t in sorted(seen.items())
             if warm and k not in ("robots", "human") and t["n"] >= few and ratio(t["sums"]) > 1]
    return groups, worse


GRADIENTS = 8          # validate: the first so many batches are asked for lm_gradients, two samples of each


@torch.no_grad()
def validate(vla, loader, enc, device, amp, share, steps=10, bidir=False, joint=0.0, clean=False, gradients=False) -> dict:
    """The rows on held-out frames with fixed draws, over all of them and by source. The rows read no action here, as the server serves by default:
      jepa_fvu, jepa_fvu_moving, ...  shares(); jepa_fvu_0 and _1: each future frame alone
      jepa_pair_gap      the prediction's FVU against the change in another sample of its robot, minus that against its own: 0 for a model
                         that knows the average change only
      jepa_mae_*         the mean absolute error of the sampled chunk (Euler steps, normalised units) with the rows as they are (real), closed
                         (hidden), and with the states they have on another sample of its robot (swapped), all from the same noise
      jepa_use_hide, jepa_use_swap    hidden / real - 1 and swapped / real - 1. Above 0: the actions use the rows, and what they say.
    bidir (--jepa-bidir above 0): also with rows that read the actions:
      jepa_fvu_bidir_own, _other      the FVU against the sample's own change when the rows read its recorded clean chunk, and when they read the chunk of
                         another sample of its robot. Clean is noise time 0 here (1 is pure noise), given as the least one training draws. Both
                         over the same samples, and over the steps that both chunks have
      jepa_action_cond_gap            other - own. Above 0: the prediction follows the action it is given
      jepa_mae_bidir, jepa_use_bidir  the sampled chunk's error under --jepa-bidir-serve 1, and bidir / real - 1. Below 0: serving both ways is better
    joint (this step's --jepa-joint share, above 0):
      jepa_joint_loss, _cos           joint_terms: the loss, and the cosine with the features of [now, future] as one clip
      jepa_joint_copy_cos, _swap_cos  the cosine that [now, now] scores as the guess, and that of the prediction with the same target of another sample of
                         its robot. A prediction that knows this scene's future is above both
    clean (--jepa-clean-action above 0), as bidir's own, other and gap but through the clean copy:
      jepa_fvu_clean_own, _other, jepa_action_cond_gap; jepa_action_cond_share, that gap over 1 - own, the change that is explained at all;
      jepa_fvu_blind_own, _other, jepa_action_cond_gap_blind      the same with the instruction hidden from the rows
    a model with --jepa-lm-queries:
      jepa_lm_loss, jepa_lm_fvu, _moving   lm_terms, where no query reads a FAST token
      jepa_lm_grad_cos, jepa_lm_grad_ratio (gradients: on one GPU, over the first GRADIENTS batches that have both) lm_gradients: near or above 0
                         the two losses do not work against each other in the LM; clearly below 0 they do"""
    import v2 as W
    from batches import to_device
    tot: dict = {}

    def check(i, b):
        b = to_device(b, device)
        gen, got = torch.Generator().manual_seed(40_000 + i), {}
        with amp:
            b = with_targets(b, enc, **(dict(joint=True) if joint > 0 else {}))
            _, img = W.image_tokens(vla, b, False)
            emb = W.lm_inputs(vla, b, img, torch.zeros(len(b["ids"])) if vla.v2.quality is not None else None)
            asked = b if vla.jepa_lm is None else dict(b, jepa_lm=vla.jepa_lm.ask(b, vla.n_image, fast=vla.expert.fast))
            _, kv = vla.lm(emb, b["attn"], b["pos"], capture=True, **({} if asked is b else dict(reads=V.lm_reads(asked))))
            if asked is not b:
                got.update({k: float(v) for k, v in lm_terms(asked, joint).items()})
                g = lm_gradients(vla, b, joint) if gradients and i < GRADIENTS else None
                if g is not None:
                    got.update(grad_cos=g[0], grad_ratio=g[1], grad_n=1.0)
            ctx = vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
            noise, one = torch.randn(b["actions"].shape, generator=gen).to(device), torch.ones(len(b["ids"]), device=device)
            _, feats = vla.jepa_pass(ctx, noise, one, b, keep=tuple(range(1, len(vla.expert.layers) + 1)))
            pred = vla.jepa.predict(feats)
            got.update({k: float(v) for k, v in vla.jepa.terms(pred, b).items()})
            p = torch.tensor(W.same_robot(b, b["jepa_ok"].all(1)), device=device)
            q = p.clamp(min=0)
            for name, delta in (("own", b["jepa_delta"]), ("other", b["jepa_delta"][q])):
                t = vla.jepa.terms(pred, dict(jepa_ok=(p >= 0)[:, None].expand(-1, N_FUTURE), jepa_delta=delta))
                got.update({f"{name}_{k}": float(v) for k, v in t.items()})
            if joint > 0:
                both = vla.jepa.predict_joint(feats)
                got.update({k: float(v) for k, v in joint_terms(both, b, b["jepa_ok"]).items()})
                cos = F.cosine_similarity(both, b["jepa_both"][q], dim=-1, eps=1e-6).mean(2) * (p >= 0)[:, None]
                got.update(swap_cos=float(cos.sum()), swap_n=float((p >= 0).sum() * N_FUTURE))
            acts = b["action_mask"].any(1)
            p = torch.tensor(W.same_robot(b, b["jepa_ok"].all(1) & acts), device=device)
            if (bidir or clean) and bool((p >= 0).any()):
                q, least, more = p.clamp(min=0), torch.full_like(one, V.S1.TAU_MIN), dict(jepa_bidir=p >= 0) if bidir else dict(jepa_clean=p >= 0)
                if "action_valid" in b:
                    more["action_valid"] = b["action_valid"].bool() & b["action_valid"].bool()[q]
                for name, x in (("own", b["actions"]), ("other", b["actions"][q])):
                    for way in ("with",) if bidir else ("with", "blind"):
                        if bidir:
                            _, f = vla.jepa_pass(ctx, x, least, dict(b, **more))
                        else:
                            _, f = vla.jepa_pass(ctx, noise, one, dict(b, **more, jepa_copy=x, jepa_blind=(p >= 0) & (way == "blind")))
                        t = vla.jepa.terms(vla.jepa.predict(f), dict(jepa_ok=(p >= 0)[:, None].expand(-1, N_FUTURE), jepa_delta=b["jepa_delta"]))
                        got.update({f"{way}_{name}_{k}": float(v) for k, v in t.items()})
            p = torch.tensor(W.same_robot(b, acts), device=device)
            if bool((p >= 0).any()):
                q, m = p.clamp(min=0), b["action_mask"].float() * (p >= 0)[:, None]
                ways = dict(real={}, hidden=dict(jepa_open=torch.zeros_like(p, dtype=torch.bool)), swapped=dict(jepa_given={k: x[q] for k, x in feats.items()}))
                if bidir:
                    ways["bidir"] = dict(jepa_bidir=torch.ones_like(p, dtype=torch.bool))
                for name, more in ways.items():
                    x = V.S1.sample_actions(V._Velocity(vla, dict(b, **more)), ctx, noise, steps=steps).float()
                    got[f"mae_{name}"] = float((V.dim_mean((x - b["actions"]).abs(), b) * m).sum())
                got["mae_n"] = float(m.sum())
        return b["source"][0], got
    import vla as V
    was = vla.training
    vla.eval()
    for name, got in share.map(check, loader):
        for key in ("", name):
            t = tot.setdefault(key, {})
            for k, v in got.items():
                t[k] = t.get(k, 0.0) + v
    vla.train(was)

    def line(t):
        part = lambda name: {k.removeprefix(name): v for k, v in t.items() if k.startswith(name)}
        out = {k: v for k, v in shares(t).items() if k.startswith("jepa_")}
        out.update({f"jepa_fvu_{f}": t[f"jepa_num{f}"] / t[f"jepa_den{f}"] for f in range(N_FUTURE) if t[f"jepa_den{f}"] > 0},
                   jepa_pair_gap=fvu(part("other_")) - fvu(part("own_")))
        if t.get("mae_n") and t["mae_real"]:
            out.update({f"jepa_mae_{k}": t[f"mae_{k}"] / t["mae_n"] for k in ("real", "hidden", "swapped")},
                       jepa_use_hide=t["mae_hidden"] / t["mae_real"] - 1, jepa_use_swap=t["mae_swapped"] / t["mae_real"] - 1)
            if "mae_bidir" in t:
                out.update(jepa_mae_bidir=t["mae_bidir"] / t["mae_n"], jepa_use_bidir=t["mae_bidir"] / t["mae_real"] - 1)
        if part("with_own_"):
            own, other = fvu(part("with_own_")), fvu(part("with_other_"))
            out.update(jepa_fvu_bidir_own=own, jepa_fvu_bidir_other=other, jepa_action_cond_gap=other - own) if bidir else out.update(
                jepa_fvu_clean_own=own, jepa_fvu_clean_other=other, jepa_action_cond_gap=other - own)
            if not bidir and own < 1:
                out.update(jepa_action_cond_share=(other - own) / (1 - own))
        if part("blind_own_"):
            own, other = fvu(part("blind_own_")), fvu(part("blind_other_"))
            out.update(jepa_fvu_blind_own=own, jepa_fvu_blind_other=other, jepa_action_cond_gap_blind=other - own)
        if t.get("swap_n"):
            out.update(jepa_joint_swap_cos=t["swap_cos"] / t["swap_n"])
        if t.get("grad_n"):
            out.update(jepa_lm_grad_cos=t["grad_cos"] / t["grad_n"], jepa_lm_grad_ratio=t["grad_ratio"] / t["grad_n"])
        return {**{k: round(v, 5) for k, v in out.items() if v == v}, "jepa_frames": int(t["jepa_frames"])}
    return dict(line(tot.pop("")), per_source={k: line(t) for k, t in sorted(tot.items())}) if tot else {}
