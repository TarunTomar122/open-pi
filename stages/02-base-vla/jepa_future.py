"""What changes next, in one pass (train.py --jepa-future 1; V2.md, section 5n). In the place of the Wan latents and their flow
matching, 64 learned rows in the action expert predict how the frozen video encoder V-JEPA 2 will see the next two frames differ from
the current one, and the action tokens read those rows, in training and on the robot alike. The design follows FLARE (arXiv
2505.15659), with a target that is a change and rows that look at no action, but on the samples of --jepa-bidir.

  target          z = V-JEPA 2 ViT-L (Meta; MIT licence), frozen and outside the model, on one frame at a time, given twice to fill its
                  tubelet of two (as Meta's V-JEPA 2-AC does; a clip of three frames would lose the third without an error). Its 256
                  patch features of width 1,024 are normalised per patch (LayerNorm without weights) and averaged to --jepa-tokens (64:
                  8 x 8). The target is z(future) - z(now), so predicting 0 is copying the current frame. Only the training step and
                  validation run the encoder. The policy server never loads it, and it is never an input of the model: the pictures
                  reach the model through SigLIP 2 alone.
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

Nothing of a future frame can reach an action: the rows are a function of the LM's prefix (current and past pictures, instruction,
state) and, with --jepa-bidir, of the noisy actions that read them; the targets enter in VLA.flow_terms only, after the expert's pass,
for the loss.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# The encoders we have checked: the pinned revision, the feature width, the licence on the Hub (read 29 December 2026).
# ViT-L: 325,971,328 weights in the file, 303,885,312 of them the encoder's (0.61 GB in bfloat16); the rest is V-JEPA's own
# predictor, which we do not load onto the GPU.
MODELS = {"facebook/vjepa2-vitl-fpc64-256": dict(revision="b3c1679b7c34d3255ef3547f27c7b226aefab26f", dim=1024, licence="mit")}
DEFAULT_MODEL = "facebook/vjepa2-vitl-fpc64-256"
SIDE, GRID = 256, 16                      # the picture, and V-JEPA 2's grid of patches on it
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)       # its video processor's
OPEN = 0.85                               # the share of the samples whose actions read the rows, after the warm-up
N_FUTURE = 2                              # the loader's future frames (load_options: 0.8 and 1.6 s; human video 0.6 and 1.2 s)
TINY_DIM = 48
KEYS = ("jepa_sum", *(f"jepa_{k}{f}" for k in ("num", "den", "num_moving", "den_moving") for f in range(N_FUTURE)), "jepa_cells", "jepa_frames", "jepa_beat",
        "jepa_flow_open", "jepa_n_open", "jepa_flow_closed", "jepa_n_closed", *(f"jepa_{k}_bidir{f}" for k in ("num", "den") for f in range(N_FUTURE)),
        "jepa_flow_bidir", "jepa_n_bidir")          # what terms() adds up


def check_tokens(n) -> int:
    """The side of the grid of n tokens a frame."""
    g = math.isqrt(int(n)) if int(n) > 0 else 0
    if g * g != int(n) or not g or GRID % g:
        raise ValueError(f"--jepa-tokens {n}: 1, 4, 16, 64 or 256, a square grid that divides V-JEPA 2's {GRID} x {GRID}")
    return g


def settings(a) -> dict | None:
    """What shapes the model, from train.py's arguments or a checkpoint's "args"; None without the future predictor (also every
    checkpoint from before it)."""
    a = a if isinstance(a, dict) else vars(a)
    if not a.get("jepa_future"):
        return None
    return dict(tokens=int(a.get("jepa_tokens") or OFF["jepa_tokens"]), dim=TINY_DIM if a.get("tiny") else MODELS[a["jepa_model"]]["dim"],
                look=bool(a.get("jepa_look")))          # none: a checkpoint from before 29 Dec (evening), whose rows are blind


# ---------- The frozen target encoder ----------
def tiny_config():
    from transformers import VJEPA2Config
    return VJEPA2Config(hidden_size=TINY_DIM, num_attention_heads=2, num_hidden_layers=2, mlp_ratio=2, crop_size=SIDE, patch_size=SIDE // GRID,
                        tubelet_size=2, frames_per_clip=2, pred_hidden_size=24, pred_num_attention_heads=2, pred_num_hidden_layers=1)


def fetch(model):
    from huggingface_hub import snapshot_download
    snapshot_download(model, revision=MODELS[model]["revision"], allow_patterns=["config.json", "model.safetensors"])


class JepaEncoder:
    """encoder(frames) -> [N, tokens, dim] float32: z. frames: uint8 [N, 256, 256, 3]. A plain object and no module, so no weight of
    it is the model's, is trained or gets into a checkpoint. bfloat16 on a GPU (what V-JEPA 2 was trained in), float32 on the CPU."""

    def __init__(self, model, tokens, device, tiny=False, chunk=64):
        from transformers import VJEPA2Model
        self.grid, self.device, self.chunk = check_tokens(tokens), torch.device(device), int(chunk)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if tiny:                          # fixed random weights, whatever the run's seed
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(77)
                net = VJEPA2Model._from_config(tiny_config(), attn_implementation="sdpa")
            self.name = "a tiny random V-JEPA 2"
        else:
            rev = MODELS[model]["revision"]
            net, info = VJEPA2Model.from_pretrained(model, revision=rev, dtype=self.dtype, attn_implementation="sdpa", output_loading_info=True)
            bad = {k: v for k, v in info.items() if k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") and v}
            if bad:
                raise RuntimeError(f"{model} did not load cleanly: {bad}")
            self.name = f"{model} @ {rev[:8]}"
        c = net.config
        if (c.crop_size, c.crop_size // c.patch_size, c.tubelet_size) != (SIDE, GRID, 2):
            raise RuntimeError(f"{self.name}: pictures of {c.crop_size}, patches of {c.patch_size}, tubelets of {c.tubelet_size}, not 256, 16 and 2")
        self.net = net.encoder.to(self.device, self.dtype).eval().requires_grad_(False)
        self.dim, self.params = c.hidden_size, sum(p.numel() for p in self.net.parameters())

    def describe(self) -> str:
        return (f"{self.name} ({self.params / 1e6:.0f}M frozen weights, {self.params * (2 if self.dtype == torch.bfloat16 else 4) / 1e9:.2f} GB, "
                f"{str(self.dtype).removeprefix('torch.')})")

    @torch.no_grad()
    def features(self, frames):
        """V-JEPA 2's own output for one chunk: [N, 256, dim]."""
        if frames.dtype != torch.uint8 or tuple(frames.shape[1:]) != (SIDE, SIDE, 3):
            raise ValueError(f"V-JEPA 2 takes uint8 frames of {SIDE} x {SIDE} x 3, got {tuple(frames.shape)} {frames.dtype}")
        x = frames.to(self.device).permute(0, 3, 1, 2).float() / 255
        x = (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]
        with torch.autocast(self.device.type, enabled=False):
            return self.net(pixel_values_videos=x.to(self.dtype)[:, None].expand(-1, 2, -1, -1, -1)).last_hidden_state

    @torch.no_grad()
    def __call__(self, frames):
        out = []
        for part in frames.split(self.chunk):
            z = self.features(part).float()
            z = F.layer_norm(z, (z.shape[-1],)).transpose(1, 2).unflatten(2, (GRID, GRID))
            out.append(F.avg_pool2d(z, GRID // self.grid).flatten(2).transpose(1, 2))
        return torch.cat(out)


# ---------- The batch ----------
class FrameTargets:
    """In the place of the latent cache: the v2 loader brings its future frames when it is handed one (v2_frames.build_mix). It holds no
    episode's latents."""

    def __contains__(self, ep):
        return False


def as_frames(src):
    """Bridge on its own (--v2-data bridge) reads its future frames too, with the crop and jitter of the model's picture."""
    if type(src).__name__ == "BridgeV2Source":
        src.video = "frames"
    return src


def frame_ok(b):
    """[B, frames] the future frames that count: of a sample with a video target (never a failure, a value-only sample or one with a wrong
    instruction: v2.v2_example), inside its episode (video_valid)."""
    if "has_video" not in b:
        raise RuntimeError("--jepa-future: this batch says nothing about future frames (has_video)")
    has = b["has_video"].bool()[:, None].expand(-1, N_FUTURE)
    return has & b["video_valid"].bool() if "video_valid" in b else has


def count(bs) -> float:
    """The ratios that a step's loss is the mean of: one for each micro-batch and future frame with a target."""
    return float(sum(int(frame_ok(b).any(0).sum()) for b in bs))


def with_targets(b, enc) -> dict:
    """The batch with jepa_delta [B, frames, tokens, dim], each future frame's z minus the current frame's (the model's own picture, under the
    same crop and jitter), and jepa_ok (frame_ok), in the place of its frames. No graph."""
    b = dict(b)
    frames, rows = b.pop("video_frames", None), b.pop("video_rows", None)
    for k in ("latents", "video_stats"):
        b.pop(k, None)
    ok = frame_ok(b)
    delta = torch.zeros(len(b["ids"]), N_FUTURE, enc.grid ** 2, enc.dim, device=enc.device)
    if frames is not None:
        n, k = frames.shape[:2]
        if k != 1 + N_FUTURE:
            raise ValueError(f"--jepa-future predicts {N_FUTURE} future frames, the loader brings {k - 1}")
        z = enc(frames.flatten(0, 1)).unflatten(0, (n, k))
        delta[rows.to(delta.device)] = z[:, 1:] - z[:, :1]
    elif bool(ok.any()):
        raise RuntimeError("--jepa-future: samples with a video target and no frames")
    return dict(b, jepa_delta=delta, jepa_ok=ok)


def open_share(step, warm) -> float:
    return OPEN * min(1.0, max(step, 0) / warm) if warm else OPEN


def open_rows(b, step, warm, seed, start=0):
    """[B] which samples' actions read the rows at this step (start: the step their share grows from, first_step). Drawn from the sample's own
    number and the step: the same after a resume and on any number of GPUs, and no other draw of the run moves."""
    index = b.get("host", b)["index"].tolist()
    u = [np.random.default_rng((seed, 5021, step, int(i))).random() for i in index]
    return torch.tensor([x < open_share(step - start, warm) for x in u], device=b["ids"].device)


def bidir_rows(b, step, share, seed):
    """[B] which samples' rows read the actions at this step (--jepa-bidir): a share of those that have actions. Of human video, a failure or a wrong
    instruction there is no action to read. Drawn as open_rows, from a stream of its own."""
    index = b.get("host", b)["index"].tolist()
    u = [np.random.default_rng((seed, 5023, step, int(i))).random() for i in index]
    return torch.tensor([x < share for x in u], device=b["ids"].device) & b["action_mask"].bool().any(1)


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
    def __init__(self, width, n_layers, tokens=64, dim=1024, look=False, look_dim=None):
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

    def terms(self, pred, b, flow=None, flow_n=None) -> dict:
        """jepa_sum: the micro-batch's FVU, added over the frames with a target (count() is their number). For the log: the squared errors and
        the changes behind it, for all cells and for the fifth of each frame's cells that changes most (moving); the frames predicted better
        than a copy (beat); and the action loss (flow, flow_n [B]) apart for the samples whose actions read the rows and the others. The
        two-way samples of --jepa-bidir have both apart (bidir), and are in neither of the last two."""
        ok, delta = b["jepa_ok"], b["jepa_delta"].float()
        w = ok[..., None].float()
        err, size = (pred - delta).pow(2).sum(-1) * w, delta.pow(2).sum(-1) * w                  # [B, frames, tokens]
        cells = ok.sum(0).float() * self.tokens * self.dim
        out = dict(jepa_sum=explained(err.sum((0, 2)), size.sum((0, 2)), cells).sum())
        with torch.no_grad():
            top = torch.zeros_like(size).scatter_(2, size.topk(max(1, round(0.2 * self.tokens)), dim=2).indices, 1.0)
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
        return out


# ---------- train.py ----------
OFF = dict(jepa_future=0, jepa_tokens=64, jepa_model=DEFAULT_MODEL, jepa_weight=0.1, jepa_action_warm_steps=1000, jepa_look=1, jepa_bidir=0.0)       # train.py's defaults


def add_arguments(ap):
    g = ap.add_argument_group("what changes next, in one pass (stage 2b, run v2; jepa_future.py, V2.md section 5n)")
    g.add_argument("--jepa-future", type=int, default=OFF["jepa_future"], choices=[0, 1],
                   help="1: rows in the action expert predict how a frozen V-JEPA 2 sees the two future frames differ from the current one, in one pass and "
                        "without noise, and the action tokens read them, in training and serving alike. Needs --no-video: no Wan encoder is loaded")
    g.add_argument("--jepa-model", default=OFF["jepa_model"], help="the frozen encoder of the targets (jepa_future.MODELS); --smoke takes a tiny random one")
    g.add_argument("--jepa-weight", type=float, default=OFF["jepa_weight"], help="weight of the prediction's loss against the action loss")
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


def settle_arguments(a, error):
    """The checks of the flags above, and the loader settings they need."""
    if not 0 <= a.jepa_bidir <= 1:
        error(f"--jepa-bidir {a.jepa_bidir}: a share of the samples, 0 to 1")
    if a.jepa_bidir and not a.jepa_future:
        error("--jepa-bidir needs --jepa-future 1")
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
        check_tokens(a.jepa_tokens)
    except ValueError as e:
        error(str(e))
    if a.v2_data != "bridge":              # the loader's switches for future frames that look like the model's picture
        a.video_all = 1 if a.video_all is None else a.video_all
        a.video_augment = 1 if a.video_augment is None else a.video_augment
        if not (a.video_all and a.video_augment):
            error("--jepa-future 1 needs the loader's future frames: not --video-all 0 or --video-augment 0")


def check_resume(a, was: dict):
    """(what a resume may never change, what it may with --allow-resume-changes). A checkpoint without these settings had them off."""
    on = int(was.get("jepa_future") or 0)
    if on != a.jepa_future:
        return [f"jepa_future={on}, not {a.jepa_future}"], []
    if not on:
        return [], []
    differ = lambda ks: [f"{k}={was.get(k)}, not {getattr(a, k)}" for k in ks if was.get(k) != getattr(a, k)]
    fixed, free = differ(("jepa_tokens", "jepa_model", "video_all")), differ(("jepa_weight", "jepa_action_warm_steps"))
    share = float(was.get("jepa_bidir") or 0)          # none: a checkpoint from before the flag
    if share != a.jepa_bidir:
        free.append(f"jepa_bidir={share:g}, not {a.jepa_bidir:g}")
    if starts_again(a, was):
        free.append("jepa_look=0, not 1: the rows that predict the future start again, every other weight goes on")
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


def fvu(s: dict, more="") -> float:
    """The fraction of the change left unexplained, from sums of terms(): the mean over the future frames that have a target."""
    r = [s[f"jepa_num{more}{f}"] / s[f"jepa_den{more}{f}"] for f in range(N_FUTURE) if s[f"jepa_den{more}{f}"] > 0]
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
    out.update({f"flow_jepa_{k}": s[f"jepa_flow_{k}"] / s[f"jepa_n_{k}"] for k in ("open", "closed", "bidir") if s[f"jepa_n_{k}"]})
    return {k: round(float(v), 5) for k, v in out.items()}


@torch.no_grad()
def validate(vla, loader, enc, device, amp, share, steps=10, bidir=False) -> dict:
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
      jepa_mae_bidir, jepa_use_bidir  the sampled chunk's error under --jepa-bidir-serve 1, and bidir / real - 1. Below 0: serving both ways is better"""
    import v2 as W
    from batches import to_device
    tot: dict = {}

    def check(i, b):
        b = to_device(b, device)
        gen, got = torch.Generator().manual_seed(40_000 + i), {}
        with amp:
            b = with_targets(b, enc)
            _, img = W.image_tokens(vla, b, False)
            emb = W.lm_inputs(vla, b, img, torch.zeros(len(b["ids"])) if vla.v2.quality is not None else None)
            _, kv = vla.lm(emb, b["attn"], b["pos"], capture=True)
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
            acts = b["action_mask"].any(1)
            p = torch.tensor(W.same_robot(b, b["jepa_ok"].all(1) & acts), device=device)
            if bidir and bool((p >= 0).any()):
                q, clean, more = p.clamp(min=0), torch.full_like(one, V.S1.TAU_MIN), dict(jepa_bidir=p >= 0)
                if "action_valid" in b:
                    more["action_valid"] = b["action_valid"].bool() & b["action_valid"].bool()[q]
                for name, x in (("own", b["actions"]), ("other", b["actions"][q])):
                    _, f = vla.jepa_pass(ctx, x, clean, dict(b, **more))
                    t = vla.jepa.terms(vla.jepa.predict(f), dict(jepa_ok=(p >= 0)[:, None].expand(-1, N_FUTURE), jepa_delta=b["jepa_delta"]))
                    got.update({f"with_{name}_{k}": float(v) for k, v in t.items()})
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
            out.update(jepa_fvu_bidir_own=own, jepa_fvu_bidir_other=other, jepa_action_cond_gap=other - own)
        return {**{k: round(v, 5) for k, v in out.items() if v == v}, "jepa_frames": int(t["jepa_frames"])}
    return dict(line(tot.pop("")), per_source={k: line(t) for k, t in sorted(tot.items())}) if tot else {}
