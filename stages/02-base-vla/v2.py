"""Run v2's model and training parts (docs/decisions.md, sections 10 to 14; docs/architecture.md,
sections 8 and 9; V2.md in this folder). Everything here is behind train.py flags that are off in
v1, so a v1 run builds, draws and trains exactly as before.

  visual memory   the current frame (the model's n_image tokens: 256 with the per-patch projector,
                  64 with v1's merge) and up to 5 past frames 1 s apart, each pooled to
                  HISTORY_TOKENS = 16 tokens (V2.md, "Token budget"), with a fixed sinusoidal time offset that is zero
                  for the current frame. Past frames go through the vision encoder without a graph.
                  History dropout is the guard against copying the last action; copycat_report()
                  is the check.
  reasoning       memory -> effort, think, subtask, updated memory -> motion -> FAST, in the P13
                  format (docs/reasoning.md), with about 50% of the text dropped (25% no text, 25%
                  subtask only), a text loss on the written fields, and the action expert reading
                  whatever text is there.
  value expert    a half-width expert (about 0.15B) reading the same keys and values, with V and Q
                  tokens and a distributional TD loss over 201 return bins; an EMA copy gives TD
                  targets and advantages; the advantage's quantile q enters the LM as one quality
                  token after the input memory (pi-1, section 3.4).
  multi-robot     actions and state padded to one size with masks, an embodiment tag in the prompt;
                  normalisation per embodiment happens on the data side.

The sample format the data side hands over is in V2.md ("Interface").
"""
from __future__ import annotations

import contextlib
import copy
import math
import re
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

import vla as V
import batches as B
import wrong_text
import reason_format as RF   # noqa: E402  (vla puts the stage-0 data folder on the path)
import reason_ends as RE   # noqa: E402
from reason_ends import crop_reason   # noqa: E402

KIND_QUALITY = 5            # the quality token's slot (vla's kinds are 0 ... 4)
N_PAST = 5                  # past frames in a sample, oldest first
HISTORY_TOKENS = 16         # image tokens per past frame: its token grid average-pooled to 4 x 4
PAST_SECONDS = (5.0, 4.0, 3.0, 2.0, 1.0)
D_MAX = 32                  # shared action and state size in v2, as pi-0 pads to 32
N_BINS = 201                # return bins on [-1, 0] (pi*0.6)
# Value timing is in seconds, so robots at different frame rates get the same targets for the same
# time to go: the TD step (one re-plan of 4 actions at 5 Hz), the return scale and the failure penalty.
VALUE_STEP_S, VALUE_SCALE_S, FAIL_PENALTY_S = 0.8, 50.0, 25.0
EMBODIMENT_TAGS = {"widowx": "widowx", "google_robot": "google robot", "franka": "franka", "so100": "so100",
                   "so101": "so101", "yam": "yam two arms",
                   # one tag per source and rate (the v2 loader's OPI_V2_TAGS=split, sources.SPLIT_TAGS)
                   "google_robot_fractal": "google robot fractal 3hz", "google_robot_bcz": "google robot bc-z",
                   "franka_taco": "franka taco play", "franka_droid": "franka droid",
                   "yam_abc": "yam two arms abc", "yam_molmoact": "yam two arms molmoact",
                   "yam_raiden": "yam two arms raiden",
                   "aloha": "aloha two arms", "agibot": "agibot two arms", "r1lite": "r1 lite two arms",
                   "fr3_two_arms": "fr3 two arms",
                   # tracked human hands (sources.HAND_TAGS): the hands the chunk has
                   "human_hands": "human two hands", "human_left_hand": "human left hand", "human_right_hand": "human right hand"}
TAG_CAP = 16                # tokens of "Robot: <tag>\n"; every tag above fits (8 cut the longer split tags)
HANDS_TASK_CAP = 48         # tokens of "Task: ..." for tracked human hands: batches.TASK_CAP (32) cuts 6 to 12% of their texts, this 1 to 2%
# The optional wrist cameras (V2.md, section 5e): their current frames only, each as its own block after the external one,
# "[end] <tag> [start] [n_image tokens] [end]", or no token at all without one. The key in a raw sample -> the tag, in the
# order of the blocks: a one-arm robot has the first, a two-arm one the other two, each at full size with its side in words
# (their order alone would not say which is which when one is missing). No sample has all three.
WRIST_VIEWS = {"wrist_image": "Wrist camera:", "wrist_left_image": "Left wrist camera:", "wrist_right_image": "Right wrist camera:"}
# How the wrist cameras are shown, as a number that every checkpoint carries (train.py's arguments, "wrist_layout"). 1: until
# 26 December, a two-arm robot's two views in one picture under "Wrist camera:". 2: WRIST_VIEWS. The weights fit either way, so
# only this number can tell them apart (wrist_layout_problem). Raise it whenever the blocks change.
WRIST_LAYOUT = 2
WRIST_AUG_SEED = 1_000_003  # the wrist view's colour jitter: ImageAug(seed + this), a draw apart from the external one
WRIST_STREAM = 67           # V2Samples' random stream for wrist dropout (61, 71, 73: the other per-sample streams)
CLEAN_STREAM = 79           # the same for clean-latent dropout
# Token caps per written field (architecture.md, section 8.2): a little above the P13 word limits.
CAPS = dict(memory=240, effort=12, think=160, subtask=48, motion=100)     # subtask 24 -> 48 on 24 Dec: human step texts run longer
MAX_NEW = sum(CAPS.values())         # the longest text a training sample may hold, so the room to write it at run time
REASON_SPLIT = (0.5, 0.25, 0.25)     # full text, subtask only, no text (architecture.md, section 8.5); train.py --reason-split


def reason_split(x=None) -> tuple:
    """Three shares that add up to 1, or REASON_SPLIT for None (a run or a checkpoint without the setting)."""
    x = tuple(float(v) for v in (REASON_SPLIT if x is None else x))
    if len(x) != 3 or not all(0 <= v <= 1 for v in x) or abs(sum(x) - 1) > 1e-6:
        raise ValueError(f"{x}: give three shares from 0 to 1 that add up to 1 (full text, subtask only, no text)")
    return x


# ---------- Settings ----------
def settings_from_args(a) -> dict | None:
    """The V2Parts and sequence settings from train.py's arguments (or a checkpoint's "args"), or
    None for a v1 run (every v2 flag off)."""
    a = a if isinstance(a, dict) else vars(a)
    keys = ("history", "reasoning", "value", "quality")
    if not any(a.get(k) for k in keys) and int(a.get("act_dim") or V.ACT_DIM) == V.ACT_DIM:
        return None
    act = int(a.get("act_dim") or V.ACT_DIM)
    return dict(history=int(a.get("history") or 0), history_tokens=int(a.get("history_tokens") or HISTORY_TOKENS),
                history_grad=bool(a.get("history_grad")), history_dropout=float(a.get("history_dropout", 0.2)),
                frame_dropout=float(a.get("frame_dropout", 0.1)),
                # the wrist camera (train.py --wrist, --wrist-dropout; 0 when missing, as in older runs)
                wrist=int(a.get("wrist") or 0), wrist_dropout=float(a.get("wrist_dropout") or 0.0),
                reasoning=bool(a.get("reasoning")), reason_split=reason_split(a.get("reason_split")), corrupt_memory=float(a.get("corrupt_memory", 0.15)),
                value=bool(a.get("value")), quality=bool(a.get("quality")),
                value_width=int(a.get("value_width") or 512), value_mlp=int(a.get("value_mlp") or 1536),
                value_step=float(a.get("value_step") or VALUE_STEP_S), value_scale=float(a.get("value_scale") or VALUE_SCALE_S),
                fail_penalty=float(a.get("fail_penalty") or FAIL_PENALTY_S),
                # pad_mask (train.py --pad-mask; 1 with --recipe v2, 0 when missing as in older runs):
                # padded action steps are no attention key (action and value experts) and video
                # targets past the episode's end weigh 0 (batch keys action_valid, video_valid)
                pad_mask=int(a.get("pad_mask") or 0),
                # action_latent (train.py --action-latent; 1 with --recipe v2, 0 when missing): the actions
                # read the clean current-frame latent, so v2_example says which samples have one (has_clean)
                action_latent=int(a.get("action_latent") or 0),
                act_dim=act, state_dim=act, **stage5_settings(a), **upgrade_settings(a))


# The upgrades of 24 Dec (V2.md, section 5d) that change what a v2 sample or step trains. A missing
# key is 0 (off), so older checkpoints and runs without the flags train exactly as before.
UPGRADES_OLD = dict(instruction_dropout=0.0, action_negatives=0.0, clean_latent_dropout=0.0)
NEG_STD = 0.5            # one standard deviation of a normalised action number (1st-99th percentile -> -1 ... 1)
NEG_MIN = 0.25           # a perturbed chunk moves at least this far per valid step (root mean square), or is scaled up


def upgrade_settings(a: dict) -> dict:
    out = {k: float(a.get(k) or 0.0) for k in UPGRADES_OLD}
    out["action_noise"] = float(a.get("action_noise") or NEG_STD)
    # where the loader clips the scaled arm actions (train.py --action-clip): perturbed copies stay inside it (perturb_actions)
    out["action_clip"] = float(a.get("action_clip") or 1.0)
    for k in UPGRADES_OLD:
        if not 0.0 <= out[k] < 1.0:
            raise ValueError(f"{k} must be in [0, 1)")
    return out


# Stage 5's guards against shortcuts (V2.md, section 5b). A missing key means v2's earlier
# behaviour, so older checkpoints and runs without the flags train exactly as before.
STAGE5_OLD = dict(value_fail_share=0.0, value_sim_fail_share=0.0, wrong_instruction=0.0, return_norm="fixed",
                  return_alpha=0.4, return_fail=0.4, adv_key="source", fail_policy="bc", fail_q_max=0.2, value_memory=1,
                  demo_wrong_text_rate=-1.0)          # -1: as wrong_instruction
STAGE5_V2 = dict(value_fail_share=0.4, value_sim_fail_share=0.5, wrong_instruction=0.15, return_norm="per_key",
                 return_alpha=0.4, return_fail=0.4, adv_key="source_task", fail_policy="none", fail_q_max=0.2, value_memory=0)


def stage5_settings(a: dict) -> dict:
    out = {}
    for k, d in STAGE5_OLD.items():
        v = a.get(k)
        out[k] = d if v is None else type(d)(v)
    if out["return_norm"] not in ("fixed", "per_key"):
        raise ValueError(f"return_norm {out['return_norm']!r}: fixed or per_key")
    if out["adv_key"] not in ("source", "source_task"):
        raise ValueError(f"adv_key {out['adv_key']!r}: source or source_task")
    if out["fail_policy"] not in ("bc", "none", "low_q"):
        raise ValueError(f"fail_policy {out['fail_policy']!r}: bc, none or low_q")
    for k in ("value_fail_share", "value_sim_fail_share"):
        if not 0.0 <= out[k] < 1.0:
            raise ValueError(f"{k} must be in [0, 1)")
    q = out["demo_wrong_text_rate"]
    if q != -1 and not (0.0 < q <= out["wrong_instruction"] < 1.0):
        raise ValueError(f"demo_wrong_text_rate {q:g}: -1 (as wrong_instruction), or above 0 and at most wrong_instruction")
    return out


# ---------- The parts ----------
class ValueExpert(nn.Module):
    """pi-1's value expert (section 3.4) in the action expert's layout: one layer per LM layer,
    each reading that layer's keys and values (gradient stopped) beside its own. Its tokens: a
    learned V token, the data's clean action chunk (Linear(act_dim -> width) per step) and a learned
    Q token. V sees only the LM prefix (images, prompt, state; the input memory only with value_memory) and itself; the action
    tokens see the prefix and each other; Q sees the prefix, the actions and itself. Each of V and Q
    gives a distribution over N_BINS return bins on [-1, 0]."""

    def __init__(self, n_layers, width, heads, kv_heads, head_dim, mlp, act_dim, bins=N_BINS):
        super().__init__()
        self.width = width
        self.v_tok = nn.Parameter(torch.randn(width) * 0.02)
        self.q_tok = nn.Parameter(torch.randn(width) * 0.02)
        self.action_in = nn.Linear(act_dim, width)
        self.layers = nn.ModuleList(V.ExpertLayer(width, heads, kv_heads, head_dim, mlp) for _ in range(n_layers))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.v_head, self.q_head = nn.Linear(width, bins), nn.Linear(width, bins)
        self.fast = False                        # train.py --fast-experts (V.fast_experts)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in (self.v_head, self.q_head):     # a flat distribution at step 0, so every advantage starts at 0
            nn.init.zeros_(m.weight)

    def context(self, kv, positions, read_mask, rope):
        return V.ActionExpert.context(self, kv, positions, read_mask, rope, insulate=True)

    def forward(self, ctx, actions, vlen, rope, dim_mask=None, step_mask=None):
        """V and Q logits [B, bins] each. actions [B, chunk, act_dim], the data's clean chunk;
        vlen [B], the length of each row's value prefix (its last position is vlen - 1); step_mask
        [B, chunk] (the batch's action_valid): no token looks at a padded step's action token (past
        the episode's end or a robot's horizon), so Q reads the real steps only. None: every step."""
        Bn, C = actions.shape[:2]
        a = actions if dim_mask is None else actions * dim_mask[:, None].to(actions.dtype)
        x = torch.cat([self.v_tok.expand(Bn, 1, -1), self.action_in(a.to(self.v_tok.dtype)),
                       self.q_tok.expand(Bn, 1, -1)], 1)
        T = C + 2
        pos = vlen[:, None].to(actions.device) + torch.arange(T, device=actions.device)[None]
        cos, sin = rope(x, pos)
        own = torch.zeros(T, T, dtype=torch.bool, device=x.device)
        own[0, 0] = True                       # V: itself only
        own[1:C + 1, 1:C + 1] = True           # actions: each other
        own[C + 1, 1:] = True                  # Q: the actions and itself
        own = own.expand(Bn, 1, T, T)
        if step_mask is not None:
            sm = step_mask.to(x.device, torch.bool)
            cols = torch.cat([sm.new_ones(Bn, 1), sm, sm.new_ones(Bn, 1)], 1)
            own = own & cols[:, None, None, :]
        rm = ctx["read_mask"]
        mask = torch.cat([rm[:, None, None, :].expand(Bn, 1, T, rm.shape[1]), own], dim=-1)
        if self.fast and ctx.get("rope") is not None:       # one function, no mask tensor: V, the actions and Q read different keys
            x = V.FL.run_stack(self.layers, x, ctx["kv"], cos, sin, V.FL.unmask(mask, [1, C, 1]), ctx["rope"])
        else:
            for layer, (k, v) in zip(self.layers, ctx["kv"]):
                x = layer(x, k, v, cos, sin, mask, None, ctx.get("rope"))
        h = self.norm(x)
        return self.v_head(h[:, 0]).float(), self.q_head(h[:, C + 1]).float()


class V2Parts(nn.Module):
    """What v2 adds to the stage-2b model. Built by vla.VLA from its own seed, after every v1 part,
    so the v1 parts start as in a v1 run with the same seed."""

    def __init__(self, lm, s, act_dim):
        super().__init__()
        self.s = dict(s)
        self.width = lm.width
        self.history, self.history_tokens = int(s.get("history", 0)), int(s.get("history_tokens", HISTORY_TOKENS))
        self.register_buffer("word_rms", torch.ones(()))
        tiny = bool(s.get("tiny"))
        self.value = self.quality = None
        if s.get("value"):
            w, mlp = (16, 32) if tiny else (int(s.get("value_width", 512)), int(s.get("value_mlp", 1536)))
            # Query heads pinned to 16 (V.VALUE_HEADS; Qwen3-1.7B has 16 itself, so its value expert is
            # unchanged); with Qwen3-4B's 32 heads it would be about 0.27B instead of 0.20B.
            heads = lm.heads if tiny else int(s.get("value_heads") or V.VALUE_HEADS)
            self.value = ValueExpert(lm.n_layers, w, heads, lm.kv_heads, lm.head_dim, mlp, act_dim)
        if s.get("quality"):
            hid = 16 if tiny else 256
            self.quality = nn.Sequential(nn.Linear(3, hid), nn.SiLU(), nn.Linear(hid, lm.width))
            nn.init.zeros_(self.quality[-1].weight)     # the quality token starts as a zero vector
            nn.init.zeros_(self.quality[-1].bias)

    def groups(self) -> dict:
        d = {}
        if self.value is not None:
            d["value"] = list(self.value.parameters())
        if self.quality is not None:
            d["quality"] = list(self.quality.parameters())
        return d

    def time_embedding(self, seconds):
        """A fixed sinusoid of the time before now, zero at 0 s (MEM sets e(0) = 0): sin(w t) and
        1 - cos(w t) at periods from 0.5 s to 100 s, at half the root mean square of the word vectors."""
        H = self.width
        frac = torch.linspace(0, 1, H // 2, device=seconds.device, dtype=torch.float32)
        period = 0.5 * (100.0 / 0.5) ** frac
        ang = seconds.float()[:, None] * (2 * math.pi / period)[None]
        e = torch.cat([ang.sin(), 1 - ang.cos()], -1)
        return e * (0.5 * self.word_rms.float())

    def pool(self, tok):
        """[P, N, H] -> [P, history_tokens, H]: average pooling of the square token grid (16 x 16 with
        the per-patch projector, 8 x 8 with v1's merge) to sqrt(history_tokens) on a side (4 x 4)."""
        n = self.history_tokens
        if n == tok.shape[1]:
            return tok
        P, N, H = tok.shape
        g, s = int(round(math.sqrt(N))), int(round(math.sqrt(n)))
        x = tok.view(P, g, g, H).permute(0, 3, 1, 2)
        if torch.are_deterministic_algorithms_enabled() and g % s == 0:       # train.py --deterministic: the pooling's
            x = x.unflatten(3, (s, -1)).unflatten(2, (s, -1)).mean((3, 5))    # backward pass on a GPU is not
        else:
            x = F.adaptive_avg_pool2d(x, s)
        return x.permute(0, 2, 3, 1).reshape(P, s * s, H)

    def quality_embed(self, q):
        f = torch.stack([q, q * q, torch.sin(math.pi * q)], -1).to(self.quality[0].weight.dtype)
        return self.quality(f)


# ---------- Value distributions ----------
def atoms(device=None, n=N_BINS):
    return torch.linspace(-1.0, 0.0, n, device=device)


def two_hot(x, n=N_BINS):
    """Values in [-1, 0] -> [..., n] two-hot distributions on the bins."""
    pos = (x.float().clamp(-1, 0) + 1) * (n - 1)
    lo = pos.floor().clamp(0, n - 1)
    hi = (lo + 1).clamp(max=n - 1)
    w = pos - lo
    out = torch.zeros(*x.shape, n, device=x.device)
    out.scatter_add_(-1, lo.long()[..., None], (1 - w)[..., None])
    out.scatter_add_(-1, hi.long()[..., None], w[..., None])
    return out


def project(probs, shift, n=N_BINS):
    """The distribution of shift + Z (Z ~ probs over the bins), clipped to [-1, 0] and put back
    onto the bins (C51's projection). probs [B, n], shift [B]. Always in float32: under a GPU's
    bfloat16 autocast the einsum would otherwise run in bfloat16 and the result could not go into
    value_loss's float32 targets (the first v2 run on GPUs stopped there, 23 Dec)."""
    z = atoms(probs.device, n)[None] + shift[:, None].float()
    with torch.autocast(probs.device.type, enabled=False):
        return torch.einsum("bi,bij->bj", probs.float(), two_hot(z, n))


def expectation(logits):
    return (logits.float().softmax(-1) * atoms(logits.device, logits.shape[-1])).sum(-1)


def td_frames(fps, step_s=VALUE_STEP_S):
    """The TD step in frames at this frame rate: the nearest whole number of frames to step_s seconds."""
    return max(1, int(round(step_s * float(fps))))


def scaled_return(frame, ep_len, success, fps, scale=VALUE_SCALE_S, fail=FAIL_PENALTY_S):
    """Return to go in seconds: -1 per second left, -fail seconds at a failed end, divided by scale
    (seconds), clipped to [-1, 0]."""
    g = -(ep_len - 1 - frame) / float(fps) - (0.0 if success else fail)
    return float(np.clip(g / scale, -1.0, 0.0))


def keyed_return(frame, ep_len, success, fps, t_ref, alpha=0.4, fail=0.4):
    """Return to go normalised per (source, task): the time to go in units of t_ref, the typical
    length in seconds of a successful episode of that source and task (value['t_ref']), times
    alpha, minus `fail` at a failed end, clipped to [-1, 0]. A typical success starts at -alpha on
    every source, so V cannot tell real from simulated data by how long its tasks take."""
    g = -alpha * (ep_len - 1 - frame) / float(fps) / float(t_ref) - (0.0 if success else fail)
    return float(np.clip(g, -1.0, 0.0))


def reference_times(seconds: dict, task: dict, success: dict, min_eps=5) -> dict:
    """{episode: t_ref}: the median length (seconds) of the successful episodes of the same task when
    there are at least min_eps of them, else of every successful episode given, else of every episode.
    seconds, task, success: {episode: value} for one source."""
    ok = [e for e in seconds if success.get(e, True)]
    base = float(np.median([seconds[e] for e in (ok or list(seconds))])) if seconds else 1.0
    by = {}
    for e in ok:
        by.setdefault(task.get(e, ""), []).append(seconds[e])
    med = {t: float(np.median(v)) for t, v in by.items() if len(v) >= min_eps}
    return {e: max(med.get(task.get(e, ""), base), 0.2) for e in seconds}


class AdvantageBuffer:
    """The latest advantages per source key; a new advantage's quantile is its rank among them.
    With tasks given, each (source key, task) also keeps its own shorter buffer, and an advantage is
    ranked within its task once that buffer holds min_task values (within its source before that),
    so a task that is simply easier does not take every high quantile. Task buffers are kept for the
    max_tasks most recently seen tasks."""

    def __init__(self, size=4096, task_size=256, min_task=32, max_tasks=20_000):
        self.size, self.data = size, {}
        self.task_size, self.min_task, self.max_tasks = task_size, min_task, max_tasks
        self.tasks: dict[str, list] = {}

    @staticmethod
    def _rank(buf, a):
        return 0.5 if buf is None or not len(buf) else float((np.asarray(buf) < a).mean())

    def rank_and_push(self, keys, adv, tasks=None):
        r = self.rank(keys, adv, tasks)
        self.push(keys, adv, tasks)
        return r

    def rank(self, keys, adv, tasks=None):
        """The quantile of each advantage among the buffered ones, without adding it."""
        r = np.zeros(len(keys), np.float32)
        for i, (k, a) in enumerate(zip(keys, adv)):
            tb = self.tasks.get(f"{k}|{tasks[i]}") if tasks is not None else None
            r[i] = self._rank(tb, a) if tb is not None and len(tb) >= self.min_task else self._rank(self.data.get(k), a)
        return r

    def push(self, keys, adv, tasks=None):
        for i, (k, a) in enumerate(zip(keys, adv)):
            buf = self.data.setdefault(k, [])
            buf.append(float(a))
            if len(buf) > self.size:
                del buf[: len(buf) - self.size]
            if tasks is not None:
                tk = f"{k}|{tasks[i]}"
                tb = self.tasks.pop(tk, [])          # re-inserted last: the most recently seen
                tb.append(float(a))
                self.tasks[tk] = tb[-self.task_size:]
                while len(self.tasks) > self.max_tasks:
                    self.tasks.pop(next(iter(self.tasks)))

    def state_dict(self):
        d = {k: list(v) for k, v in self.data.items()}
        if self.tasks:
            d["\x00tasks"] = {k: list(v) for k, v in self.tasks.items()}
        return d

    def load_state_dict(self, d):
        d = dict(d)
        self.tasks = {k: list(v) for k, v in d.pop("\x00tasks", {}).items()}
        self.data = {k: list(v) for k, v in d.items()}


# Value sources that hold as many successes as failures of the same robots, scenes and tasks. Each is a balance
# domain of its own, at 50/50 (stages/06-v2-data/sources.py names them; test_v2 checks that the two agree).
# ArmnetBench's wins and failures are two sources (demonstrations and value only) of one booth: they share one.
PAIRED_DOMAINS = ("soar_paired", "roboarena_paired", "robocolosseum_franka_paired", "robocolosseum_yam_paired",
                  "armnetbench_paired", "raiden_paired")
# Paired domains of sources that are not in the launch mix (sources.Source.view_of): balanced and measured in the same way, and left out of the mean
# over PAIRED_DOMAINS, so that number stays comparable.
VIEW_DOMAINS = ("yam_abc_mistake_paired",)


REAL_ALONE = 0.24                # OutcomeBalance: the share of the value weight for "real" when it has no failures


class OutcomeBalance:
    """Weights for the value loss that give real failures `real` and simulated failures `sim` of the
    value weight within their own domain (V2.md, section 5b), so V learns success against failure
    inside each domain and not "simulator picture = bad". The failure rate of each domain is a running
    count (decay per step) over the genuine value samples (not the wrong-instruction negatives); the
    rarer outcome keeps weight 1 and the commoner one is scaled down. A share of 0 leaves that domain
    unweighted. Every paired source (PAIRED_DOMAINS: SOAR, RoboArena, RoboColosseum's Franka and its YAM, ArmnetBench, Raiden) is a
    domain of its own when `real` is weighted: its store holds as many
    successes as failures, and at a target of 0.5 they stay equal in weight whatever the filters took.
    Counted as "real", its wins would be turned down with the demonstrations (about 1 failure in 10 draws),
    so SOAR, say, as a whole would vote for failure, and V could learn SOAR's look instead. Weights are rescaled to mean 1 over the value samples of the whole step (Trainer.balance_step: every
    micro-batch of every GPU), so the loss keeps its size. Over each micro-batch of 32 on its own, one with a
    failure was scaled down and one without was scaled up: real failures got 25% of the real weight, not 40%.

    "real" may have no failure at all (droid_fail is at 0 since 25 December). Its wins then have nothing to be balanced
    against; at weight 1 they would hold 89% of the value weight. They are scaled down (never up) to `real_alone` of the
    expected value weight instead: 25% of the weight on the launch mix's draws, what real wins held with droid_fail."""

    def __init__(self, real=0.0, sim=0.0, decay=0.99, real_alone=REAL_ALONE):
        self.target = dict(real=float(real), sim=float(sim), **{d: 0.5 if real > 0 else 0.0 for d in PAIRED_DOMAINS + VIEW_DOMAINS})
        self.decay, self.real_alone = decay, float(real_alone)
        self.counts = {d: [0.0, 0.0] for d in self.target}      # [failures, all]

    def active(self):
        return any(t > 0 for t in self.target.values())

    def total(self, d):
        """The running value weight of domain d: its samples times the weights below."""
        (f, n), t = self.counts[d], self.target[d]
        if t <= 0 or f <= 0 or f >= n:
            return n
        return f / t if f / n < t else (n - f) / (1 - t)

    def alone(self):
        """The weight of a win of "real" while no real failure has been counted."""
        n = self.counts["real"][1]
        rest = sum(self.total(d) for d in self.target if d != "real")
        if n <= 0 or rest <= 0:                       # nothing else to weigh it against (Bridge on its own)
            return 1.0
        return min(1.0, self.real_alone / (1 - self.real_alone) * rest / n)

    def update(self, domains, success, genuine):
        for d in self.target:
            m = [dm == d and g for dm, g in zip(domains, genuine)]
            n = float(sum(m))
            f = float(sum(x for x, s in zip(m, success) if x and not s))
            c = self.counts[d]
            c[0], c[1] = self.decay * c[0] + f, self.decay * c[1] + n

    def weights(self, domains, success, has, scale=None):
        """Per sample: the weight of its outcome in its domain (1 where no target or no value data), times
        `scale`; without it, over the mean of these samples. has: value_shares' numbers, or whether each has value data."""
        w = np.ones(len(domains), np.float32)
        for i, (d, s, h) in enumerate(zip(domains, success, has)):
            t = self.target.get(d, 0.0)
            if not h or t <= 0:
                continue
            f, n = self.counts[d]
            p = f / n if n > 0 else 0.0
            if d == "real" and f <= 0:
                w[i] = self.alone()
                continue
            if p <= 0.0 or p >= 1.0:
                continue
            if p < t:
                w[i] = 1.0 if not s else p * (1 - t) / (t * (1 - p))
            else:
                w[i] = 1.0 if s else t * (1 - p) / ((1 - t) * p)
        hm = np.asarray(has, bool)
        w = w * np.asarray(has, np.float32)
        if hm.any():
            w[hm] = w[hm] / w[hm].mean() if scale is None else w[hm] * scale
        w[~hm] = 0.0
        return w

    def state_dict(self):
        return dict(counts={k: list(v) for k, v in self.counts.items()})

    def load_state_dict(self, d):
        for k, v in (d or {}).get("counts", {}).items():
            self.counts[k] = list(v)


def value_shares(b) -> list:
    """Per sample of a batch (on the CPU), what it counts for in the value loss before OutcomeBalance: whether it has value data
    or, with --demo-wrong-text-rate, that times its weight (wrong_text_rate)."""
    has = b["v_has"].tolist()
    return [h * w for h, w in zip(has, b["v_weight"].tolist())] if "v_weight" in b else has


class ValueEma(nn.Module):
    """The slow copy of the value expert: TD targets and advantages. Never trained by the optimiser."""

    def __init__(self, value):
        super().__init__()
        self.value = copy.deepcopy(value)
        for p in self.value.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, value, decay):
        t, s = [V.local(x) for x in self.value.parameters()], [V.local(x) for x in value.parameters()]
        torch._foreach_lerp_(t, s, 1.0 - decay)


# ---------- Sequences ----------
def corrupt_memory(text, rng):
    """A wrong input memory with the correct target (MEM): flip one plan flag, or drop one object
    line. Returns the text unchanged if there is nothing to corrupt."""
    lines = text.split("\n")
    flags = [i for i, l in enumerate(lines) if l.startswith(("[x] ", "[ ] "))]
    objs = [i for i, l in enumerate(lines) if ": " in l and not l.startswith(("<", "["))]
    if not flags and not objs:
        return text
    if flags and (not objs or rng.random() < 0.5):
        i = flags[int(rng.integers(len(flags)))]
        lines[i] = ("[ ] " if lines[i].startswith("[x] ") else "[x] ") + lines[i][4:]
    else:
        del lines[objs[int(rng.integers(len(objs)))]]
    return "\n".join(lines)


def reason_pieces(r, mode, rng=None, corrupt=0.0):
    """(input memory text or None, [(text, written?, cap)]) for a sample's reasoning dict r and a
    mode: "full", "subtask" or "none". r["role"]: "task" (a task-level step: writes effort, think,
    subtask, the updated memory and motion), "motion" (reads the latest subtask, writes motion) or
    "context" (between keyframes: the latest subtask and motion as context, nothing written)."""
    if r is None or mode == "none":
        return None, []
    if r.get("subtask_only"):                 # human step texts: no thinking, memory or motion text exists for them
        mode = "subtask"
    role = r["role"]
    write = role in ("task", "motion")
    sub = (r.get("subtask") if role == "task" else r.get("latest_subtask")) or ""
    if mode == "subtask":
        return None, [(f"<subtask>{sub.strip().lower()}</subtask>\n", write, CAPS["subtask"])]
    mem = r.get("memory_in") or RF.render_memory(None)
    if role == "task":
        if rng is not None and corrupt and rng.random() < corrupt:
            mem = corrupt_memory(mem, rng)
        return mem, [(f"<effort>{r.get('effort') or 'low'}</effort>\n", True, CAPS["effort"]),
                     (f"<think>{r.get('think') or ''}</think>\n", True, CAPS["think"]),
                     (f"<subtask>{sub.strip().lower()}</subtask>\n", True, CAPS["subtask"]),
                     ((r.get("memory_out") or RF.render_memory(None)) + "\n", True, CAPS["memory"]),
                     (RF.render_motion(r.get("motion") or "") + "\n", True, CAPS["motion"])]
    return mem, [(f"<subtask>{sub.strip().lower()}</subtask>\n", False, CAPS["subtask"]),
                 (RF.render_motion(r.get("motion") or "") + "\n", role == "motion", CAPS["motion"])]


def task_text(text) -> str:
    """An instruction as a task key: lower case, single spaces, no full stop."""
    return " ".join(str(text or "").split()).lower().rstrip(".").strip()


def value_domain(v: dict) -> str:
    """"real", "sim" or one of PAIRED_DOMAINS for a value dict: its own `domain`, else "sim" for practice runs (keys with
    "practice" or "sim") and "real" for everything else."""
    d = v.get("domain")
    if d:
        return str(d)
    k = str(v.get("key", ""))
    return "sim" if ("practice" in k.split("/") or k.startswith("sim")) else "real"


def policy_role(v, s) -> tuple[bool, bool]:
    """(policy targets kept, failure trained at a low q) for a sample's value dict under the settings.
    Successes of a behaviour-cloning source keep their targets. A wrong-instruction negative never
    does. A failure (or a value-only source: value['bc'] False): with fail_policy "bc" as before (v2
    until 21 Dec: every sample trains the policy), "none" (v2's default since 25 Dec) value only, "low_q" the policy at a low
    quality level only (q in (0, fail_q_max], never 0 or 1), which needs the quality token; without
    it the failure is value only."""
    if v is None:
        return True, False
    if v.get("wrong_instruction") or v.get("value_only"):      # value_only: a source that never trains the policy
        return False, False
    ok = bool(v.get("success", True)) and bool(v.get("bc", True))
    if ok:
        return True, False
    mode = s.get("fail_policy", "bc")
    if mode == "bc":
        return True, False
    if mode == "low_q" and s.get("quality"):
        return True, True
    return False, False


def wrong_text_rate(v, s) -> tuple[float, float, float]:
    """(chance that a sample with the value dict v gets a wrong instruction, the value weight of one that does, of one that does
    not). With demo_wrong_text_rate q set, an ordinary robot demonstration (a success of a source that trains the policy, outside
    the paired domains and the practice runs) is swapped at q and not at wrong_instruction p. The weights p / q and
    (1 - p) / (1 - q) undo that in the value loss: in expectation each demonstration teaches V and Q what it does at p."""
    p, q = float(s.get("wrong_instruction", 0.0)), float(s.get("demo_wrong_text_rate", -1.0))
    if q <= 0 or v is None or v.get("value_only") or not is_demonstration(dict(value=v)) or value_domain(v) != "real":
        return p, 1.0, 1.0
    return q, p / q, (1 - p) / (1 - q)


def wrong_instruction(raw: dict, other: str) -> dict:
    """A wrong-instruction negative (V2.md, section 5b): the same frames with another instruction of
    the same source, trained towards the failure return with no policy loss and no reasoning text,
    so V and Q have to read the instruction. Its episode id names the wrong instruction, so it forms a
    TD pair only with a negative of the same episode under the same wrong instruction. No video
    target either: the true future under the wrong instruction would teach the video tokens to
    ignore the instruction (the 23 Dec audit)."""
    v = dict(raw["value"])
    v.update(orig_success=bool(v.get("success", True)), success=False, wrong_instruction=True,
             episode=f"{v['episode']}/wrong/{task_text(other)}", task=task_text(raw["instruction"]))
    out = dict(raw, instruction=other, reason=None, codes=None, value=v)
    if "has_video" in raw:
        out["has_video"] = False           # frame-borne targets are then not encoded either (v2_example)
    return out


def is_demonstration(raw: dict) -> bool:
    """A sample that trains the policy as behaviour cloning: no value data, or a success of a
    behaviour-cloning source that is not a negative. Only these get instruction dropout."""
    v = raw.get("value")
    return v is None or (bool(v.get("success", True)) and bool(v.get("bc", True)) and not v.get("wrong_instruction"))


def shown_right(raw: dict) -> bool:
    """A sample whose recorded actions show how the task is done, so a prediction may be measured against them (copycat_report,
    view_report): it has actions, and it is a finished, successful demonstration. Not human video, a failure, a sample of a
    value-only source, a wrong-instruction negative, or an episode that ends before its task is done (`completed`)."""
    return (bool(np.asarray(raw["action_mask"]).any()) and is_demonstration(raw) and not (raw.get("value") or {}).get("value_only")
            and bool(raw.get("completed", True)))


def drop_instruction(raw: dict) -> dict:
    """Instruction dropout (V2.md, section 5d; --instruction-dropout): the same sample with an empty
    instruction ("Task: \n"), for language classifier-free guidance at run time. It keeps its policy
    targets (FAST, flow, ViT head, video) and loses what needs the instruction: the reasoning text
    (it plans for a task it is not told), the value data (V and Q must read the instruction, so they
    are not taught a value for no task; no TD pair, no advantage, so q = 0) and the ViT head's
    instruction embedding (its null vector)."""
    out = dict(raw, instruction="", reason=None, value=None, instruction_dropped=True)
    if "text_emb" in raw:
        out.update(text_emb=np.zeros_like(np.asarray(raw["text_emb"], np.float32)), has_text=False)
    return out


def wrist_layout_problem(saved: dict) -> str:
    """Why a checkpoint with the arguments `saved` cannot go on (a resume, a server) under this code's wrist blocks, or "". One
    without the wrist camera always can; one with it that names no layout was made before the number, with layout 1."""
    was = int(saved.get("wrist_layout") or 1)
    if not int(saved.get("wrist") or 0) or was == WRIST_LAYOUT:
        return ""
    return (f"the checkpoint was trained with wrist layout {was} ({'both views of a two-arm robot in one picture' if was == 1 else 'unknown to this code'}), "
            f"this code has layout {WRIST_LAYOUT} (a left and a right picture; v2.WRIST_LAYOUT)")


def wrist_views(raw: dict) -> dict:
    """{key: picture} of a raw sample's wrist views, in WRIST_VIEWS' order; empty when has_wrist is missing or False
    (wrist dropout, the wrist_off check), whatever pictures the sample still carries."""
    if not raw.get("has_wrist", False):
        return {}
    got = {k: np.asarray(raw[k], np.uint8) for k in WRIST_VIEWS if raw.get(k) is not None}
    if not got or ("wrist_image" in got and len(got) > 1):
        raise ValueError(f"has_wrist, with {sorted(got) or 'no picture'}: one of wrist_image, or wrist_left_image and wrist_right_image")
    return got


def served_wrist(got, on: bool, side: int, two: bool | None = None) -> dict:
    """For a policy server: the raw-sample keys of the wrist pictures a request brings (got: a mapping with some of
    WRIST_VIEWS' keys, or none; a missing or None one is no view), or ValueError when one cannot be used. on: the checkpoint
    was trained with the wrist camera. two: whether the robot has two wrist cameras (None: not known). A two-arm robot sends wrist_left_image and wrist_right_image, never both in one
    picture: that is not what training showed."""
    views = {k: np.asarray(got[k]) for k in WRIST_VIEWS if k in got and got[k] is not None}
    if not views:
        return {}
    if not on:
        raise ValueError(f"{', '.join(views)}: this checkpoint was trained without the wrist camera (--wrist 0)")
    if "wrist_image" in views and len(views) > 1:
        raise ValueError("wrist_image is a one-arm robot's only wrist camera; a two-arm one sends wrist_left_image and wrist_right_image")
    if two is not None and two == ("wrist_image" in views):
        raise ValueError("this robot has two wrist cameras: send wrist_left_image and wrist_right_image, each a picture of its own" if two
                         else "this robot has one wrist camera: send wrist_image")
    for k, im in views.items():
        if im.shape != (side, side, 3) or im.dtype != np.uint8:
            raise ValueError(f"{k} must be {side} x {side} x 3 uint8, got {im.shape} {im.dtype}")
    return dict(views, has_wrist=True)


def v2_example(p: B.Prompter, raw: dict, s: dict, rng=None, mode=None, keep_past=None) -> dict:
    """One training or evaluation sequence from a raw sample (V2.md, "Interface"):
        [start] [past frames, 16 tokens each, oldest first] [current frame, p.n_image] [end]
        [Wrist camera: [start] [wrist frame, p.n_image] [end]]   (s["wrist"] and a wrist view only; a two-arm
            robot: Left wrist camera: [start] [...] [end] Right wrist camera: [start] [...] [end])
        Robot: <tag>\\nTask: <instruction>\\n [STATE] <memory> ... </memory>\\n [QUALITY]
        <effort> <think> <subtask> <memory> <motion>   (or <subtask> alone, or nothing)
        [FAST codes]
    rng: training draws (history dropout, reasoning dropout, memory corruption); None = evaluation,
    every past frame the data marks valid and the reasoning in `mode` (default "full").
    keep_past: a bool mask over the 5 past frames that replaces the draws (checks)."""
    hist = int(s.get("history", 0))
    pv = np.asarray(raw.get("past_valid", np.zeros(N_PAST, bool)), bool).copy()
    if hist < N_PAST:
        pv[: N_PAST - hist] = False
    if keep_past is not None:
        pv &= np.asarray(keep_past, bool)
    elif rng is not None and hist:
        if rng.random() < s.get("history_dropout", 0.2):        # 20% of samples see 0 to 4 past frames
            k = int(rng.integers(0, N_PAST))
            pv[: N_PAST - k] = False
        pv &= rng.random(N_PAST) >= s.get("frame_dropout", 0.1)
    past_idx = np.flatnonzero(pv)
    n_img = len(past_idx) * int(s.get("history_tokens", HISTORY_TOKENS)) + p.n_image

    ids = [p.start_id] + [p.pad_id] * n_img + [p.end_id]
    kind = [V.KIND_TEXT] + [V.KIND_IMAGE] * n_img + [V.KIND_TEXT]
    # the wrist views: a block each after the external one, or no token at all (V2.md, section 5e)
    views = wrist_views(raw) if s.get("wrist") else {}
    for key in views:
        wt = p.ids(WRIST_VIEWS[key])
        ids += wt + [p.start_id] + [p.pad_id] * p.n_image + [p.end_id]
        kind += [V.KIND_TEXT] * (len(wt) + 1) + [V.KIND_IMAGE] * p.n_image + [V.KIND_TEXT]
    tag = EMBODIMENT_TAGS.get(raw.get("embodiment", "widowx"), str(raw.get("embodiment", "")).replace("_", " "))
    task_cap = HANDS_TASK_CAP if raw.get("embodiment") in ("human_hands", "human_left_hand", "human_right_hand") else B.TASK_CAP
    head = p.ids(f"Robot: {tag}\n")[:TAG_CAP] + p.ids(f"Task: {raw['instruction']}\n")[:task_cap]
    ids += head + [p.pad_id]
    kind += [V.KIND_TEXT] * len(head) + [V.KIND_STATE]
    tgt = [-100] * len(ids)

    policy, fail_q = policy_role(raw.get("value"), s)
    if not policy and s.get("fail_policy") == "none" and "has_video" in raw:
        # it feeds the value expert alone: no video target either, whose loss would train the action expert's layers
        raw = dict(raw, has_video=False, has_clean=False)
    r = raw.get("reason") if s.get("reasoning") and policy else None
    if r is None:
        mode = "none"
    elif mode is None:
        if rng is None:
            mode = "full"
        else:
            u, (full, sub, _) = rng.random(), s.get("reason_split") or REASON_SPLIT
            mode = "full" if u < full else ("subtask" if u < full + sub else "none")
    if r is not None and r.get("subtask_only") and mode != "none":
        mode = "subtask"
        if len(p.ids(f"<subtask>{r['subtask'].strip().lower()}</subtask>\n")) > CAPS["subtask"]:
            r, mode = None, "none"            # never train a text cut short
    mem, pieces = reason_pieces(r, mode, rng, s.get("corrupt_memory", 0.0) if rng is not None else 0.0)
    if any(written and len(p.ids(text)) > cap for text, written, cap in pieces):
        # the same rule for every field the model writes: add() would cut it, its closing tag too, and train the rest
        mode, mem, pieces = "none", None, []

    def add(text, loss, cap):
        toks = p.ids(text)[:cap]
        start = len(ids)
        ids.extend(toks)
        kind.extend([V.KIND_TEXT] * len(toks))
        tgt.extend([-100] * len(toks))
        if loss:
            for j, t in enumerate(toks):      # position start + j - 1 predicts token j
                tgt[start + j - 1] = t

    # The value expert reads positions 0 ... vlen - 1. The input memory stays outside (value_memory 0, --recipe v2): only a
    # demonstration with its own instruction has one, never a failure, a value-only sample or a wrong-instruction negative,
    # so a memory in the prefix would tell V and Q the outcome.
    vlen = len(ids)
    if mem is not None:
        add(mem + "\n", False, CAPS["memory"])
        if s.get("value_memory", 1):          # as before 26 Dec
            vlen = len(ids)
    if s.get("quality"):
        ids.append(p.pad_id)
        kind.append(KIND_QUALITY)
        tgt.append(-100)
    for text, loss, cap in pieces:
        add(text, loss, cap)
    prefix_len = len(ids)

    codes = raw.get("codes") if policy else None
    fast_code = [-1] * len(ids)
    fast_tgt = [-100] * len(ids)
    dropped = codes is None or len(codes) > V.FAST_MAX
    if not dropped:
        n = len(codes)
        ids += [p.pad_id] * n
        kind += [V.KIND_FAST] * n
        fast_code += list(codes)
        fast_tgt[prefix_len - 1] = codes[0] if n else V.FAST_END
        fast_tgt += list(codes[1:]) + [V.FAST_END] if n else []
    tgt += [-100] * (len(ids) - len(tgt))

    D = int(s.get("act_dim", V.ACT_DIM))
    ex = dict(ids=ids, kind=kind, fast_code=fast_code, fast_tgt=fast_tgt, reason_tgt=tgt, prefix_len=prefix_len,
              vlen=vlen, fast_dropped=codes is not None and bool(dropped), n_codes=-1 if codes is None else len(codes), reason_mode=mode,
              image=raw["image"], past_images=np.asarray(raw["past_images"])[past_idx] if len(past_idx) else
              np.zeros((0, *np.asarray(raw["image"]).shape), np.uint8),
              past_seconds=np.asarray(raw.get("past_seconds", PAST_SECONDS), np.float32)[past_idx],
              state=_pad(raw["state"], D), state_dim_mask=_pad(raw.get("state_dim_mask", np.ones(len(raw["state"]), bool)), D),
              actions=_pad(raw["actions"], D),
              action_mask=np.asarray(raw["action_mask"], bool) & policy,     # no flow or ViT loss off-policy

              action_dim_mask=_pad(raw.get("action_dim_mask", np.ones(np.asarray(raw["actions"]).shape[-1], bool)), D),
              prev_action=_pad(raw.get("prev_action", np.zeros(np.asarray(raw["actions"]).shape[-1], np.float32)), D),
              embodiment=raw.get("embodiment", "widowx"), index=raw.get("index", 0), pad_id=p.pad_id,
              source=str(raw.get("source") or raw.get("embodiment", "widowx")))
    if s.get("wrist"):
        # [views, H, W, 3], none for a sample without a wrist view: like the past frames, collate joins them over the batch
        img0 = np.asarray(raw["image"])
        for key, im in views.items():
            if im.shape != img0.shape:
                raise ValueError(f"{key} {im.shape} is not the frame's shape {img0.shape}")
        ex["wrist_images"] = np.stack(list(views.values())) if views else np.zeros((0, *img0.shape), np.uint8)
    v = raw.get("value")
    if v is not None:
        if "fps" not in raw:
            raise KeyError("a sample with value data needs 'fps': the frame rate of value['frame'] and value['ep_len']")
        fps = float(raw["fps"])
        sc = s.get("value_scale", VALUE_SCALE_S)
        n = td_frames(fps, s.get("value_step", VALUE_STEP_S))
        t_ref = v.get("t_ref")
        if s.get("return_norm", "fixed") == "per_key" and t_ref:
            al = s.get("return_alpha", 0.4)
            ret = keyed_return(v["frame"], v["ep_len"], v["success"], fps, t_ref, al, s.get("return_fail", 0.4))
            fail_ret = keyed_return(v["frame"], v["ep_len"], False, fps, t_ref, al, s.get("return_fail", 0.4))
            reward = -al * (n / fps) / float(t_ref)
        else:
            ret = scaled_return(v["frame"], v["ep_len"], v["success"], fps, sc, s.get("fail_penalty", FAIL_PENALTY_S))
            fail_ret = scaled_return(v["frame"], v["ep_len"], False, fps, sc, s.get("fail_penalty", FAIL_PENALTY_S))
            reward = -(n / fps) / sc
        key = str(v.get("key", ex["embodiment"]))
        neg = bool(v.get("wrong_instruction"))
        ex.update(v_has=True, v_return=ret, v_fail_return=fail_ret, v_reward=reward, v_step=n, v_fps=fps,
                  v_ep=int(zlib.crc32(str(v["episode"]).encode())),
                  v_frame=int(v["frame"]), v_len=int(v["ep_len"]), v_success=bool(v["success"]), v_key=key,
                  v_domain=value_domain(v), v_task=str(v.get("task") or task_text(raw["instruction"])),
                  v_neg=neg, v_fail_q=fail_q, v_orig_success=bool(v.get("orig_success", v["success"])))
    else:
        ex.update(v_has=False, v_return=0.0, v_fail_return=-1.0, v_reward=0.0, v_step=0, v_fps=1.0, v_ep=-1, v_frame=-1, v_len=0,
                  v_success=False, v_key="", v_domain="", v_task="", v_neg=False, v_fail_q=False,
                  v_orig_success=False)
    if "latents" in raw or "video_frames" in raw:
        if "latents" in raw:
            ex.update(latents=raw["latents"], has_video=bool(raw["has_video"]))
            has_clean = bool(raw.get("has_clean", raw["has_video"]))      # False: zeros (outside the latent cache)
            nf = np.asarray(raw["latents"]).shape[0] - 1
        else:
            # video targets as frames (a v2 loader source without a latent cache, V2.md section 5c): the
            # current frame and the target frames, encoded on the GPU in the training step
            # (encode_video); until then the latents are zeros
            vf = np.asarray(raw["video_frames"])
            nf = len(vf) - 1
            ex.update(latents=np.zeros((nf + 1, V.LAT_C, V.LAT_SIDE, V.LAT_SIDE), np.float16),
                      has_video=bool(raw["has_video"]))
            # with action_latent a policy sample needs its current frame's latent even when it has no video
            # target; any other sample without video is never encoded
            has_clean = ex["has_video"] or bool(s.get("action_latent") and policy)
            if has_clean:
                ex["video_frames"] = vf
                if raw.get("video_stats") is not None:      # the source's own latent statistics (--latent-stats)
                    ex["video_stats"] = np.asarray(raw["video_stats"], np.float32)
        if s.get("action_latent"):
            ex["has_clean"] = has_clean
        if s.get("pad_mask"):
            # which video targets fall inside the episode (False: past its end, a clamped copy of the
            # last frame); vla.video_loss weights each frame's tokens by it
            ex["video_valid"] = np.asarray(raw.get("video_valid", np.ones(nf, bool)), bool)
        if raw.get("future_seconds") is not None and nf:      # (at run time a sample has no targets)
            # the targets' places on the action time axis: their seconds at the sample's own rate
            # (4 and 8 steps for 0.8 and 1.6 s at 5 Hz); without future_seconds, V.VIDEO_OFFSETS
            ex["video_offsets"] = video_offsets(raw["future_seconds"], raw["fps"])
            assert len(ex["video_offsets"]) == nf, (ex["video_offsets"], nf)
    if s.get("pad_mask"):      # the real steps, on- or off-policy (action_mask is also 0 off-policy)
        ex["action_valid"] = np.asarray(raw["action_mask"], bool)
    ex["instruction_dropped"] = bool(raw.get("instruction_dropped", False))
    if "text_emb" in raw:      # the ViT head's instruction embedding (train.py --vit-head-text), optional
        ex.update(text_emb=np.asarray(raw["text_emb"], np.float32), has_text=bool(raw["has_text"]))
    return ex


def _pad(x, D):
    x = np.asarray(x)
    if x.shape[-1] == D:
        return x.copy()
    out = np.zeros((*x.shape[:-1], D), x.dtype)
    out[..., : x.shape[-1]] = x
    return out


def collate(samples):
    """batches.collate plus the v2 fields. The ViT head's instruction embedding is optional per
    sample (a robot whose loader has none): when any sample of the batch has one, the others get
    zeros and has_text False (the head's null vector)."""
    with_text = [s for s in samples if "text_emb" in s]
    if with_text and len(with_text) < len(samples):
        z = np.zeros_like(with_text[0]["text_emb"])
        samples = [s if "text_emb" in s else {**s, "text_emb": z, "has_text": False} for s in samples]
    out = B.collate(samples)
    L = out["ids"].shape[1]
    out["reason_tgt"] = torch.tensor(B.pad_to([s["reason_tgt"] for s in samples], L, -100), dtype=torch.long)
    out["vlen"] = torch.tensor([s["vlen"] for s in samples])
    out["vread_mask"] = torch.arange(L)[None] < out["vlen"][:, None]
    out["past_images"] = torch.from_numpy(np.concatenate([s["past_images"] for s in samples]))
    out["past_seconds"] = torch.from_numpy(np.concatenate([s["past_seconds"] for s in samples]))
    out["past_count"] = torch.tensor([len(s["past_images"]) for s in samples])
    if any("wrist_images" in s for s in samples):      # a wrist run (s["wrist"]): 0, 1 or 2 views each, as the past frames
        z = np.zeros((0, *np.asarray(samples[0]["image"]).shape), np.uint8)
        views = [s.get("wrist_images", z) for s in samples]
        out["wrist_images"] = torch.from_numpy(np.concatenate(views))      # [all views, H, W, 3]
        out["wrist_count"] = torch.tensor([len(v) for v in views])         # [B]
    for k in ("state_dim_mask", "action_dim_mask", "prev_action"):
        out[k] = torch.from_numpy(np.stack([s[k] for s in samples]))
    out["v_has"] = torch.tensor([s["v_has"] for s in samples])
    out["v_return"] = torch.tensor([s["v_return"] for s in samples], dtype=torch.float32)
    out["v_reward"] = torch.tensor([s["v_reward"] for s in samples], dtype=torch.float32)
    out["v_fail_return"] = torch.tensor([s.get("v_fail_return", -1.0) for s in samples], dtype=torch.float32)
    out["instr_dropped"] = torch.tensor([bool(s.get("instruction_dropped", False)) for s in samples])
    if any("neg_pick" in s for s in samples):
        out["neg_pick"] = torch.tensor([bool(s.get("neg_pick", False)) for s in samples])
        out["neg_seed"] = torch.tensor([int(s.get("neg_seed", 0)) for s in samples], dtype=torch.long)
    nxt = [-1] * len(samples)          # the TD partner: the next sample, if it is the same episode one TD step on
    for i in range(len(samples) - 1):
        a, b = samples[i], samples[i + 1]
        if "home" in a and (a["home"][0], a["home"][1] + 1) != b["home"]:
            continue                   # --sort-buckets: neighbours here only, so no link without the flag either
        if a["v_has"] and b["v_has"] and a["v_ep"] == b["v_ep"] and b["v_frame"] == a["v_frame"] + a["v_step"]:
            nxt[i] = i + 1
    out["v_next"] = torch.tensor(nxt)
    out["v_frame"] = torch.tensor([s["v_frame"] for s in samples])
    out["v_len"] = torch.tensor([s["v_len"] for s in samples])
    out["v_fps"] = torch.tensor([s["v_fps"] for s in samples], dtype=torch.float32)
    out["v_success"] = torch.tensor([s["v_success"] for s in samples])
    out["v_key"] = [s["v_key"] for s in samples]
    out["v_domain"] = [s.get("v_domain", "") for s in samples]
    out["v_task"] = [s.get("v_task", "") for s in samples]
    out["v_neg"] = torch.tensor([bool(s.get("v_neg", False)) for s in samples])
    out["v_fail_q"] = torch.tensor([bool(s.get("v_fail_q", False)) for s in samples])
    out["v_orig_success"] = torch.tensor([bool(s.get("v_orig_success", s["v_success"])) for s in samples])
    if any("v_weight" in s for s in samples):  # --demo-wrong-text-rate (value_shares)
        out["v_weight"] = torch.tensor([float(s.get("v_weight", 1.0)) for s in samples])
    out["v_epid"] = torch.tensor([s["v_ep"] for s in samples], dtype=torch.long)
    if all("home" in s for s in samples):      # --sort-buckets: where each sample would lie without it (batches.SortBuckets)
        out["home_pool"], out["home_at"] = (torch.tensor([s["home"][k] for s in samples], dtype=torch.long) for k in (0, 1))
    out["embodiment"] = [s["embodiment"] for s in samples]
    out["source"] = [s.get("source", s["embodiment"]) for s in samples]
    out["reason_mode"] = [s["reason_mode"] for s in samples]
    if all("action_valid" in s for s in samples):
        out["action_valid"] = torch.from_numpy(np.stack([s["action_valid"] for s in samples]))
    if all("has_clean" in s for s in samples):
        out["has_clean"] = torch.tensor([s["has_clean"] for s in samples])
    if all("video_valid" in s for s in samples):
        out["video_valid"] = torch.from_numpy(np.stack([s["video_valid"] for s in samples]))
    if any("video_offsets" in s for s in samples):     # a sample without its own takes V.VIDEO_OFFSETS
        out["video_offsets"] = torch.from_numpy(np.stack(
            [s["video_offsets"] if "video_offsets" in s else
             np.asarray(V.VIDEO_OFFSETS[:len(s["latents"]) - 1], np.int64) for s in samples]))
    rows = [i for i, s in enumerate(samples) if "video_frames" in s]
    if rows:       # frames for encode_video: [n, 1 + F, H, W, 3] uint8 and their rows in the batch
        out["video_frames"] = torch.from_numpy(np.stack([samples[i]["video_frames"] for i in rows]))
        out["video_rows"] = torch.tensor(rows, dtype=torch.long)
        if any("video_stats" in samples[i] for i in rows):      # [n, 2, 16]; NaN: the training statistics
            nan = np.full((2, V.LAT_C), np.nan, np.float32)
            out["video_stats"] = torch.from_numpy(np.stack([samples[i].get("video_stats", nan) for i in rows]))
    return out


def encode_video(b, encoder, stats=None):
    """The latents of the samples whose video targets came as frames (collate's video_frames and
    video_rows), by the frozen encoder (video_encoder.VideoEncoder), written over their zero
    placeholders; returns the batch without the frame keys. A batch without frames comes back
    as it is. stats (lat_mean, lat_std: the model's, the Bridge cache's): rows whose source brought
    its own latent statistics (video_stats, --latent-stats per_source) are mapped so that the
    model's normalisation gives (z - their mean) / their std (video_encoder.map_latents). train.py calls it on each robot micro-batch once it is on the device, before the
    forward pass; no graph is made (the encoder is frozen and outside the model)."""
    if "video_frames" not in b:
        return b
    b = dict(b)
    frames, rows = b.pop("video_frames"), b.pop("video_rows")
    own = b.pop("video_stats", None)
    n, k = frames.shape[:2]
    z = encoder(frames.reshape(n * k, *frames.shape[2:]))
    if own is not None and stats is not None:
        import video_encoder as VE
        own = own.to(z.device).float()
        ok = torch.isfinite(own).all(-1).all(-1).repeat_interleave(k)        # per encoded frame
        per = own.repeat_interleave(k, 0)
        z = torch.where(ok[:, None, None, None], VE.map_latents(z, per[:, 0], per[:, 1], stats[0], stats[1]).to(z.dtype), z)
    lat = b["latents"]
    if tuple(z.shape[1:]) != tuple(lat.shape[2:]) or lat.shape[1] != k:
        raise ValueError(f"encoded latents {tuple(z.shape)} do not fit the batch's {tuple(lat.shape)}")
    lat = lat.clone()
    lat[rows.to(lat.device)] = z.view(n, k, *z.shape[1:]).to(lat.device, lat.dtype)
    b["latents"] = lat
    return b


def clean_ready(vla, b):
    """The batch as an action pass outside the training step needs it (validation, checks, run time):
    with --action-latent, its frames encoded by vla.latent_encoder, so the current frame's clean latent
    is there. Any other model, or skip_clean_latent: the batch as it is."""
    if not vla.clean_route() or "video_frames" not in b:
        return b
    if vla.latent_encoder is None:
        raise RuntimeError("the actions read the current frame's latent (--action-latent): set vla.latent_encoder to "
                           "the run's video_encoder.VideoEncoder, or vla.skip_clean_latent = True")
    return encode_video(b, vla.latent_encoder, (vla.video.lat_mean, vla.video.lat_std))


def video_offsets(seconds, fps) -> np.ndarray:
    """Video targets future_seconds ahead, in action steps at the sample's rate fps (at least 1)."""
    return np.maximum(np.round(np.asarray(seconds, np.float64) * float(fps)), 1).astype(np.int64)


def head(b, n):
    """The first n samples of a collated v2 batch (train.py's vision-gradient check): the per-sample
    tensors and lists, the past frames and wrist views of those samples (past_images, past_seconds
    and wrist_images are concatenated over the batch), and TD partners that fall outside the slice dropped."""
    Bn = len(b["index"])
    n = min(int(n), Bn)
    keep = int(b["past_count"][:n].sum())
    keep_wrist = int(b["wrist_count"][:n].sum()) if "wrist_count" in b else 0
    out = {}
    for k, v in b.items():
        if k in ("video_frames", "video_rows", "video_stats"):      # the check runs no video: nothing to encode
            continue
        if k in ("past_images", "past_seconds"):
            out[k] = v[:keep]
        elif k == "wrist_images":
            out[k] = v[:keep_wrist]
        elif torch.is_tensor(v) and v.dim() and v.shape[0] == Bn:
            out[k] = v[:n]
        elif isinstance(v, list) and len(v) == Bn:
            out[k] = v[:n]
        else:
            out[k] = v
    if "has_clean" in out and "video_rows" in b:      # their latents stay zeros: the actions must not read them
        gone = b["video_rows"][b["video_rows"] < n]
        out["has_clean"] = out["has_clean"].clone()
        out["has_clean"][gone.to(out["has_clean"].device)] = False
    out["v_next"] = torch.where(out["v_next"] < n, out["v_next"], torch.full_like(out["v_next"], -1))
    return out


def read_sample(src, i, draw=None, seed=0):
    """(index, src.get(index, draw)): sample i, or another one of its source if its pictures cannot be read
    (batches.read_or_replace)."""
    other = lambda g: src.substitute(int(i), g) if hasattr(src, "substitute") else g.integers(len(src))
    return B.read_or_replace(lambda j: src.get(j, draw), int(i), other, (seed, int(i) if draw is None else int(draw)))


class V2Samples(Dataset):
    """Raw samples (V2.md, "Interface") as v2 sequences. A key is (index, draw number); the draw
    seeds history dropout, reasoning dropout, memory corruption and the source's augmentation, so a
    resumed run sees the same sequences. train=False: no draws (validation). batches.SortBuckets' keys go on with the draw's
    home micro-batch and its place there, which the sample brings to collate and which change nothing in it."""

    def __init__(self, source, prompter, settings, seed=0, train=True):
        self.src, self.p, self.s, self.seed, self.train = source, prompter, settings, seed, train

    def __len__(self):
        return len(self.src)

    def __getitem__(self, key):
        i, draw = (int(key[0]), int(key[1])) if isinstance(key, tuple) else (int(key), None)
        asked = i
        i, raw = read_sample(self.src, i, draw if self.train else None, self.seed)
        (p_wrong, w_wrong, w_true), weight = wrong_text_rate(raw.get("value"), self.s), 1.0
        if self.train and p_wrong > 0 and raw.get("value") is not None and hasattr(self.src, "other_instruction"):
            # its own random stream, so every other draw stays as it was without negatives
            g = np.random.default_rng((self.seed, 61, i if draw is None else draw))
            weight = w_true
            if g.random() < p_wrong:
                weight = w_wrong           # by the draw, also where the source has no other instruction
                other = self.src.other_instruction(i, int(g.integers(1 << 31)))
                if other:
                    raw = wrong_instruction(raw, other)
        p_drop = float(self.s.get("instruction_dropout", 0.0))
        if self.train and p_drop > 0 and not (raw.get("value") or {}).get("wrong_instruction"):
            # its own random stream too; never a negative, a failure or a value-only sample
            g = np.random.default_rng((self.seed, 71, i if draw is None else draw))
            if g.random() < p_drop and is_demonstration(raw):
                raw = drop_instruction(raw)
        p_wrist = float(self.s.get("wrist_dropout", 0.0))
        if self.train and p_wrist > 0 and self.s.get("wrist") and raw.get("has_wrist"):
            # wrist dropout (never the external view), from its own stream too; both wrists of a two-arm robot together
            if np.random.default_rng((self.seed, WRIST_STREAM, i if draw is None else draw)).random() < p_wrist:
                raw = dict(raw, has_wrist=False)
        rng = np.random.default_rng((self.seed, 9, i if draw is None else draw)) if self.train else None
        ex = v2_example(self.p, raw, self.s, rng)
        p_clean = float(self.s.get("clean_latent_dropout", 0.0))
        if self.train and p_clean > 0 and ex.get("has_clean") and np.any(ex["action_mask"]):
            # clean-latent dropout, from its own stream: the actions do not see the current frame's latent. The video
            # loss stays, so the frames are left unencoded only where no video target needs them.
            if np.random.default_rng((self.seed, CLEAN_STREAM, i if draw is None else draw)).random() < p_clean:
                ex["has_clean"] = False
                if not ex["has_video"]:
                    ex.pop("video_frames", None), ex.pop("video_stats", None)
        p_neg = float(self.s.get("action_negatives", 0.0))
        if self.train and p_neg > 0:
            # perturbed-action negatives (Trainer: v2.negatives): whether this sample brings one, and the
            # seed of its edits, from its own stream as well
            g = np.random.default_rng((self.seed, 73, i if draw is None else draw))
            ex.update(neg_pick=bool(g.random() < p_neg and ex["v_has"] and not ex["v_neg"]), neg_seed=int(g.integers(1 << 62)))
        if self.train and self.s.get("demo_wrong_text_rate", -1.0) > 0:
            ex["v_weight"] = weight
        if i != asked:
            ex["substituted"] = True
        if isinstance(key, tuple) and len(key) == 4:
            ex["home"] = (int(key[2]), int(key[3]))
        return ex


BIG_POOL = 1 << 22          # a pool above this gets its order computed (shuffled), not kept in memory


def shuffled(at, n, seed, epoch):
    """Places `at` (an int array in 0 ... n - 1) of a random order of range(n), without keeping the order: a
    keyed one-to-one map (a Feistel network of 6 rounds over the next power of 4, walked until it lands under n).
    The order is a function of (seed, epoch) alone, and every index comes exactly once in 0 ... n - 1."""
    half = np.uint64(max(1, (int(n - 1).bit_length() + 1) // 2))
    low = np.uint64((1 << int(half)) - 1)
    keys = np.random.default_rng((seed, epoch, 0xFE15)).integers(0, 1 << 63, 6, dtype=np.uint64)

    def rounds(x):
        a, b = x >> half, x & low
        for k in keys:
            h = (b + k) * np.uint64(0x9E3779B97F4A7C15)      # splitmix64's mixer (uint64 wraps)
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            a, b = b, a ^ ((h ^ (h >> np.uint64(31))) & low)
        return (a << half) | b
    x = rounds(np.asarray(at).astype(np.uint64))
    out = x >= n
    while out.any():
        x[out] = rounds(x[out])
        out = x >= n
    return x.astype(np.int64)


def _order(pool, seed, start):
    """As stage 1's ResumableOrder: a fresh random order of the pool on every pass, from any position. The order of a
    pool above BIG_POOL is computed as it is read (shuffled): the v2 mix has over 100 million slots, and every GPU's
    process would keep two orders of them."""
    n, pos = len(pool), int(start)
    if n > BIG_POOL:
        while True:
            epoch, k = divmod(pos, n)
            m = min(n - k, 8192)
            for i in shuffled(np.arange(k, k + m), n, seed, epoch):
                yield int(pool[i])
            pos += m
    while True:
        epoch, k = divmod(pos, n)
        order = np.random.default_rng((seed, epoch)).permutation(n)
        for i in order[k:]:
            yield int(pool[i])
        pos = (epoch + 1) * n


class PairedNumbered(Sampler):
    """(index, draw number) in pairs: a sample, then its TD partner one TD step (0.8 s) later in the same
    episode (source.partner), or another random sample when there is none. Starts at any draw, so a
    resumed run continues the order (architecture.md, section 9.5: the next state's keys and values
    come from a sample the batch trains on anyway). On several GPUs train.py wraps it in
    batches.RankSlice: each rank takes its slice of every step's draws, pairs intact. turn (train.py
    --turn-boost): (index, draw number) -> the index to draw instead, for every draw but a TD partner."""

    def __init__(self, pool, seed, partner, start=0, turn=None):
        self.pool = pool if isinstance(pool, range) else np.asarray(pool)          # a range takes no memory
        self.seed, self.partner, self.start = seed, partner, int(start)
        self.turn = turn

    def __iter__(self):
        m, odd = divmod(self.start, 2)
        a, b = _order(self.pool, self.seed, m), _order(self.pool, self.seed + 99, m)
        k, first = self.start, True
        while True:
            i, j = next(a), next(b)
            if self.turn is not None:
                at = k - (1 if (first and odd) else 0)          # the pair's first draw, also on a resume inside it
                i, j = self.turn(i, at), self.turn(j, at + 1)
            p = self.partner(i)
            if not (first and odd):
                yield (i, k)
                k += 1
            yield (p if p >= 0 else j, k)
            k += 1
            first = False


# ---------- FrameSkip: frame-importance sampling (V2.md, section 5d) ----------
def _frame_importance():
    import sys
    d = str(V.REPO / "stages" / "06-v2-data")
    if d not in sys.path:
        sys.path.insert(0, d)
    import frame_importance as FI
    return FI


class Pruned:
    """A v2 source with a second index range for FrameSkip's pruned steps: index i < N is the
    source's own sample i; index N + i is sample snap[i], the kept frame a pruned step draws instead
    (frame_importance.py, the source's frame_importance()). A TD partner is always the partner of the
    frame drawn, in the first range (never pruned), so V and Q bootstrap from the true next state.
    N is the source's `span` where it takes indices past its length (V2Mix), else its length.
    Everything else is the source's (__getattr__)."""

    def __init__(self, src, snap):
        self.src, self.snap = src, np.asarray(snap)
        self.N = getattr(src, "span", len(src))
        assert len(self.snap) == len(src)

    def __len__(self):
        return len(self.src)

    def base(self, i):
        i = int(i)
        return i if i < self.N else int(self.snap[i - self.N])

    def get(self, i, draw=None):
        return self.src.get(self.base(i), draw)

    def partner(self, i):
        return self.src.partner(self.base(i))

    def outline(self, i, draw=None):
        return self.src.outline(self.base(i), draw)

    def substitute(self, i, g):
        fn = getattr(self.src, "substitute", None)
        return fn(self.base(i), g) if fn is not None else int(g.integers(len(self.src)))

    def other_instruction(self, i, draw=0):
        fn = getattr(self.src, "other_instruction", None)
        return fn(self.base(i), draw) if fn is not None else None

    def __getattr__(self, name):
        if name in ("src", "snap", "N"):
            raise AttributeError(name)
        return getattr(self.src, name)


def importance_view(src, ratio=0.2, mode="snap"):
    """(Pruned source, log lines) for --frame-importance: the v2 loader's mix (frame_importance) or a
    single source (importance_map); a source without scores is drawn as before, with a warning."""
    if hasattr(src, "frame_importance"):
        snap, info = src.frame_importance(ratio, mode)
    else:
        m, inf = src.importance_map(ratio, mode)
        snap, info = (np.arange(len(src)) if m is None else m), {"source": inf}
    lines = [f"frame importance: {name}: " + (f"top {ratio:.0%} of each episode kept ({inf.get('kept', 0):.1%} of rows), "
                                              f"{mode}" + "".join(f", {k} {v}" for k, v in inf.items()
                                                                  if k not in ("pruned", "kept") and v)
                                              if inf.get("pruned") else f"every frame ({inf.get('why')})")
             for name, inf in info.items()]
    if not any(inf.get("pruned") for inf in info.values()):
        lines.append("WARNING frame importance: no source has scores; run stages/06-v2-data/frame_importance.py")
    moved = float((np.asarray(snap) != np.arange(len(snap))).mean()) if len(snap) else 0.0
    lines.append(f"frame importance: a pruned step moves {moved:.1%} of its draws to a kept frame")
    return Pruned(src, snap), lines


def importance_step(step, warmup, cycle):
    """True when optimiser step `step` (0-based) draws pruned frames: after `warmup` steps on every
    frame, every step but the last of each `cycle` (FrameSkip: 5 pruned, then 1 full-frame batch)."""
    if step < warmup:
        return False
    return cycle <= 1 or (step - warmup) % cycle != cycle - 1


class PairedImportance(PairedNumbered):
    """PairedNumbered with FrameSkip: the same pairs in the same order, but on a pruned step
    (importance_step) both draws of a pair are taken in Pruned's second range, so the first is moved
    to a kept frame and its partner is that frame's TD partner (or another random sample, also
    moved). `batch` is the step's number of draws (train.py's --batch), so step = draw // batch.
    With warmup past the run's end the draws are PairedNumbered's exactly."""

    def __init__(self, pool, seed, partner, start=0, batch=256, warmup=5000, cycle=6, N=None):
        super().__init__(pool, seed, partner, start)
        self.batch, self.warmup, self.cycle = int(batch), int(warmup), int(cycle)
        self.N = int(N if N is not None else len(pool))

    def __iter__(self):
        m, odd = divmod(self.start, 2)
        a, b = _order(self.pool, self.seed, m), _order(self.pool, self.seed + 99, m)
        k, first = self.start, True
        while True:
            i, j = next(a), next(b)
            off = self.N if importance_step((k - (1 if (first and odd) else 0)) // self.batch, self.warmup,
                                            self.cycle) else 0
            p = self.partner(i + off)
            if not (first and odd):
                yield (i + off, k)
                k += 1
            yield (p if p >= 0 else j + off, k)
            k += 1
            first = False


# ---------- What a draw costs, for sharing a step's draws out evenly (batches.RankBalance) ----------
class DrawCosts:
    """draws [(index, draw number)] -> an estimate of the GPU time of each, in LM tokens (train.py --balance-ranks). It reads
    no picture: src.outline(index, draw) says from the tables in memory what the sample holds, and the draws V2Samples
    makes from the same seeds (wrong instruction, wrist dropout, the reasoning mode) are made here too. What it leaves
    out is small or the same for every sample: the instruction's length, the FAST codes' number, the experts' own rows.
    Only the shares depend on it, never a sample or a loss, so a poor estimate costs time and nothing else.
    The weights are the parts' times on 8 x H100 (modal/V2_PREFLIGHT.md, "Where the time went") over the LM's time for
    one token, forward and backward (0.06 ms)."""
    PICTURE = 37.0          # SigLIP on one picture with its backward pass (each wrist view)
    PAST = 12.5             # SigLIP on one past frame (no graph)
    ENCODED = 22.0          # the Wan encoder on one frame
    FAST = 25.0             # the FAST codes of a policy sample, about
    PAST_KEPT = 0.8         # the share of the past frames that history dropout leaves, about
    CHARS = 3.5             # characters in a token of the reasoning text, about

    def __init__(self, src, settings, seed=0, n_image=256):
        self.src, self.s, self.seed, self.n_image = src, settings, seed, int(n_image)

    def __call__(self, draws):
        return np.array([self.one(int(i), int(k)) for i, k in draws])

    def _draw(self, stream, draw):
        return np.random.default_rng((self.seed, stream, draw))

    def both(self, draws):
        """(costs, lengths): the numbers of __call__, and each draw's estimated number of LM tokens (batches.SortBuckets)."""
        return tuple(np.array(x, np.float64) for x in zip(*(self.measure(int(k[0]), int(k[1])) for k in draws)))

    def one(self, i, draw):
        return self.measure(i, draw)[0]

    def measure(self, i, draw):
        s, o = self.s, self.src.outline(i, draw)
        v, reason, video = o["value"], o["reason"], o["video"]
        p_wrong = wrong_text_rate(v, s)[0]
        wrong = v is not None and p_wrong > 0 and self._draw(61, draw).random() < p_wrong
        policy = not wrong and policy_role(v, s)[0]
        if not policy:
            reason, video = None, video and not wrong and s.get("fail_policy") != "none"
        else:                # with action_latent a policy sample's current frame is encoded even without a video target
            video = video or bool(s.get("action_latent"))
        if reason is not None and s.get("instruction_dropout", 0.0) > 0 and is_demonstration(o):
            reason = None if self._draw(71, draw).random() < s["instruction_dropout"] else reason
        cost = self.n_image + (self.FAST if policy else 0.0) + self.ENCODED * (o["frames"] if video else 0)
        length = self.n_image + (self.FAST if policy else 0.0)
        if s.get("wrist") and o["n_wrist"] and not (s.get("wrist_dropout", 0.0) > 0
                                                    and self._draw(WRIST_STREAM, draw).random() < s["wrist_dropout"]):
            cost += o["n_wrist"] * (self.n_image + self.PICTURE)          # two for a two-arm robot
            length += o["n_wrist"] * self.n_image
        hist = min(int(s.get("history", 0)), N_PAST)
        past = np.asarray(o["past_valid"], bool)[N_PAST - hist:] if hist else np.zeros(0, bool)
        n_past = self.PAST_KEPT * past.sum()
        if reason is not None and s.get("reasoning"):
            rng = self._draw(9, draw)                       # the order of v2_example's draws
            if hist:
                if rng.random() < s.get("history_dropout", 0.2):
                    rng.integers(0, N_PAST)
                rng.random(N_PAST)
            u = rng.random()
            full, sub, _ = s.get("reason_split") or REASON_SPLIT      # as v2_example (--reason-split)
            mem, pieces = reason_pieces(reason, "full" if u < full else "subtask" if u < full + sub else "none")
            for text, _, cap in ([(mem, False, CAPS["memory"])] if mem else []) + pieces:
                cost += min(len(text) / self.CHARS, cap)
                length += min(len(text) / self.CHARS, cap)
        tokens = int(s.get("history_tokens", HISTORY_TOKENS))
        return cost + n_past * (tokens + self.PAST), length + n_past * tokens


def rank_loads(cost, world, group=2):
    """(the slowest GPU's cost over the mean, with consecutive slices, with even_shares) for one step's draw costs."""
    c = np.asarray(cost, np.float64)
    even = [c[p].sum() for p in B.even_shares(c, world, group)]
    return float(c.reshape(world, -1).sum(1).max() * world / c.sum()), float(max(even) * world / c.sum())


# ---------- Data: Bridge as a v2 source (until the v2 loader exists; the smoke runs) ----------
class BridgeV2Source:
    """BridgeFrames samples in the v2 raw format: the current frame, the 5 frames 1 to 5 s before
    it (5, 10, ..., 25 frames back at 5 Hz; frames before the episode start are marked invalid),
    the embodiment "widowx", the 7 numbers padded on the model side, the FAST codes, the
    reasoning labels of the frame if any (reasoning rows from P13's reasoning.parquet, or
    synthetic_reasoning()), and the value fields (Bridge demonstrations count as successes;
    `outcomes` overrides that per episode, for tests and practice runs)."""

    def __init__(self, frames, fast=None, codes=None, augment=None, reasoning=None, latents=None, outcomes=None,
                 source="demo", fps=5, value_step=VALUE_STEP_S, text=None, text_dropout=0.0, text_seed=0,
                 real_failures=None, video_past_end="keep", video="cache", unrated=None):
        # video (with latents given): "cache" gives the latents of the stage-3 cache (the stored frames; an episode
        # outside it has none), "frames" the current frame and the targets as video_frames with the crop and jitter
        # of `image`, for encode_video (v2_frames.build_mix, train.py --video-augment 1).
        if video not in ("cache", "frames"):
            raise ValueError(f"video={video!r}: use cache or frames")
        self.video = video
        # outcomes: {episode: success} marks episodes as simulated practice runs (domain "sim", key
        # widowx/practice); real_failures: episodes that count as real failures (tests and smoke runs;
        # real failures otherwise come from SOAR and DROID through the v2 loader).
        # unrated: episodes that train the policy but give no value data (reason_ends.unfinished: demonstrations that
        # end before their task is done; as successes they would teach V that the unfinished scene is the goal).
        # video_past_end: "keep" (as before) trains a video target past the episode's end on the clamped
        # last frame; "drop" gives such a sample has_video False. Either way video_valid says which
        # targets are real.
        self.video_past_end = video_past_end
        self.f, self.fast, self.codes, self.augment, self.latents = frames, fast, codes, augment, latents
        self.real_failures = set(int(e) for e in (real_failures or ()))
        self.unrated = set(int(e) for e in (unrated or ()))
        # text: the cached SigLIP 2 instruction embeddings for the ViT head (batches.load_text_table),
        # given as text_emb / has_text with the same per-draw dropout as batches.RobotSamples.
        self.text, self.text_dropout, self.text_seed = text, float(text_dropout), int(text_seed)
        self.fps, self.td = fps, td_frames(fps, value_step)
        self.outcomes, self.source = outcomes or {}, source
        self.reason = index_reasoning(reasoning) if reasoning is not None else {}
        # the typical length of a successful episode per task, for returns normalised per (source, task)
        starts = np.flatnonzero(np.r_[True, frames.ep[1:] != frames.ep[:-1]])
        eps = frames.ep[starts].astype(int).tolist()
        lens = frames.row_len[starts].astype(int).tolist()
        instr = getattr(frames, "episode_instruction", {}) or {}
        self.ep_task = {e: task_text(instr.get(e, "")) for e in eps}
        ok = {e: self._success(e) and e not in self.unrated for e in eps}
        sec = {e: (L - 1) / float(fps) for e, L in zip(eps, lens)}
        self.t_ref = {}
        for practice in (False, True):            # practice runs and demonstrations are separate sources
            part = [e for e in eps if (e in self.outcomes) == practice]
            self.t_ref.update(reference_times({e: sec[e] for e in part}, self.ep_task, ok))
        self._several = None                      # other_instruction: whether there is another task at all

    def _success(self, ep):
        return bool(self.outcomes.get(ep, True)) and ep not in self.real_failures

    def other_instruction(self, i, draw=0, pick=None):
        """Another instruction of this source for a wrong-instruction negative, or None: the text of a randomly drawn frame's
        episode, as written there (wrong_text.py). pick(g) gives a random frame that training draws (None: any)."""
        if self._several is None:
            self._several = len({t for t in self.ep_task.values() if t}) > 1
        if not self._several:
            return None
        pick = pick or (lambda g: int(g.integers(len(self))))
        texts = self.f.episode_instruction
        return wrong_text.other_text(lambda g: int(self.f.ep[pick(g)]), self.unrated, lambda ep, _: texts.get(ep) or "",
                             {self.ep_task.get(int(self.f.ep[i]), "")}, draw)

    def __len__(self):
        return len(self.f)

    def importance_map(self, ratio=0.2, mode="snap", rows=None):
        """FrameSkip (train.py --frame-importance) on Bridge: (int64 [len], frame -> the frame to draw
        instead, info) from the frame store's meta/frame_importance.parquet (frame_importance.py), or
        (None, info) without it. Frames with written reasoning (a task or motion keyframe of the
        reasoning rows) are always kept, so a drawn keyframe stays itself; practice runs and real
        failures (outcomes, real_failures) are never moved. rows: the frames that are sampled at all
        (v2_frames.ThinnedBridge); the map is then over those samples."""
        FI = _frame_importance()
        sc = FI.read_scores(self.f.paths.store_meta / FI.FILE) if hasattr(self.f, "paths") else None
        if sc is None:
            return None, dict(pruned=False, why=f"no {FI.FILE}")
        f = self.f
        tail = FI.tail_rows(f.ep, V.CHUNK)          # the episode's last chunk stays put (frame_importance.py)
        keep, missing = FI.keep_rows(sc, f.ep, f.frame, ratio, tail=tail)
        kf = np.zeros(len(f), bool)
        if self.reason:
            marks = {(e, fr) for e, rows in self.reason.items() for fr, _ in rows}
            kf = np.fromiter(((int(e), int(j)) in marks for e, j in zip(f.ep, f.frame)), bool, len(f))
        fixed = np.isin(f.ep, np.array(sorted(set(self.outcomes) | self.real_failures), np.int64))
        keep |= kf | fixed
        keep &= ~tail
        ep, stay = f.ep, kf | fixed
        if rows is not None:
            ep, keep, tail, stay, kf = ep[rows], keep[rows], tail[rows], stay[rows], kf[rows]
        m = FI.snap_forward(ep, keep) if mode == "snap" else FI.uniform_map(keep, tail)
        m = np.where(stay, np.arange(len(ep)), m)
        return m, dict(pruned=True, kept=round(float(keep.mean()), 4), reasoning_keyframes=int(kf.sum()),
                       episodes_without_scores=int(missing))

    def partner(self, i):
        f = self.f
        return i + self.td if int(f.frame[i]) + self.td < int(f.row_len[i]) else -1

    def outline(self, i, draw=None):
        """What sample i holds, from the tables alone (DrawCosts)."""
        f, j, L, ep = self.f, int(self.f.frame[i]), int(self.f.row_len[i]), int(self.f.ep[i])
        valid = [j + int(k) <= L - 1 for k in getattr(f, "future", (5, 10))]
        frames = 1 + len(valid) if self.latents is not None and self.video == "frames" else 0      # cached latents: no encoding
        return dict(past_valid=[j - int(round(sec * self.fps)) >= 0 for sec in PAST_SECONDS], n_wrist=0, frames=frames,
                    video=bool(frames) and (all(valid) or self.video_past_end != "drop"),
                    reason=reason_at(self.reason.get(ep), j),
                    value=None if ep in self.unrated else dict(success=self._success(ep), domain="sim" if ep in self.outcomes else "real"))

    def image(self, row):
        f = self.f
        return f.store.image(int(f.chunk[row]), int(f.offset[row]), int(f.size[row]))

    def get(self, i, draw=None):
        f = self.f
        s = f[i]
        j, L, ep = int(f.frame[i]), int(f.row_len[i]), int(f.ep[i])
        back = [int(round(sec * self.fps)) for sec in PAST_SECONDS]
        past_valid = np.array([j - k >= 0 for k in back])
        h, w = s["image"].shape[:2]
        past = np.zeros((N_PAST, h, w, 3), np.uint8)
        for n, k in enumerate(back):
            if past_valid[n]:
                past[n] = self.image(i - k)
        image = s["image"]
        if self.augment is not None:          # one draw for every frame of the sample
            stack = self.augment(np.concatenate([past, image[None]]), i if draw is None else draw)
            past, image = stack[:-1], stack[-1]
        if self.fast is None:
            codes = None
        elif self.codes is not None:
            codes = self.codes[i]
        else:
            codes = (self.fast.encode(s["actions"], "widowx") if hasattr(self.fast, "manifest")    # fast_refit.MultiFast
                     else self.fast.encode(s["actions"]))
        prev = f.action[i - 1] if j > 0 else f.action[i]
        prev = f.norm.action(prev[None])[0] if f.norm is not None else prev
        out = dict(image=image, past_images=past, past_valid=past_valid, past_seconds=np.array(PAST_SECONDS, np.float32),
                   instruction=s["instruction"], embodiment="widowx", state=s["state"],
                   state_dim_mask=np.ones(len(s["state"]), bool), actions=s["actions"], action_mask=s["action_mask"],
                   action_dim_mask=np.ones(s["actions"].shape[-1], bool), codes=codes,
                   prev_action=prev.astype(np.float32), index=i, fps=float(self.fps),
                   # the video targets' own times (0.8 and 1.6 s in the v2 loader): their place on the action axis
                   future_seconds=np.array(getattr(f, "future", (5, 10)), np.float32) / float(self.fps),
                   # the points in the text follow the picture's random crop
                   reason=crop_reason(reason_at(self.reason.get(ep), j), self.augment, i if draw is None else draw, h, w),
                   completed=self._success(ep) and ep not in self.unrated,       # shown_right; training does not read it
                   value=None if ep in self.unrated else
                         dict(episode=f"bridge/{ep}", frame=j, ep_len=L, success=self._success(ep),
                              key=f"widowx/{self.source if ep not in self.outcomes else 'practice'}",
                              domain="sim" if ep in self.outcomes else "real", task=self.ep_task.get(ep, ""),
                              t_ref=self.t_ref.get(ep)))
        if self.latents is not None and self.video == "frames":
            fut = np.stack([self.image(i - j + int(k)) for k in s["future_frames"]])
            if self.augment is not None:
                fut = self.augment(fut, i if draw is None else draw)
            valid = np.array([j + k <= L - 1 for k in f.future], bool)
            out.update(video_frames=np.concatenate([image[None], fut]), video_valid=valid,
                       has_video=bool(valid.all()) or self.video_past_end != "drop")
        elif self.latents is not None:
            has = ep in self.latents
            out["latents"] = (self.latents.frames(ep, np.r_[j, s["future_frames"]]) if has else
                              np.zeros((1 + len(s["future_frames"]), 16, 32, 32), np.float16))
            valid = np.array([j + k <= L - 1 for k in getattr(f, "future", (5, 10))], bool)
            out["video_valid"] = valid
            out["has_video"] = has and (bool(valid.all()) or self.video_past_end != "drop")
            out["has_clean"] = has            # the current frame's latent, whatever its targets
        if self.text is not None:
            row = int(s.get("text_row", -1))
            has = 0 <= row < len(self.text)
            if has and self.text_dropout > 0 and draw is not None:
                has = np.random.default_rng((self.text_seed, 5151, draw)).random() >= self.text_dropout
            out["text_emb"] = np.asarray(self.text[row], np.float32) if has else np.zeros(self.text.shape[1], np.float32)
            out["has_text"] = has
        return out


def index_reasoning(rows):
    """Reasoning rows (P13's reasoning.parquet, as dicts) -> {episode: sorted [(frame, row)]}."""
    by = {}
    for r in rows:
        by.setdefault(int(r["episode_index"]), []).append((int(r["frame"]), r))
    return {e: sorted(v, key=lambda x: x[0]) for e, v in by.items()}


def reason_at(rows, j):
    """The reasoning dict for frame j of an episode: its own keyframe if it has one (role "task" or
    "motion"), else the latest keyframe's text as context. The input memory at a motion or context
    frame is the latest task step's updated memory."""
    if not rows:
        return None
    last_task, here = None, None
    for fr, r in rows:
        if fr > j:
            break
        if r["is_task"]:
            last_task = r
        here = (fr, r)
    if here is None:
        return None
    fr, r = here
    role = ("task" if r["is_task"] else "motion") if fr == j else "context"
    if role == "task":
        return dict(role=role, memory_in=r["memory_in"], effort=r["effort"], think=r["think"], subtask=r["subtask"],
                    memory_out=r["memory_out"], motion=r["motion"], latest_subtask=r["subtask"])
    mem = last_task["memory_out"] if last_task is not None else None
    sub = r.get("latest_subtask") or (last_task["subtask"] if last_task is not None else "")
    return dict(role=role, memory_in=mem, motion=r["motion"], latest_subtask=sub)


def load_reasoning(path):
    """As v2_frames.load_reasoning, without its drops and its list of wrong gripper points (run v1's labels stay as they were): "the task
    is done" is left only on the last task step of a successful episode."""
    cols = ["episode_index", "frame", "is_task", "memory_in", "effort", "think", "subtask", "memory_out", "motion",
            "latest_subtask"]
    return RE.load_clean(path, cols)


def synthetic_reasoning(frames, episodes=None):
    """Reasoning rows in P13's reasoning.parquet layout for made-up episodes (smoke tests), written
    with reason_format's own cadence and rendering: one plan step per episode, effort high at the
    start, points on the 0-1000 grid in think and motion."""
    rows = []
    eps = np.unique(frames.ep) if episodes is None else episodes
    for ep in eps:
        ep = int(ep)
        instr = frames.episode_instruction[ep]
        import re
        found = re.search(r"\bthe (\w+ \w+)", instr)
        obj = found.group(1) if found else instr
        L = int(frames.row_len[np.flatnonzero(frames.ep == ep)[0]])
        task, motion = RF.keyframes(L)
        reply = dict(plan=[instr])
        mem_prev, sub = None, None
        for fr in motion:
            x, y = 300 + 20 * (fr % 7), 400 + 15 * (fr % 5)
            row = dict(episode_index=ep, frame=fr, is_task=fr in task, memory_in=None, effort=None, think=None,
                       subtask=None, memory_out=None)
            if fr in task:
                done = fr == task[-1]
                mem = RF.expand_memory(reply, dict(event="" if mem_prev is None else f"moved towards the {obj}",
                                                   done=[done], objects=[dict(name=obj, state="on the table")]))
                sub = "done" if done else f"reach the {obj}"
                row.update(memory_in=RF.render_memory(mem_prev), effort="high" if fr == 0 else "low",
                           think=f"The {obj} ({x}, {y}) is on the table. Reach it next.", subtask=sub,
                           memory_out=RF.render_memory(mem))
                mem_prev = mem
            row.update(latest_subtask=sub, motion=f"The gripper ({x}, {y - 100}) is open. Goal: the {obj}. Move down.")
            rows.append(row)
    return rows


# ---------- The forward pass ----------
def image_tokens(vla, b, train_vision=True):
    """SigLIP features of the current frame (for the ViT head) and the image tokens of every
    sample in slot order: its past frames (pooled, with their time embedding), then the current
    frame's n_image tokens, then those of its wrist views (none, one, or the left and the right one;
    V2.md section 5e), n_image each, through the same projector. Past frames run without a graph
    unless history_grad is on.
    The current external frames and ALL the batch's wrist views go through ONE vision-encoder call, so
    every GPU makes the same calls whether its micro-batch holds two-arm samples, one-arm samples or no
    wrist view at all (a second call on some GPUs only would hang FSDP): only the number of pictures in
    the call differs. Without a wrist view this is the call of before, bit for bit."""
    parts = vla.v2
    Bn = b["image"].shape[0]
    c = V.on_cpu(b)
    n_wrist = c["wrist_count"].tolist() if "wrist_count" in b else [0] * Bn
    if sum(n_wrist):
        f_all = vla.vision_features(torch.cat([b["image"], b["wrist_images"]]), train_vision)
        t_all = vla.projector(f_all)
        feats, cur = f_all[:Bn], t_all[:Bn]          # the ViT head and the video parts read the external view only
        wrist = torch.split(t_all[Bn:], n_wrist)
    else:
        feats = vla.vision_features(b["image"], train_vision)
        cur = vla.projector(feats)
        wrist = None
    view = lambda i: [cur[i], *wrist[i]] if wrist else [cur[i]]          # slot order: external, wrist (left, right)
    counts = c["past_count"].tolist()
    grad = train_vision and parts.s.get("history_grad", False)
    # On several GPUs every rank makes the past-frame call too, a rank without any past frame on one picture whose
    # features count nothing: under FSDP2 a call that only some ranks make can leave them waiting for each other for ever.
    idle = not sum(counts) and int(parts.s.get("history") or 0) > 0 and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
    if idle:
        with contextlib.nullcontext() if grad else torch.no_grad():
            none = vla.vision(pixel_values=V.prepare_image(b["image"][:1])).last_hidden_state
    if sum(counts):
        ctx = contextlib.nullcontext() if grad else torch.no_grad()
        with ctx:
            pf = vla.vision(pixel_values=V.prepare_image(b["past_images"])).last_hidden_state
        pt = parts.pool(vla.projector(pf))
        pt = pt + parts.time_embedding(b["past_seconds"]).to(pt.dtype)[:, None]
        per = torch.split(pt, counts)
        img = torch.cat([torch.cat([per[i].flatten(0, 1), *view(i)]) for i in range(len(counts))])
    elif wrist:                                      # a wrist view, no past frame
        img = torch.cat([x for i in range(Bn) for x in view(i)])
    else:
        img = cur.flatten(0, 1)
    if idle and none.requires_grad:              # its backward pass has the other ranks' calls as well
        img = img + 0.0 * none.sum().to(img.dtype)
    return feats, img


def lm_inputs(vla, b, img, q=None):
    """Word vectors with the image tokens, the state token, the FAST tokens and (q given) the
    quality token put in at their slots."""
    emb = vla.lm.embed(b["ids"])
    kind = b["kind"]
    if "image_at" in b:
        at = b["image_at"]
        assert len(at) == img.shape[0], f"{len(at)} image slots for {img.shape[0]} image tokens"
        emb = emb.flatten(0, 1).index_copy(0, at, img.to(emb.dtype)).view_as(emb)
    else:
        m = kind == V.KIND_IMAGE
        assert int(m.sum()) == img.shape[0], f"{int(m.sum())} image slots for {img.shape[0]} image tokens"
        emb = emb.masked_scatter(m[..., None], img.to(emb.dtype))
    k3 = kind[..., None]
    emb = torch.where(k3 == V.KIND_STATE, vla.state_lm(b["state"].to(emb.dtype)).to(emb.dtype)[:, None], emb)
    if "fast_code" in b:
        emb = torch.where(k3 == V.KIND_FAST, vla.fast_embed(b["fast_code"].clamp(min=0)).to(emb.dtype), emb)
    if q is not None:
        emb = with_quality(vla, emb, kind, q)
    return emb


def with_quality(vla, emb, kind, q):
    if vla.v2.quality is None:
        return emb
    qe = vla.v2.quality_embed(V.up(q, emb.device).float()).to(emb.dtype)
    return torch.where((kind == KIND_QUALITY)[..., None], qe[:, None], emb)


def _rows(x, idx, B):
    """x with its rows idx appended along the batch dimension (tensors whose first size is B; any
    other value, or a tensor that broadcasts over the batch, as it is), through lists, tuples, dicts."""
    if torch.is_tensor(x):
        return torch.cat([x, x[idx.to(x.device)]]) if x.dim() and x.shape[0] == B else x
    if isinstance(x, dict):
        return {k: _rows(v, idx, B) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_rows(v, idx, B) for v in x)
    return x


def value_pass(vla, b, emb, ema=None, neg=None, kv=None):
    """The value prefix (images, prompt, state; with value_memory the input memory too) through the LM without a graph,
    then the value expert (with its graph) and its slow copy on those keys and values. The quality token
    and everything after it sit beyond the value prefix, so q, the reasoning, the FAST tokens and
    the policy never reach V or Q. Returns the online V and Q logits and the slow copy's.
    neg (perturbed-action negatives, --action-negatives): dict(idx [m], actions [m, chunk, D]): rows idx
    once more with these actions, in the same value-expert call (every GPU makes one call per
    micro-batch, whatever m is); their Q logits come back as neg["q"]. No slow-copy pass for them.
    kv: the LM's keys and values of the policy's pass over the whole sequences (Trainer.one_lm_pass). The LM is
    causal and the value prefix comes first, so on the prefix they are what the pass here would give; they are cut
    to it and detached. What they hold after a row's own prefix is hidden by vread_mask, as padding is."""
    Lv = int(V.on_cpu(b)["vlen"].max())
    rm = b["vread_mask"][:, :Lv]
    if kv is not None:
        kv = [(k[:, :Lv].detach(), v[:, :Lv].detach()) for k, v in kv]
    else:
        with torch.no_grad():
            _, kv = vla.lm(emb[:, :Lv].detach(), b["attn"][:, :Lv] * rm, b["pos"][:, :Lv], capture=True,
                           lengths=b.get("vlengths"))
    dm = b.get("action_dim_mask")
    ctx = vla.v2.value.context(kv, b["pos"][:, :Lv], rm, vla.lm.rope)
    sm = b.get("action_valid")
    if neg is not None and len(neg["idx"]):
        Bn, idx = b["actions"].shape[0], V.up(neg["idx"], b["actions"].device)      # copied once, not once per tensor
        acts = torch.cat([b["actions"], V.up(neg["actions"], b["actions"].device).to(b["actions"].dtype)])
        vl, ql = vla.v2.value(_rows(ctx, idx, Bn), acts, _rows(b["vlen"], idx, Bn), vla.lm.rope,
                              _rows(dm, idx, Bn), _rows(sm, idx, Bn))
        neg["q"] = ql[Bn:]
        vl, ql = vl[:Bn], ql[:Bn]
    else:
        vl, ql = vla.v2.value(ctx, b["actions"], b["vlen"], vla.lm.rope, dm, sm)
    ev = eq = None
    if ema is not None:
        with torch.no_grad():
            ectx = ema.value.context(kv, b["pos"][:, :Lv], rm, vla.lm.rope)
            ev, eq = ema.value(ectx, b["actions"], b["vlen"], vla.lm.rope, dm, sm)
    return vl, ql, ev, eq


GRIP_SLOTS = (6, 13)     # the grippers' slots in the shared action layout: 6 on every v2 robot, 13 the right arm's on a two-arm one
NEG_OTHER = 0.2          # share of the negatives that take another sample's chunk instead of an edit


def _u(gen, lo=0.0, hi=1.0) -> float:
    return lo + (hi - lo) * float(torch.rand((), generator=gen))


def _either(gen, a, b) -> float:
    """Uniform on interval a or interval b, each with probability 1/2."""
    return _u(gen, *(a if _u(gen) < 0.5 else b))


def perturb_actions(actions, dim_mask, step_mask, gen, std=NEG_STD, rows=None, other=None, min_change=NEG_MIN,
                    clip=1.0):
    """Perturbed copies of real action chunks, the critic's low-value samples (--action-negatives; V2.md,
    section 5d). The edits follow ACWM-RM (arXiv 2610.32222): the whole chunk with probability 0.3,
    else 1 to 3 windows of 1 to 7 steps; in it each of four operators with probability 0.5 (at least
    one): Gaussian noise of a scale drawn once from U[0.25, 2.5] x std on the arm numbers; the arm
    numbers scaled by U[0.4, 0.8] or U[1.2, 1.6]; the gripper (0 ... 1; each one on a two-arm robot) flipped with probability 0.25,
    else scaled by U[0.3, 0.7] or U[1.3, 2.0]; the window's steps reversed, shuffled or rolled. With
    probability NEG_OTHER the chunk is instead another row's of the same robot layout (`other`, -1
    for none; CounterAlign, arXiv 2608.21740). A copy that moves less than min_change per valid step
    (root mean square over the robot's numbers) is scaled up to it, so no negative is a near-copy of
    the data. Every copy stays where real actions are, so Q cannot tell it by its size: the arm numbers in
    -clip ... clip (where the loader clips them), the grippers in 0 ... 1 (into_range). actions [B, chunk, D] (normalised), dim_mask [B, D], step_mask [B, chunk] (or None): the
    whole micro-batch; rows: the rows to perturb (default all), other: a row of the batch per entry
    of rows. gen: a CPU generator (the draws are reproducible). Returns float32 [len(rows), chunk, D]
    on the CPU."""
    full = actions.detach().float().cpu()
    B, C, D = full.shape
    rows = torch.arange(B) if rows is None else torch.as_tensor(rows).cpu().long()
    dmf = torch.ones(B, D, dtype=torch.bool) if dim_mask is None else dim_mask.detach().cpu().bool()
    smf = torch.ones(B, C, dtype=torch.bool) if step_mask is None else step_mask.detach().cpu().bool()
    a, dm, sm = full[rows], dmf[rows], smf[rows]
    out = a.clone()
    for r in range(len(rows)):
        if other is not None and int(other[r]) >= 0 and _u(gen) < NEG_OTHER:
            out[r] = torch.where(dm[r], full[int(other[r])], a[r])     # the robot's numbers only
        else:
            valid = max(int(sm[r].sum()), 1)
            win = torch.zeros(C, dtype=torch.bool)
            if _u(gen) < 0.3:
                win[:valid] = True
            else:
                for _ in range(1 + int(_u(gen) * 3)):
                    L = min(1 + int(_u(gen) * 7), valid)
                    st = int(_u(gen) * (valid - L + 1))
                    win[st:st + L] = True
            ops = torch.rand(4, generator=gen) < 0.5
            if not bool(ops.any()):
                ops[int(_u(gen) * 4)] = True
            arm = dm[r].clone()
            grips = [k for k in GRIP_SLOTS if k < D and bool(dm[r, k])]
            arm[grips] = False
            x = out[r]
            w = win.nonzero().squeeze(1)
            am = arm.nonzero().squeeze(1)
            if ops[0] and len(am):
                sig = _u(gen, 0.25, 2.5) * std
                x[w[:, None], am[None]] += sig * torch.randn(len(w), len(am), generator=gen)
            if ops[1] and len(am):
                x[w[:, None], am[None]] *= _either(gen, (0.4, 0.8), (1.2, 1.6))
            for k in grips if ops[2] else ():
                g = x[w, k]
                x[w, k] = (1.0 - g) if _u(gen) < 0.25 else (g * _either(gen, (0.3, 0.7), (1.3, 2.0))).clamp(0, 1)
            if ops[3] and len(w) > 1:
                k = int(_u(gen) * 3)
                perm = (w.flip(0) if k == 0 else w[torch.randperm(len(w), generator=gen)] if k == 1
                        else w.roll(1 + int(_u(gen) * (len(w) - 1))))
                x[w] = torch.where(dm[r], x[perm], x[w])      # the robot's numbers only
        d = (out[r] - a[r]) * dm[r]
        vs = sm[r] if bool(sm[r].any()) else torch.ones(C, dtype=torch.bool)
        rms = float((d[vs] ** 2).sum(-1).div(max(int(dm[r].sum()), 1)).mean().sqrt())
        if rms < min_change:
            if rms < 1e-6:          # nothing moved (a still chunk under a time edit): noise on the robot's numbers
                d = torch.randn(C, D, generator=gen) * dm[r]
                rms = float((d[vs] ** 2).sum(-1).div(max(int(dm[r].sum()), 1)).mean().sqrt())
            out[r] = a[r] + d * (min_change / max(rms, 1e-6))
        out[r] = into_range(a[r], out[r], dm[r], vs, clip, min_change, gen)
    return out


def into_range(a, x, dm, vs, clip, min_change, gen):
    """A perturbed chunk x [chunk, D] of a, inside the range of real actions: arm numbers in -clip ... clip, grippers
    in 0 ... 1. Where that leaves less than min_change per valid step (vs), the change is scaled up again, a number
    that would leave the range moving the other way, and then noise is added until it is enough. dm: the robot's
    numbers; the others are not touched."""
    lo, hi = torch.full((a.shape[-1],), -float(clip)), torch.full((a.shape[-1],), float(clip))
    for k in GRIP_SLOTS:
        if k < a.shape[-1]:
            lo[k], hi[k] = 0.0, 1.0
    fit = lambda y: torch.where(dm, torch.minimum(torch.maximum(y, lo), hi), a)
    x = fit(x)
    for n in range(20):
        d = x - a
        rms = float((d[vs] ** 2).sum(-1).div(max(int(dm.sum()), 1)).mean().sqrt())
        if rms >= min_change - 1e-6 or not bool(dm.any()):
            break
        d = d * (1.01 * min_change / rms) if n == 0 and rms > 1e-6 else d + 0.5 * torch.randn(d.shape, generator=gen) * vs[:, None]
        x = torch.where((a + d < lo) | (a + d > hi), a - d, a + d)
        x = fit(x)
    return x


def negatives(b, std=NEG_STD, clip=1.0):
    """The perturbed-action negatives of a micro-batch (--action-negatives): dict(idx, actions) for
    value_pass, or None. The rows are those V2Samples marked (neg_pick, drawn from each sample's
    own draw number, so a step picks the same rows on any number of GPUs) that carry genuine value
    data (not a wrong-instruction negative); each row's edits come from its own seed (neg_seed),
    and its NEG_OTHER partner is another row of the micro-batch with the same robot layout from
    another episode."""
    if "neg_pick" not in b:
        return None
    Bn = b["ids"].shape[0]
    has = b["v_has"].cpu().bool() & ~(b["v_neg"].cpu().bool() if "v_neg" in b else torch.zeros(Bn, dtype=torch.bool))
    idx = (b["neg_pick"].cpu().bool() & has).nonzero().squeeze(1)
    if not len(idx):
        return dict(idx=idx, actions=b["actions"][:0].detach().float().cpu())
    dm = b.get("action_dim_mask")
    dmc = dm.cpu().bool() if dm is not None else torch.ones(Bn, b["actions"].shape[-1], dtype=torch.bool)
    ep = b["v_epid"].cpu() if "v_epid" in b else torch.arange(Bn)
    out = []
    for r in idx.tolist():
        g = torch.Generator().manual_seed(int(b["neg_seed"][r]))
        other = -1
        for c in torch.randperm(Bn, generator=g).tolist():
            if c != r and int(ep[c]) != int(ep[r]) and bool((dmc[c] == dmc[r]).all()):
                other = c
                break
        out.append(perturb_actions(b["actions"], dm, b.get("action_valid"), g, std, [r], [other], clip=clip)[0])
    return dict(idx=idx, actions=torch.stack(out))


def home_negatives(b, gather, std=NEG_STD, clip=1.0):
    """negatives() of this GPU's rows under --sort-buckets. NEG_OTHER of them take the chunk of another row of the micro-batch,
    and in a bucket of rows of one length those are other robots' or the same few robots' chunks than in a random micro-batch.
    So each row draws from its home micro-batch, put together again from every GPU's rows: the same code on the same rows in the
    same order with the same seed, so the same negatives, bit for bit, as without the flag. gather: Dist.gather, called once a
    step on every GPU, whatever its rows are (all of a step's actions: about 0.3 MB)."""
    if "neg_pick" not in b:
        return None
    keys = [k for k in ("home_pool", "home_at", "actions", "action_dim_mask", "action_valid", "v_epid", "v_has", "v_neg", "neg_pick", "neg_seed") if k in b]
    parts = gather({k: b[k].cpu().numpy() for k in keys})
    if len({tuple(p) for p in parts}) != 1:
        raise RuntimeError("--sort-buckets: the GPUs' batches hold different keys")
    every = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in keys}
    mine, found = b["home_pool"].tolist(), {}
    where = {(p, at): r for r, (p, at) in enumerate(zip(mine, b["home_at"].tolist()))}
    for pool in sorted(set(mine)):
        rows = (every["home_pool"] == pool).nonzero().squeeze(1)
        rows = rows[torch.argsort(every["home_at"][rows])]
        if every["home_at"][rows].tolist() != list(range(len(rows))):
            raise RuntimeError(f"--sort-buckets: micro-batch {pool} of the step is not complete, or holds a draw twice")
        h = {k: v[rows] for k, v in every.items()}
        h["neg_pick"] = h["neg_pick"] & torch.tensor([(pool, at) in where for at in range(len(rows))])      # my rows' only
        neg = negatives(dict(h, ids=h["home_at"]), std, clip)
        found.update({where[pool, at]: x for at, x in zip(neg["idx"].tolist(), neg["actions"])})
    idx = torch.tensor(sorted(found), dtype=torch.long)
    return dict(idx=idx, actions=torch.stack([found[r] for r in idx.tolist()]) if found else b["actions"][:0].detach().float().cpu())


def value_loss(b, vl, ql, ev, weight=None, neg=None):
    """Distributional TD (architecture.md, section 9.5): the target of both V(s_t) and Q(s_t, a_t)
    is the slow copy's V one TD step (0.8 s) later, shifted by the reward of that time (-0.8 s /
    scale), when that sample is the next one in the batch; otherwise (and at an episode end within
    one TD step) the scaled return to go
    as a two-hot point mass. Cross-entropy, summed over the samples with value data, each times its
    weight (OutcomeBalance) when weights are given. For the log alone, with the same weights and without the negatives:
    value_direct_sum and value_direct_n over the samples whose target is their return, value_boot_sum and value_boot_n over
    those whose target is the slow copy's. A flat guess of both heads scores 2 ln 201 = 10.6."""
    has = b["v_has"].to(vl.device).float()
    if weight is not None:
        has = has * V.up(torch.as_tensor(weight, dtype=torch.float32), vl.device)
    tgt = two_hot(b["v_return"].to(vl.device))
    nxt = V.on_cpu(b)["v_next"].cpu()
    boot = torch.zeros_like(has)       # 1: the target comes from the slow copy
    if ev is not None and bool((nxt >= 0).any()):
        i = (nxt >= 0).nonzero().squeeze(1)
        i, j = V.up(i, vl.device), V.up(nxt[i], vl.device)
        tgt[i] = project(ev[j].softmax(-1), b["v_reward"].to(vl.device)[i])
        boot[i] = 1.0
    ce = lambda lg: -(tgt * lg.float().log_softmax(-1)).sum(-1)
    if "rows" in b:                    # by source, without the outcome weights: the plain loss of each sample
        with torch.no_grad():
            on = b["v_has"].to(vl.device).float()
            V.keep_rows(b, "value", (ce(vl) + ce(ql)) * on, on)
    each = (ce(vl) + ce(ql)) * has
    out = dict(value_sum=each.sum(), value_n=V.number(has.sum(), b),
               td_share=V.number((V.up((nxt >= 0).float(), vl.device) * has).sum() / has.sum().clamp(min=1.0), b),
               value_direct_sum=V.number((each.detach() * (1 - boot)).sum(), b), value_direct_n=V.number((has * (1 - boot)).sum(), b),
               value_boot_sum=V.number((each.detach() * boot).sum(), b), value_boot_n=V.number((has * boot).sum(), b))
    if neg is not None and "q" in neg and len(neg["idx"]):
        # perturbed-action negatives: Q only, towards the return the state would have had the episode
        # failed (v_fail_return), as a point mass: no TD target (the perturbed chunk has no next state). They do not
        # count in value_n, as before
        idx = V.up(neg["idx"], vl.device)
        fr = b.get("v_fail_return")
        fr = torch.full((len(idx),), -1.0, device=vl.device) if fr is None else fr.to(vl.device)[idx]
        qn = neg["q"].float()
        # each at its own sample's weight, so a down-weighted demonstration does not bring a full-weight failure to Q
        out["value_sum"] = out["value_sum"] + (-(two_hot(fr) * qn.log_softmax(-1)).sum(-1) * has[idx]).sum()
        out["neg_n"] = float(len(idx))
        out["neg_gap_sum"] = V.number((expectation(ql.detach()[idx]) - expectation(qn.detach())).sum(), b)
    return out


def policy_lm(vla, b, emb):
    """The policy's LM pass: the last layer's output and every layer's keys and values."""
    return vla.lm(emb, b["attn"], b["pos"], capture=True, lengths=b.get("lengths"), reads=V.lm_reads(b))


def policy_terms(vla, b, emb, feats, generator, vit=True, video_gen=None, teacher=None, insulate=True, vit_text=False,
                 lm=None):
    """FAST, reasoning text, flow (and video) and ViT terms, as vla.robot_loss, on a v2 batch.
    vit_text: the ViT head reads the batch's instruction embeddings (null vector without them).
    lm: the LM's (last output, keys and values) on emb when the caller has run it already."""
    h, kv = lm if lm is not None else policy_lm(vla, b, emb)
    out = word_terms(vla, b, h)
    out.update(expert_terms(vla, b, kv, generator, video_gen, teacher, insulate))
    out["vit_sum"] = vla.vit_terms(feats, b, vla.vit_text(b) if vit_text else None) if vit else h.sum() * 0
    if "host" not in b:
        out["h_state"] = h[b["kind"] == V.KIND_STATE].detach()
    return out


def word_terms(vla, b, h):
    """The FAST and the reasoning term, from the LM's last output h."""
    hs, tgt, n = V.chosen(h, b, "fast")
    out = dict(fast_n=n)
    logits = vla.fast_head(hs).float()
    out["fast_sum"] = F.cross_entropy(logits, tgt, reduction="sum") if out["fast_n"] else h.sum() * 0
    out["fast_correct"] = V.number((logits.argmax(-1) == tgt).sum(), b)
    if "rows" in b:                    # each FAST token's loss, added up per sample
        at = b["fast_at"] if "fast_at" in b else (b["fast_tgt"] >= 0).flatten().nonzero().squeeze(1)
        ce = F.cross_entropy(logits.detach(), tgt, reduction="none")
        add = lambda x: x.new_zeros(len(b["ids"])).index_add_(0, at // b["fast_tgt"].shape[1], x)
        V.keep_rows(b, "fast", add(ce), add(torch.ones_like(ce)))
    hs, tgt, out["reason_n"] = V.chosen(h, b, "reason")
    if out["reason_n"]:
        out["reason_sum"], ok = V.word_ce(vla.lm, hs, tgt)
        out["reason_correct"] = V.number(ok, b)
    else:
        out["reason_sum"], out["reason_correct"] = h.sum() * 0, 0
    return out


def expert_terms(vla, b, kv, generator, video_gen=None, teacher=None, insulate=True):
    """The flow term and, with video, its terms: the action expert on the LM's keys and values kv."""
    ctx = vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope, insulate=insulate)
    use_video = vla.use_video(b, video_gen)
    if use_video and "video_frames" in b:
        raise RuntimeError("this batch's video targets are still frames: run v2.encode_video on it first")
    return vla.flow_terms(ctx, b, generator, video_gen if use_video else None, teacher=teacher, kv=kv)


def draw_quality(r, has, gen, p_zero=0.25):
    """What the policy sees (quac-rl; pi-1's q = 0 is behaviour cloning): q = 0 with probability
    0.25, otherwise u * r with u uniform on [0, 1]; 0 for samples without value data."""
    n = len(r)
    zero = torch.rand(n, generator=gen) < p_zero
    u = torch.rand(n, generator=gen)
    q = torch.where(zero, torch.zeros(n), u * torch.as_tensor(r, dtype=torch.float32))
    return q * has.float().cpu()


class Trainer:
    """train.py's hooks for v2: the robot loss with every v2 term, the slow value copy, the
    advantage buffer and the quality draws, and their checkpoint state."""

    def __init__(self, vla, s, seed=0, quality_start=1000, ema_decay=0.999, p_zero=0.25, gather=None):
        """gather (several GPUs): a function that takes this rank's object and returns every rank's,
        in rank order. The outcome counts and the advantage buffer are then fed with the samples of
        every rank, so they are the same on every rank, as with one GPU and the whole batch."""
        self.vla, self.s = vla, s
        self.gather = gather
        self.ema = ValueEma(vla.v2.value) if vla.v2.value is not None else None
        self.buffer = AdvantageBuffer()
        self.balance = OutcomeBalance(s.get("value_fail_share", 0.0), s.get("value_sim_fail_share", 0.0))
        self.qgen = torch.Generator().manual_seed(seed + 11)
        self.quality_start, self.ema_decay, self.p_zero = quality_start, ema_decay, p_zero
        self.balance_scale = None          # balance_step's, until after_step
        self.last_step = None              # the run's --steps (train.py sets it); None: not known

    def balance_step(self, batches):
        """Before a step's first loss, with this rank's micro-batches of it (on the CPU): the outcome counts take in every
        micro-batch of every rank, and the weights' scale is set so that their mean over all of the step's value
        samples is 1 (the loss is divided by their number). A robot_loss without it is a step of one micro-batch."""
        if self.ema is None or not (self.balance.active() or any("v_weight" in b for b in batches)):
            return
        mine = []
        for b in batches:
            has = value_shares(b)
            neg = b["v_neg"].tolist() if "v_neg" in b else [False] * len(has)
            mine.append((list(b.get("v_domain", [""] * len(has))), b["v_success"].tolist(),
                         b["v_orig_success"].tolist() if "v_orig_success" in b else b["v_success"].tolist(), has, neg)
                        + ((b["home_pool"].tolist(), b["home_at"].tolist()) if "home_pool" in b else ()))
        every = [m for ms in (self.gather(mine) if self.gather else [mine]) for m in ms]
        if any(len(m) > 5 for m in every):      # --sort-buckets: the counts fade per micro-batch, so over those without the flag
            rows = sorted(zip(*(sum((list(m[k]) for m in every), []) for k in (5, 6, 0, 1, 2, 3, 4))), key=lambda r: r[:2])
            every = [tuple([r[k] for r in rows if r[0] == p] for k in range(2, 7)) for p in sorted({r[0] for r in rows})]
        for dom, ok, _, has, neg in every:
            self.balance.update(dom, ok, [h * (not n) for h, n in zip(has, neg)])
        w = np.concatenate([self.balance.weights(dom, orig, has, scale=1.0) for dom, _, orig, has, _ in every])
        self.balance_scale = float(sum(sum(map(bool, m[3])) for m in every) / max(float(w.sum(dtype=np.float64)), 1e-9))

    def neg_args(self):
        return self.s.get("action_noise", NEG_STD), self.s.get("action_clip", 1.0)

    def ready(self, b):
        """Under --sort-buckets, before the loss of this rank's micro-batch b (on the CPU), on every rank: b with its action
        negatives (home_negatives). Any other batch comes back as it is."""
        if "home_pool" not in b or self.vla.v2.value is None or not self.s.get("action_negatives", 0.0) > 0:
            return b
        return dict(b, neg_ready=home_negatives(b, self.gather or (lambda x: [x]), *self.neg_args()))

    def to(self, device):
        if self.ema is not None:
            self.ema.to(device)
        return self

    def ranks_needed(self) -> bool:
        """Whether some step of this run reads the advantage buffer. With --quality-start at or past --steps none does:
        the buffer then stays empty, and the GPUs do not exchange their advantages. (A run that is later resumed with
        the quality token on starts with an empty buffer, as a new run does.)"""
        return self.last_step is None or self.quality_start < self.last_step

    def one_lm_pass(self, b, step, q=None) -> bool:
        """Whether the value expert may read the policy's LM pass, so the LM runs once and not twice. The policy's pass
        can only go first when its quality level is known without the advantages: q = 0 for every sample, before
        quality_start and without low_q failures (or no quality token at all). And the pass must be the packed one
        (fast_lm.py): causal by construction, no dropout, the same tokens and positions. The answer depends on the
        settings and the step, never on the samples: under FSDP every GPU must run the same passes in the same order."""
        return self.vla.v2.value is not None and q is None and self.level_known(step) and "lengths" in b and self.vla.lm.flat

    def level_known(self, step) -> bool:
        """Whether every sample's quality level is known before the value pass (one_lm_pass)."""
        return self.vla.v2.quality is None or (step < self.quality_start and self.s.get("fail_policy", "bc") != "low_q")

    def robot_loss(self, b, generator, step, train_vision=True, vit=True, video_gen=None, teacher=None, q=None,
                   vit_text=False, lm_back=None):
        """Every term of one micro-batch, as sums and counts.
        lm_back (train.py --two-backward): a function that takes the terms whose gradient goes through the LM and the
        vision encoder (fast_sum, reason_sum, vit_sum) and runs their backward pass. It is called as soon as they are
        there, before the value and action experts start, so the LM's activations and gathered weights are gone by
        then. The experts read the LM's keys and values without a gradient (knowledge insulation), and the two sides
        share no trained weight, so the caller's second backward pass, over the other terms, adds what the one
        pass over everything would have. Those three terms come back detached."""
        vla, c = self.vla, V.on_cpu(b)
        feats, img = image_tokens(vla, b, train_vision)
        emb = lm_inputs(vla, b, img)
        out, lm = {}, None
        Bn = b["ids"].shape[0]
        if self.one_lm_pass(b, step, q):
            assert "v_fail_q" not in b or not bool(c["v_fail_q"].any()), "a low_q sample without fail_policy low_q"
            q = torch.zeros(Bn)
            emb = with_quality(vla, emb, b["kind"], q)
            lm = policy_lm(vla, b, emb)
        elif lm_back is not None and vla.v2.value is None and q is None and "lengths" in b and vla.lm.flat:
            q = torch.zeros(Bn)            # no value expert: the LM runs once anyway, and here it does so first
            emb = with_quality(vla, emb, b["kind"], q)
            lm = policy_lm(vla, b, emb)
        if lm_back is not None:
            if lm is None:
                raise RuntimeError(f"--two-backward: at step {step} the LM does not run first and once (the quality token is on, "
                                   "or the batch is not packed), so its losses have no backward pass of their own")
            h, kv = lm
            first = word_terms(vla, b, h)
            first["vit_sum"] = vla.vit_terms(feats, b, vla.vit_text(b) if vit_text else None) if vit else h.sum() * 0
            lm = (None, [(k.detach(), v.detach()) for k, v in kv])
            del h, kv
            with torch.autocast(emb.device.type, enabled=False):       # a backward pass belongs outside of autocast
                lm_back(first)
            emb, feats, img = emb.detach(), None, None                 # their graph is spent: nothing below may use it
            out.update({k: v.detach() if torch.is_tensor(v) else v for k, v in first.items()})
            del first
        if vla.v2.value is not None:
            pert = None
            if self.s.get("action_negatives", 0.0) > 0:
                if "home_pool" in b and "neg_ready" not in b:
                    raise RuntimeError("--sort-buckets: ready() makes the action negatives before the loss")
                pert = b["neg_ready"] if "neg_ready" in b else negatives(c, *self.neg_args())
            vl, ql, ev, eq = value_pass(vla, b, emb, self.ema, pert, kv=None if lm is None else lm[1])
            has = c["v_has"].cpu().numpy().astype(bool)
            neg = c["v_neg"].cpu().numpy().astype(bool) if "v_neg" in b else np.zeros(Bn, bool)
            w = None
            if self.balance.active() or "v_weight" in b:
                dom = b.get("v_domain", [""] * Bn)
                scale = self.balance_scale
                if scale is None:                  # no balance_step: this micro-batch (of every rank) is the step
                    self.balance_step([c])
                    scale, self.balance_scale = self.balance_scale, None
                w = self.balance.weights(dom, c["v_orig_success"].tolist() if "v_orig_success" in b else
                                         c["v_success"].tolist(), value_shares(c), scale)
            out.update(value_loss(b, vl, ql, ev, w, pert))
            e_v = expectation(ev)
            adv = torch.stack([expectation(eq) - e_v, e_v])
            # q and the buffer need the advantages now, and the CPU waits for the GPU here. While neither will ever read
            # them (the launch), they are for the log alone, and are read with the step's other numbers (V.Later)
            later = "host" in b and not self.ranks_needed() and (vla.v2.quality is None or step < self.quality_start)
            sums = lambda x: dict(adv_sum=float(x[0][has].sum()), adv_sq=float((x[0][has] ** 2).sum()), v_mean_sum=float(x[1][has].sum()))
            if later:
                out["adv_rows"] = V.Later(adv, sums)
            else:
                adv = adv.cpu().numpy()
                out.update(sums(adv))
                adv = adv[0]
            push = has & ~neg                  # negatives' advantages say nothing about their actions
            r = np.zeros(Bn, np.float32)
            keys = [k for k, h_ in zip(b["v_key"], push) if h_]
            tasks = ([t for t, h_ in zip(b["v_task"], push) if h_]
                     if self.s.get("adv_key", "source") == "source_task" else None)
            if not self.ranks_needed():
                pass
            elif self.gather is None:
                if push.any():
                    r[push] = self.buffer.rank_and_push(keys, adv[push], tasks)
            else:                              # rank against the shared buffer, then add every rank's
                if push.any():
                    r[push] = self.buffer.rank(keys, adv[push], tasks)
                got = self.gather((keys, adv[push].tolist(), tasks))
                if "home_pool" in b:           # --sort-buckets: in the order of the micro-batches without it
                    at_ = self.gather([x for x, h_ in zip(zip(c["home_pool"].tolist(), c["home_at"].tolist()), push) if h_])
                    rows = sorted((h_, k_, a_, t_) for hs, (ks, as_, ts) in zip(at_, got)
                                  for h_, k_, a_, t_ in zip(hs, ks, as_, ts if ts is not None else [None] * len(ks)))
                    got = [([r[1] for r in rows], [r[2] for r in rows], None if tasks is None else [r[3] for r in rows])]
                for k_, a_, t_ in got:
                    a_ = np.asarray(a_, np.float32)
                    if not np.isfinite(a_).all():      # a step that train.py leaves out: keep it out of the ranks too
                        on_ = np.flatnonzero(np.isfinite(a_))
                        k_, a_, t_ = [k_[n] for n in on_], a_[on_], None if t_ is None else [t_[n] for n in on_]
                    if k_:
                        self.buffer.push(k_, a_, t_)
            if q is None:
                if vla.v2.quality is not None and step >= self.quality_start:
                    q = draw_quality(r, c["v_has"].cpu() & ~torch.as_tensor(neg), self.qgen, self.p_zero)
                else:
                    q = torch.zeros(Bn)
                fq = c["v_fail_q"].cpu().bool() if "v_fail_q" in b else torch.zeros(Bn, dtype=torch.bool)
                if vla.v2.quality is not None and bool(fq.any()):
                    # failures train the policy only at a low quality level: q in (0, fail_q_max]
                    u = 1.0 - torch.rand(Bn, generator=self.qgen)
                    q = torch.where(fq, float(self.s.get("fail_q_max", 0.2)) * u, q)
        if vla.v2.quality is not None:
            q = torch.zeros(Bn) if q is None else q
            if lm is None:
                emb = with_quality(vla, emb, b["kind"], q)
            out["q_sum"] = float(q.sum())
        if lm_back is not None:
            out.update(expert_terms(vla, b, lm[1], generator, video_gen, teacher))
            return out
        out.update(policy_terms(vla, b, emb, feats, generator, vit, video_gen, teacher, vit_text=vit_text, lm=lm))
        out.pop("h_state", None)
        return out

    def policy_loss(self, b, generator, train_vision=True, vit=True, vit_text=False):
        """The policy terms alone at q = 0, with no value pass: no advantage enters the buffer and
        no quality draw is made (train.py's vision-gradient check, which must not change training)."""
        vla = self.vla
        feats, img = image_tokens(vla, b, train_vision)
        q = torch.zeros(b["ids"].shape[0]) if vla.v2.quality is not None else None
        out = policy_terms(vla, b, lm_inputs(vla, b, img, q), feats, generator, vit, vit_text=vit_text)
        out.pop("h_state", None)
        return out

    def after_step(self, step):
        self.balance_scale = None
        if self.ema is not None:
            self.ema.update(self.vla.v2.value, min(self.ema_decay, (1 + step) / (10 + step)))

    def state_dict(self):
        return dict(ema=None if self.ema is None else self.ema.state_dict(), buffer=self.buffer.state_dict(),
                    qgen=self.qgen.get_state(), balance=self.balance.state_dict())

    def load_state_dict(self, d):
        if self.ema is not None and d.get("ema") is not None:      # None: train.py's FSDP path loads it itself
            self.ema.load_state_dict(d["ema"])
        self.buffer.load_state_dict(d["buffer"])
        self.qgen.set_state(d["qgen"])
        self.balance.load_state_dict(d.get("balance"))


# ---------- Run time ----------
@torch.no_grad()
def decode(vla, p, b, stop, max_new=MAX_NEW, q=None):
    """Greedy decoding of one sample (batch of 1) after its prefix, with the key-value cache,
    until the text ends with `stop` or max_new tokens. Returns the new token ids. The default max_new (560) is every field of a
    task step at its cap: 400, until 26 December, cut a long one off before its memory and motion."""
    feats, img = image_tokens(vla, b, False)
    emb = lm_inputs(vla, b, img, q)
    L = emb.shape[1]
    cache = vla.lm.new_cache(1, emb.device)
    attn = torch.ones(1, L, dtype=torch.long, device=emb.device)
    h = vla.lm.step(emb, attn, b["pos"], cache)
    out = []
    for n in range(max_new):
        nxt = int(vla.lm.logits(h[:, -1]).argmax(-1))
        out.append(nxt)
        if p.tok.decode(out).endswith(stop) or nxt == p.eos_id:
            break
        attn = torch.ones(1, L + n + 1, dtype=torch.long, device=emb.device)
        h = vla.lm.step(vla.lm.embed(torch.tensor([[nxt]], device=emb.device)), attn,
                        torch.tensor([[L + n]], device=emb.device), cache)
    return out


@torch.no_grad()
def act(vla, p, raw, s, mode="off", q=None, noise=None, steps=10, max_new=MAX_NEW, generator=None):
    """The action chunk for one raw sample at run time. mode: "off" (no text), "subtask" (the model
    writes <subtask> first) or "on" (it writes effort, think, subtask, memory and motion after
    raw["reason"]["memory_in"], or writes motion only when raw["reason"]["role"] is "motion").
    q: the quality level (stage 5; None or 0 = behaviour cloning). Returns (actions [chunk, dims],
    the written text)."""
    vla.eval()
    dev = next(vla.parameters()).device
    qv = torch.tensor([float(q or 0.0)]) if vla.v2.quality is not None else None
    D = int(s.get("act_dim", V.ACT_DIM))
    raw = _act_raw(raw, D, vla)
    ex, text = _act_example(vla, p, raw, s, mode, qv, max_new, dev)
    bt = clean_ready(vla, B.to_device(collate([ex]), dev))
    feats, img = image_tokens(vla, bt, False)
    emb = lm_inputs(vla, bt, img, qv)
    _, kv = vla.lm(emb, bt["attn"], bt["pos"], capture=True)
    ctx = vla.expert.context(kv, bt["pos"], bt["read_mask"], vla.lm.rope)
    noise = noise if noise is not None else torch.randn(1, V.CHUNK, D, generator=generator)
    x = V.S1.sample_actions(V._Velocity(vla, bt), ctx, noise.to(dev), steps=steps)
    return V.mask_dims(x, bt)[0], text      # a slot the robot does not have: 0, as act_plan


def _act_raw(raw, D, vla):
    raw = dict(raw, codes=None)
    if not vla.clean_route():       # nothing to encode
        raw.pop("video_frames", None)
        if "latents" not in raw:
            raw.pop("has_video", None)
    elif "latents" not in raw and "video_frames" not in raw:
        # the actions read the current frame's latent: this one picture, no target frame. For a run without
        # --video-augment a caller whose raw["image"] is cropped gives the whole frame as video_frames itself
        # (training encoded the stored frame), and a robot with its own latent statistics its video_stats.
        raw.update(video_frames=np.asarray(raw["image"])[None], has_video=False)
    raw.setdefault("actions", np.zeros((V.CHUNK, D), np.float32))      # not read: only fills the batch layout
    # with pad_mask the steps outside this are hidden from attention, as in training: give a robot
    # with a shorter horizon (Fractal: 5 of 8) its own mask
    raw.setdefault("action_mask", np.ones(V.CHUNK, bool))
    return raw


def _act_example(vla, p, raw, s, mode, qv, max_new, dev):
    """act()'s sequence: the prefix with the reasoning text the model writes (mode), and that text."""
    r = raw.get("reason") or dict(role="task", memory_in=None)
    text = ""
    if mode != "off":
        role = r.get("role", "task") if mode == "on" else "task"
        if mode == "subtask" or role == "task":
            ex = v2_example(p, dict(raw, reason=None), s, None, mode="none")
            if mode == "on":       # the input memory comes before the quality token
                mem = r.get("memory_in") or RF.render_memory(None)
                ex = _with_memory(p, ex, mem, s)
            stop = "</subtask>\n" if mode == "subtask" else "</motion>\n"
        else:                      # a motion step: the latest subtask as context, then motion
            ex = v2_example(p, dict(raw, reason=dict(r, role="context", motion="")), s, None, mode="full")
            ex = _drop_tail(p, ex, "<motion></motion>\n")
            stop = "</motion>\n"
        bt = B.to_device(collate([ex]), dev)
        new = decode(vla, p, bt, stop, max_new, qv)
        text = p.tok.decode(new)
        said = r["guard"](text) if mode == "on" and role == "task" and r.get("guard") else text
        if said != text:                       # Reasoner.guard: field by field, as training makes the tokens
            new = [t for part in _FIELD.findall(said) for t in p.ids(part)]
        ex = _append_text(ex, new)
    else:
        ex = v2_example(p, dict(raw, reason=None), s, None, mode="none")
    return ex, text


# ---------- Run time: the v2 policy behind sim_server.py (V2.md, section 5d) ----------
PICKS = ("mean", "q25")


def expand_rows(x, n):
    """A batch of one (tensors, dicts, lists) repeated to n rows."""
    return x if n <= 1 else _rows(x, torch.zeros(n - 1, dtype=torch.long), 1)


class _Guided:
    """Classifier-free guidance on the language (--cfg-scale; trained by --instruction-dropout):
    v = v(no instruction) + w (v(instruction) - v(no instruction)). w = 1 is the plain velocity."""

    def __init__(self, vla, b, bu, w):
        self.vla, self.b, self.bu, self.w = vla, b, bu, float(w)

    def velocity(self, ctx, x, tau):
        c, u = ctx
        vc = self.vla.action_velocity(c, x, tau, self.b)
        vu = self.vla.action_velocity(u, x, tau, self.bu)
        return vu + self.w * (vc - vu)


def score_chunks(vla, b, emb, chunks):
    """The value expert on candidate chunks of one state (value-guided Best-of-N): the value prefix
    through the LM once, then Q(s, a) for every chunk in one call. Returns the Q logits [N, bins]
    and V's [N, bins] (the same row N times)."""
    Lv = int(b["vlen"].max())
    rm = b["vread_mask"][:, :Lv]
    _, kv = vla.lm(emb[:, :Lv], b["attn"][:, :Lv] * rm, b["pos"][:, :Lv], capture=True)
    ctx = vla.v2.value.context(kv, b["pos"][:, :Lv], rm, vla.lm.rope)
    n = chunks.shape[0]
    vl, ql = vla.v2.value(expand_rows(ctx, n), chunks.to(emb.dtype if emb.is_floating_point() else torch.float32),
                          expand_rows(b["vlen"], n), vla.lm.rope, expand_rows(b.get("action_dim_mask"), n),
                          expand_rows(b.get("action_valid"), n))
    return ql, vl


def pick_score(ql, pick="mean"):
    """The number Best-of-N ranks chunks by: E[Q] ("mean", V-GPS's greedy choice) or the 25th
    percentile of Q's return distribution ("q25", a pessimistic choice)."""
    if pick == "mean":
        return expectation(ql)
    if pick == "q25":
        cdf = ql.float().softmax(-1).cumsum(-1)
        k = (cdf < 0.25).sum(-1).clamp(max=ql.shape[-1] - 1)
        return atoms(ql.device, ql.shape[-1])[k]
    raise ValueError(f"pick must be one of {PICKS}")


@torch.no_grad()
def act_plan(vla, p, raw, s, mode="off", q=None, noise=None, steps=10, max_new=MAX_NEW, cfg=1.0, pick="mean"):
    """act() for the policy server: one LM pass (and the reasoning text the model writes in `mode`),
    then a chunk from every noise in `noise` [N, chunk, D] in one batched flow; with N > 1 and a value
    expert, each scored by Q(s, a) (score_chunks, pick_score) and the best returned (value-guided
    Best-of-N). cfg != 1: language guidance against the same sample without its instruction (and
    without reasoning text, as instruction dropout trains it). With N = 1 and cfg = 1 the chunk is
    act()'s for the same noise. Returns dict(actions [chunk, D], chunks [N, chunk, D], text, best,
    scores [N] or None, value: E[V] or None)."""
    vla.eval()
    dev = next(vla.parameters()).device
    qv = torch.tensor([float(q or 0.0)]) if vla.v2.quality is not None else None
    D = int(s.get("act_dim", V.ACT_DIM))
    raw = _act_raw(raw, D, vla)
    ex, text = _act_example(vla, p, raw, s, mode, qv, max_new, dev)
    bt = clean_ready(vla, B.to_device(collate([ex]), dev))
    feats, img = image_tokens(vla, bt, False)
    emb = lm_inputs(vla, bt, img, qv)
    _, kv = vla.lm(emb, bt["attn"], bt["pos"], capture=True)
    ctx = vla.expert.context(kv, bt["pos"], bt["read_mask"], vla.lm.rope)
    noise = noise if noise is not None else torch.randn(1, V.CHUNK, D)
    n = noise.shape[0]
    bn, cn = expand_rows(bt, n), expand_rows(ctx, n)
    if float(cfg) != 1.0:
        bu = B.to_device(collate([v2_example(p, drop_instruction(dict(raw, reason=None)), s, None, mode="none")]), dev)
        if vla.clean_route():          # the same picture: its latent is not encoded twice
            bu = {k: v for k, v in bu.items() if k not in ("video_frames", "video_rows", "video_stats")}
            bu["latents"] = bt["latents"]
        _, imgu = image_tokens(vla, bu, False)
        embu = lm_inputs(vla, bu, imgu, qv)
        _, kvu = vla.lm(embu, bu["attn"], bu["pos"], capture=True)
        cu = vla.expert.context(kvu, bu["pos"], bu["read_mask"], vla.lm.rope)
        x = V.S1.sample_actions(_Guided(vla, bn, expand_rows(bu, n), cfg), (cn, expand_rows(cu, n)), noise.to(dev), steps=steps)
    else:
        x = V.S1.sample_actions(V._Velocity(vla, bn), cn, noise.to(dev), steps=steps)
    x = V.mask_dims(x, bn)
    best, scores, value = 0, None, None
    if vla.v2.value is not None:
        ql, vl = score_chunks(vla, bt, emb, x)
        scores, value = pick_score(ql, pick).float(), float(expectation(vl[:1])[0])
        if n > 1:
            best = int(scores.argmax())
    return dict(actions=x[best], chunks=x, text=text, best=best, scores=scores, value=value)


_TAG = re.compile(r"<subtask>(.*?)</subtask>", re.S)
_MEM = re.compile(r"(<memory>.*?</memory>)", re.S)
_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_MOTION = re.compile(r"<motion>(.*?)</motion>", re.S)
_BOX = re.compile(r"^\[([x ])\] (.*)$", re.M)
_FIELD = re.compile(r".*?</(?:effort|think|subtask|memory|motion)>\n?|.+$", re.S)


def cut_text(text) -> bool:
    """Did the text the model wrote (act, act_plan) stop before its closing tag? decode ends it there, so a text without it ran
    into the token cap or ended itself early, and the actions read half a thought."""
    return bool(text) and not text.rstrip().endswith(("</motion>", "</subtask>"))


class Reasoner:
    """The reasoning state of one episode at run time (sim_server.py --reasoning on), on P13's
    cadence (reason_format: a task-level step every TASK_EVERY frames, motion steps in between):
    the memory a task step wrote is the next steps' input memory, and its subtask the motion steps'
    context. Frame numbers are the environment's steps, rate of them a second (5: Bridge's): the labels' cadence at that
    rate, a task step every 1.6 s (reason_v2.cadence: 8 frames at 5 Hz, 4 at Fractal's 3 Hz).

    One early "done" does not end the episode (25 Dec: the model wrote it too soon in 92 of 96 episodes, and the arm
    stopped). guard: a task step that calls the task over is taken at its word only at the last step of a plan of several,
    all earlier ones ticked before, or when the task step before it said so too. Otherwise the actions and the memory get
    the text with the open plan step in place of the claim. act and act_plan call it on what the model wrote (reason()
    hands it over), before the actions read the text; the text they return is the model's own."""

    def __init__(self, rate=5.0):
        self.memory, self.subtask, self.last_task, self.said_done = None, "", None, False
        self.every = RF.TASK_EVERY
        if rate != 5:
            from reason_v2 import cadence
            self.every = cadence(rate)[1]

    def reason(self, frame):
        """The raw sample's "reason" for the call at this frame."""
        if self.last_task is None or frame - self.last_task >= self.every:
            return dict(role="task", memory_in=self.memory, guard=self.guard)
        return dict(role="motion", memory_in=self.memory, latest_subtask=self.subtask)

    def update(self, frame, role, text):
        if role != "task":
            return
        self.last_task = frame
        text, self.said_done = self.guard(text or ""), self.over(text or "")
        m, t = _MEM.search(text or ""), _TAG.search(text or "")
        if m:
            self.memory = m.group(1)
        if t:
            self.subtask = t.group(1).strip()

    @staticmethod
    def over(text):
        """Does a task step's text say that the task is over: in its subtask, every plan step ticked, or in words?"""
        t, m, k = _TAG.search(text), _MEM.search(text), _THINK.search(text)
        ticks = _BOX.findall(m.group(1)) if m else []
        return bool((t and t.group(1).strip().lower() == RF.DONE_SUBTASK) or (ticks and all(x == "x" for x, _ in ticks))
                    or (k and RE.claims(k.group(1))) or (m and RE.claims(m.group(1).partition("<plan>")[0])))

    def guard(self, text):
        """The text to act on for what the model wrote at a task step (the class text)."""
        before = _BOX.findall(self.memory or "")
        last = len(before) > 1 and before[-1][0] != "x" and all(x == "x" for x, _ in before[:-1])
        if not self.over(text) or self.said_done or last:
            return text
        m = _MEM.search(text)
        steps = [x for _, x in (_BOX.findall(m.group(1)) if m else [])]
        still = [k for k, (x, _) in enumerate(before) if x != "x"] if len(before) == len(steps) else []
        own = still[0] if still else len(steps) - 1
        step = (steps[own].strip().lower().rstrip(".") if steps else self.subtask if self.subtask != RF.DONE_SUBTASK else "") or "the task"

        def motion(m):       # an arm told to rest gets the step as its goal; not "let go", as in the labels: the object may be in the hand
            new = RE.clean_motion(m.group(1), True, step, step)
            return RF.render_motion(new if RE.moves(new) else f"Goal: {step}.")
        text = _MEM.sub(lambda x: RE.clean_memory(x.group(1), own, True, step), text)
        text = _THINK.sub(lambda x: f"<think>{RE.clean_think(x.group(1), step, True, step)}</think>", text)
        text = _TAG.sub(lambda x: f"<subtask>{step if x.group(1).strip().lower() == RF.DONE_SUBTASK else x.group(1)}</subtask>", text)
        return _MOTION.sub(motion, text)


def _append_text(ex, new_ids):
    """The example with written text appended to its prefix (no loss), and no FAST tokens."""
    n = ex["prefix_len"]
    ex = dict(ex)
    for k, fill in (("ids", None), ("kind", V.KIND_TEXT), ("reason_tgt", -100), ("fast_code", -1), ("fast_tgt", -100)):
        base = ex[k][:n]
        ex[k] = base + (list(new_ids) if fill is None else [fill] * len(new_ids))
    ex["prefix_len"] = n + len(new_ids)
    ex["fast_dropped"] = True
    return ex


def _drop_tail(p, ex, tail):
    """Remove the trailing text `tail` (an empty motion field) from the prefix."""
    t = p.ids(tail)
    n = ex["prefix_len"]
    assert ex["ids"][n - len(t):n] == t, "unexpected tail"
    ex = dict(ex)
    for k in ("ids", "kind", "reason_tgt", "fast_code", "fast_tgt"):
        ex[k] = ex[k][: n - len(t)]
    ex["prefix_len"] = n - len(t)
    ex["fast_dropped"] = True
    return ex


def _with_memory(p, ex, mem, s):
    """Insert the input memory before the quality token of a no-text example."""
    toks = p.ids(mem + "\n")[: CAPS["memory"]]
    at = ex["vlen"]                           # the end of the state: the no-text example has no memory
    ex = dict(ex)
    for k, fill in (("ids", None), ("kind", V.KIND_TEXT), ("reason_tgt", -100), ("fast_code", -1), ("fast_tgt", -100)):
        ex[k] = ex[k][:at] + (toks if fill is None else [fill] * len(toks)) + ex[k][at:]
    ex["vlen"] = at + len(toks) if s.get("value_memory", 1) else at      # as v2_example
    ex["prefix_len"] += len(toks)
    return ex


# ---------- Checks ----------
@torch.no_grad()
def copycat_report(vla, p, s, raws, steps=10, seed=0, sharp_share=0.25):
    """The copycat check of decisions.md, section 13, offline: the sampled chunk's error with the
    history as recorded, with no history, and with another sample's history (shuffled); each on all
    samples and on the samples with the sharpest action change (the top sharp_share by |a_t -
    a_{t-1}|), where copying the last action fails; how often the first predicted action is closer
    to the previous action than to the true one (repeat rate); and a linear probe of the previous
    action from the LM's state-token features, with history against without. A copycat shows as a
    gap on the sharp samples, a high repeat rate, and a probe that reads the previous action much
    better with history."""
    vla.eval()
    dev = next(vla.parameters()).device
    n = len(raws)
    shuffled = [dict(r, past_images=raws[(i + 1) % n]["past_images"], past_valid=raws[(i + 1) % n]["past_valid"])
                for i, r in enumerate(raws)]
    variants = dict(history=raws, none=[dict(r, past_valid=np.zeros(N_PAST, bool)) for r in raws], shuffled=shuffled)
    g = torch.Generator().manual_seed(seed)
    D = int(s.get("act_dim", V.ACT_DIM))
    noise = torch.randn(n, V.CHUNK, D, generator=g)
    res, feats = {}, {}
    true = torch.stack([torch.as_tensor(_pad(r["actions"], D)) for r in raws]).float()
    prev = torch.stack([torch.as_tensor(_pad(r.get("prev_action", np.zeros(D)), D)) for r in raws]).float()
    dm = torch.stack([torch.as_tensor(_pad(r.get("action_dim_mask", np.ones(np.asarray(r["actions"]).shape[-1], bool)), D))
                      for r in raws]).float()
    am = torch.stack([torch.as_tensor(np.asarray(r["action_mask"])) for r in raws]).float()
    change = (((true[:, 0] - prev) ** 2) * dm).sum(-1).sqrt()
    sharp = change >= torch.quantile(change, 1 - sharp_share)
    for name, rs in variants.items():
        b = clean_ready(vla, B.to_device(collate([v2_example(p, dict(r, reason=None), s, None, mode="none") for r in rs]), dev))
        feats_, img = image_tokens(vla, b, False)
        emb = lm_inputs(vla, b, img, torch.zeros(n) if vla.v2.quality is not None else None)
        h, kv = vla.lm(emb, b["attn"], b["pos"], capture=True)
        ctx = vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
        pred = V.S1.sample_actions(V._Velocity(vla, b), ctx, noise.to(dev), steps=steps).float().cpu()
        err = ((((pred - true) ** 2) * dm[:, None]).sum(-1) / dm.sum(-1)[:, None] * am).sum(1) / am.sum(1)
        to_prev = (((pred[:, 0] - prev) ** 2) * dm).sum(-1)
        to_true = (((pred[:, 0] - true[:, 0]) ** 2) * dm).sum(-1)
        res[name] = dict(mse=float(err.mean()), mse_sharp=float(err[sharp].mean()),
                         repeat_rate=float((to_prev < to_true).float().mean()))
        feats[name] = h[b["kind"] == V.KIND_STATE].float().cpu()
    res["probe_r2_history"] = probe_r2(feats["history"], prev, dm)
    res["probe_r2_none"] = probe_r2(feats["none"], prev, dm)
    res["n"], res["n_sharp"] = n, int(sharp.sum())
    return res


def _other(keys):
    """For each i, the next j (cyclically) with keys[j] != keys[i]: a fixed swap; None if some i has none."""
    n, out = len(keys), []
    for i in range(n):
        j = next(((i + d) % n for d in range(1, n) if keys[(i + d) % n] != keys[i]), None)
        if j is None:
            return None
        out.append(j)
    return out


@torch.no_grad()
def view_report(vla, p, s, raws, steps=10, seed=0):
    """Does the chunk depend on the wrist view and on the instruction? (V2.md, section 5e; the v2 form
    of train.py's SwapCheck.) Every held-out sample is sampled with the same starting noise:
      normal       as recorded (its wrist view if it has one)
      instr        with the instruction of another sample whose instruction differs
    and the samples with a wrist view (s["wrist"] on) also
      wrist_on     as recorded
      wrist_off    without any wrist block
      wrist_swap   with the wrist views of a sample from another episode that has the same cameras (one, or a
                   left and a right one), so only the pictures change; n_wrist_swap samples have such a partner.
    Errors are mean absolute differences in the model's units over valid steps and numbers:
    <k>_swap_mae (against the recorded chunk), <k>_swap_step0_mae (first action only), <k>_swap_val_mae
    (against the truth); swap_norm_mae and wrist_on_val_mae are the recorded chunks against the truth.
    A model that ignores the wrist view (or the instruction) gives a near-zero wrist_off_swap_mae and
    wrist_swap_swap_mae (instr_swap_mae). Its noise is its own; training is untouched."""
    vla.eval()
    dev = next(vla.parameters()).device
    D = int(s.get("act_dim", V.ACT_DIM))
    n = len(raws)
    g = torch.Generator().manual_seed(seed + 9_000)
    noise = torch.randn(n, V.CHUNK, D, generator=g)
    true = torch.stack([torch.as_tensor(_pad(r["actions"], D)) for r in raws]).float()
    dm = torch.stack([torch.as_tensor(_pad(r.get("action_dim_mask", np.ones(np.asarray(r["actions"]).shape[-1], bool)), D))
                      for r in raws]).float()
    am = torch.stack([torch.as_tensor(np.asarray(r["action_mask"])) for r in raws]).float()

    def sample(rs, rows):
        b = clean_ready(vla, B.to_device(collate([v2_example(p, dict(r, reason=None), s, None, mode="none") for r in rs]), dev))
        _, img = image_tokens(vla, b, False)
        emb = lm_inputs(vla, b, img, torch.zeros(len(rs)) if vla.v2.quality is not None else None)
        _, kv = vla.lm(emb, b["attn"], b["pos"], capture=True)
        ctx = vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
        return V.S1.sample_actions(V._Velocity(vla, b), ctx, noise[rows].to(dev), steps=steps).float().cpu()

    def mae(a, b_, rows, first=False):
        w = am[rows][:, :, None] * dm[rows][:, None, :]
        if first:
            a, b_, w = a[:, :1], b_[:, :1], w[:, :1]
        return round(float(((a - b_).abs() * w).sum() / w.sum().clamp(min=1)), 6)

    out = dict(n=n)
    allr = list(range(n))
    pred = sample(raws, allr)
    out["swap_norm_mae"] = mae(pred, true, allr)
    oi = _other([task_text(r["instruction"]) for r in raws]) if n >= 2 else None
    if oi is not None:
        alt = sample([dict(r, instruction=raws[j]["instruction"]) for r, j in zip(raws, oi)], allr)
        out.update(instr_swap_mae=mae(pred, alt, allr), instr_swap_step0_mae=mae(pred, alt, allr, True),
                   instr_swap_val_mae=mae(alt, true, allr))
    wr = [i for i, r in enumerate(raws) if s.get("wrist") and r.get("has_wrist")]
    out["n_wrist"] = len(wr)
    if wr:
        rs = [raws[i] for i in wr]
        on = sample(rs, wr)
        out["wrist_on_val_mae"] = mae(on, true[wr], wr)
        variants = dict(wrist_off=(list(range(len(rs))), [dict(r, has_wrist=False) for r in rs]))
        ep = [str((r.get("value") or {}).get("episode", r.get("episode", k))) for k, r in enumerate(rs)]
        views = [wrist_views(r) for r in rs]
        ow = {}
        for cams in dict.fromkeys(tuple(v) for v in views):
            at = [i for i, v in enumerate(views) if tuple(v) == cams]
            ow.update({at[i]: at[j] for i, j in enumerate(_other([ep[i] for i in at]) or [])})
        if ow:
            at = sorted(ow)
            variants["wrist_swap"] = (at, [dict(rs[i], **views[ow[i]]) for i in at])
        out["n_wrist_swap"], out["n_two_wrists"] = len(ow), sum(len(v) == 2 for v in views)
        for k, (at, v) in variants.items():
            rows = [wr[i] for i in at]
            alt = sample(v, rows)
            out.update({f"{k}_swap_mae": mae(on[at], alt, rows), f"{k}_swap_step0_mae": mae(on[at], alt, rows, True),
                        f"{k}_swap_val_mae": mae(alt, true[rows], rows)})
    return out


def probe_r2(x, y, dm, ridge=1.0):
    """Two-fold ridge regression of y from x; the R^2 over y's valid numbers on the held-out folds."""
    n = len(x)
    idx = torch.arange(n)
    pred = torch.zeros_like(y)
    for fold in (0, 1):
        tr, te = idx[idx % 2 != fold], idx[idx % 2 == fold]
        xm, ym = x[tr].mean(0), y[tr].mean(0)
        xt = x[tr] - xm
        w = torch.linalg.solve(xt.T @ xt + ridge * torch.eye(x.shape[1]), xt.T @ (y[tr] - ym))
        pred[te] = (x[te] - xm) @ w + ym
    ss_res = (((y - pred) ** 2) * dm).sum()
    ss_tot = (((y - (y * dm).sum(0) / dm.sum(0).clamp(min=1)) ** 2) * dm).sum()
    return float(1 - ss_res / ss_tot.clamp(min=1e-9))


POOLED_AUROC = "auroc_mid_mixed_sources_deprecated"


def value_diagnostics(v, frame, ep_len, success, fps=None, group=None):
    """architecture.md, section 9.7, check 4: on successes, the rank correlation of V with minus the
    time to go; the area under the ROC curve for success against failure from V half-way through
    (40 to 60% of the episode); and the share of V's spread on successes that the step number alone
    explains (R^2 of a line in the step). Times are in seconds when fps is given, so robots at
    different frame rates rank together.
    group: each sample's source (domain and key). auroc_mid is the AUROC of one source alone. Over several, wins and failures
    come from different places (every ordinary demonstration is a win), and a V that only knows the source scores 0.97: that
    number is kept under POOLED_AUROC, to go on with old logs, and is no score. Read <domain>_auroc (anti_cheat_diagnostics)."""
    fps = np.ones(len(v)) if fps is None else fps
    v, frame, ep_len, success, fps = (np.asarray(x, np.float64) for x in (v, frame, ep_len, success, fps))
    success = success.astype(bool)
    out = {}
    ok = success
    if ok.sum() > 2:
        ttg = -(ep_len[ok] - 1 - frame[ok]) / fps[ok]
        rk = lambda x: np.argsort(np.argsort(x)).astype(np.float64)
        out["rank_corr_time_to_go"] = float(np.corrcoef(rk(v[ok]), rk(ttg))[0, 1])
        A = np.c_[frame[ok] / fps[ok], np.ones(ok.sum())]
        fit = A @ np.linalg.lstsq(A, v[ok], rcond=None)[0]
        spread = ((v[ok] - v[ok].mean()) ** 2).sum()
        out["step_r2"] = float(1 - ((v[ok] - fit) ** 2).sum() / spread) if spread > 1e-10 else float("nan")
    mid = (frame / np.maximum(ep_len - 1, 1) >= 0.4) & (frame / np.maximum(ep_len - 1, 1) <= 0.6)
    pos, neg = v[mid & success], v[mid & ~success]
    if len(pos) and len(neg):
        one = group is None or len({g for g, m in zip(group, mid) if m}) == 1
        out["auroc_mid" if one else POOLED_AUROC] = float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())
    return out


def _ranks(x):
    """Average ranks (ties share their mean rank), 0-based."""
    x = np.asarray(x, np.float64)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def auroc(pos, neg):
    """Area under the ROC curve of scores pos (positives) against neg (Mann-Whitney, ties count half)."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    if not len(pos) or not len(neg):
        return float("nan")
    r = _ranks(np.r_[pos, neg])
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


RESAMPLES, Z95 = 2000, 1.96


def auroc_range(v, success, key, episode, draws=RESAMPLES, seed=0) -> dict | None:
    """V's AUROC for wins against failures, each win compared with the failures of its own source key only, and how far it can be
    trusted: dict(auroc, lo, hi, won, failed), the last two in episodes. None when no key has both outcomes.
    The frames of one episode are not independent, so the 95% range redraws whole episodes, wins and failures apart, inside each
    key (percentiles of `draws` fixed draws). When every pair is ranked right (or wrong) every draw says the same: the open end is
    then Wilson's, for as many trials as the rarer outcome has episodes. No range (None) with fewer than 2 episodes of an outcome."""
    v, success, episode = np.asarray(v, np.float64), np.asarray(success, bool), np.asarray(episode)
    key = np.asarray(key, object)
    parts, won, failed = [], 0, 0
    for k in sorted(set(key.tolist()), key=str):
        side = []
        for ok in (True, False):
            at = np.flatnonzero((key == k) & (success == ok))
            at = at[np.argsort(episode[at], kind="stable")]
            first = np.flatnonzero(np.r_[True, episode[at][1:] != episode[at][:-1]]) if len(at) else at
            side.append((v[at], first))
        (p, ip), (n, jn) = side
        if not len(p) or not len(n):
            continue
        beats = (p[:, None] > n[None]) + 0.5 * (p[:, None] == n[None])
        parts.append((np.add.reduceat(np.add.reduceat(beats, ip, 0), jn, 1), np.diff(np.r_[ip, len(p)]), np.diff(np.r_[jn, len(n)])))
        won, failed = won + len(ip), failed + len(jn)
    if not parts:
        return None
    a = float(sum(u.sum() for u, _, _ in parts) / sum(p.sum() * n.sum() for _, p, n in parts))
    out, few = dict(auroc=a, lo=None, hi=None, won=won, failed=failed), min(won, failed)
    if few < 2:
        return out
    rng, top, low = np.random.default_rng(seed), np.zeros(draws), np.zeros(draws)
    for u, p, n in parts:
        wp, wn = (rng.multinomial(len(x), np.full(len(x), 1 / len(x)), draws).astype(np.float64) for x in (p, n))
        top += ((wp @ u) * wn).sum(1)
        low += (wp @ p) * (wn @ n)
    lo, hi = np.percentile(top / low, (2.5, 97.5))
    share = few / (few + Z95 ** 2)
    out.update(lo=float(min(lo, share) if a == 1 else lo), hi=float(max(hi, 1 - share) if a == 0 else hi))
    return out


def mean_range(rows) -> dict | None:
    """The mean of independent AUROCs and its 95% range from theirs (each end by adding the squares of the distances):
    rows of dict(auroc, lo, hi). None for fewer than two."""
    rows = list(rows)
    if len(rows) < 2:
        return None
    m, lo, hi = float(np.mean([r["auroc"] for r in rows])), None, None
    if all(r.get("lo") is not None for r in rows):
        far = lambda end: float(np.sqrt(sum((r[end] - r["auroc"]) ** 2 for r in rows))) / len(rows)
        lo, hi = max(0.0, m - far("lo")), min(1.0, m + far("hi"))
    return dict(auroc=m, lo=lo, hi=hi, domains=len(rows))


def paired_mean(numbers: dict, pre="value_") -> dict:
    """The mean AUROC over the paired domains (PAIRED_DOMAINS) named in `numbers` (anti_cheat_diagnostics' names after `pre`), as
    <pre>paired_auroc with _lo, _hi and _domains; {} with fewer than two."""
    m = mean_range({e: numbers.get(f"{pre}{d}_auroc" + (f"_{e}" if e != "auroc" else "")) for e in ("auroc", "lo", "hi")}
                   for d in PAIRED_DOMAINS if f"{pre}{d}_auroc" in numbers)
    return {} if m is None else {f"{pre}paired_auroc" + (f"_{e}" if e != "auroc" else ""): x for e, x in m.items() if x is not None}


def spearman(a, b):
    a, b = _ranks(a), _ranks(b)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def anti_cheat_diagnostics(v, frame, ep_len, success, fps, domain, key, episode, t0=1.0):
    """Checks that V learned success and not a shortcut (V2.md, section 5b), on held-out value samples
    without negatives:
      <d>_auroc, <d>_auroc_mid   V separating successes from failures within domain d (real, sim, PAIRED_DOMAINS), a win
                                 against the failures of its own source key only (auroc_range), on every frame and half-way
                                 through (40 to 60%); each with its 95% range over whole episodes, _lo and _hi
      <d>_episodes_won, _failed  how many episodes those rest on: with 7 + 7 the range is about 0.4 wide
      paired_auroc, _lo, _hi     the mean over the paired domains, the number to judge V by (V2.md, section 5)
      auroc_<key>                the same within one source key that has both outcomes (DROID's
                                 successes against DROID's failures: same robot, same cameras)
      <d>_v_t0, gap_t0           mean V in the first t0 seconds per domain, and real minus sim; on
                                 successes only too (gap_t0_success). Should stay near 0: the start of an
                                 episode says nothing about its outcome
      <d>_monotonic              Spearman of V with the time on successful episodes (pooled), and
      <d>_monotonic_episode      the mean of the per-episode Spearman over episodes with 3+ samples
      <d>_n, <d>_fail_share      frames, not episodes"""
    v, frame, ep_len, fps = (np.asarray(x, np.float64) for x in (v, frame, ep_len, fps))
    success = np.asarray(success, bool)
    domain, key, episode = np.asarray(domain, object), np.asarray(key, object), np.asarray(episode)
    out = {}
    t = frame / np.maximum(fps, 1e-9)
    frac = frame / np.maximum(ep_len - 1, 1)
    mid = (frac >= 0.4) & (frac <= 0.6)
    for d in ("real", "sim") + PAIRED_DOMAINS + VIEW_DOMAINS:
        m = domain == d
        if not m.any():
            continue
        out[f"{d}_n"] = int(m.sum())
        out[f"{d}_fail_share"] = round(float((~success[m]).mean()), 4)
        for name, at in ((f"{d}_auroc", m), (f"{d}_auroc_mid", m & mid)):
            r = auroc_range(v[at], success[at], key[at], episode[at])
            if r is not None:
                out[name] = r["auroc"]
                out.update({f"{name}_{e}": r[e] for e in ("lo", "hi") if r[e] is not None})
                if at is m:
                    out.update({f"{d}_episodes_won": r["won"], f"{d}_episodes_failed": r["failed"]})
        early = m & (t < t0)
        if early.any():
            out[f"{d}_v_t0"] = float(v[early].mean())
        if (early & success).any():
            out[f"{d}_v_t0_success"] = float(v[early & success].mean())
        ok = m & success
        if ok.sum() > 2:
            out[f"{d}_monotonic"] = spearman(v[ok], t[ok])
            per = []
            for e in np.unique(episode[ok]):
                me = ok & (episode == e)
                if me.sum() >= 3:
                    c = spearman(v[me], t[me])
                    if c == c:
                        per.append(c)
            if per:
                out[f"{d}_monotonic_episode"] = float(np.mean(per))
    for a, b_ in (("v_t0", "gap_t0"), ("v_t0_success", "gap_t0_success")):
        if f"real_{a}" in out and f"sim_{a}" in out:
            out[b_] = out[f"real_{a}"] - out[f"sim_{a}"]
    for k in np.unique(key):
        m = key == k
        if (m & success).any() and (m & ~success).any() and len(np.unique(domain[m])) == 1:
            out[f"auroc_{str(k).replace('/', '_')}"] = auroc(v[m & success], v[m & ~success])
    out.update(paired_mean(out, ""))
    return out


BY_POLICY_NAME = (0.64, 0.80)      # the AUROC in three of the paired sets from the name of the policy that drove, with no picture (V2.md, 5b)


def value_lines(numbers: dict) -> list[str]:
    """validate()'s value checks in words, the ones V is judged by first: wins against failures inside each domain, with the 95%
    range and the episodes behind it. numbers: validate()'s, or those of several fixed domains in one dict."""
    x, f = {k.removeprefix("value_"): v for k, v in numbers.items() if k.startswith("value_")}, lambda v: f"{v:.3f}"
    span = lambda k: f"{f(x[k])} ({f(x[k + '_lo'])} to {f(x[k + '_hi'])})" if k + "_lo" in x else f"{f(x[k])} (too few episodes for a range)"
    out = []
    for d in ("real", "sim") + PAIRED_DOMAINS + VIEW_DOMAINS:
        if f"{d}_n" not in x:
            continue
        if f"{d}_auroc" not in x:
            what = {0.0: "wins only", 1.0: "failures only"}.get(x[f"{d}_fail_share"], "no source with both outcomes")
            out.append(f"value {d}: no AUROC, {what} (n {x[f'{d}_n']} frames)")
            continue
        out.append(f"value {d}: wins against failures AUROC {span(f'{d}_auroc')}" + (f", half-way {span(f'{d}_auroc_mid')}" if f"{d}_auroc_mid" in x else "")
                   + f" | n {x[f'{d}_n']} frames of {x[f'{d}_episodes_won']} won and {x[f'{d}_episodes_failed']} failed episodes")
    if "paired_auroc" in x:
        some = x["paired_auroc_domains"] < len(PAIRED_DOMAINS)          # a store is missing, or a domain has one outcome only
        out.append(f"value, mean of {'only ' if some else 'the '}{x['paired_auroc_domains']} paired domains: AUROC {span('paired_auroc')}. Chance is 0.5, and "
                   f"knowing only which policy drove gives {BY_POLICY_NAME[0]:.2f} to {BY_POLICY_NAME[1]:.2f}: the lower end has to be above that"
                   + (f", with all {len(PAIRED_DOMAINS)} domains" if some else ""))
    if POOLED_AUROC in x:
        out.append(f"value {POOLED_AUROC} {f(x[POOLED_AUROC])} is no score: it compares wins and failures of different sources, which "
                   "the source alone tells apart")
    return out


# ---------- Sizes and cost ----------
def count(vla) -> dict:
    return V.count_parts(vla)


def estimate_cost(past_frames=4.0, labelled=1.0, video=True, split=None):
    """Training FLOPs per optimiser step of 256 robot and 256 image-text samples, v2 against v1's
    plain 2b and 2b with video, from token counts: 8 N T for a part that trains with its activations
    recomputed (forward, backward, forward again), 6 N T without recomputing, 2 N T for a pass
    without a graph. Attention's own T^2 term is left out (about 2% at these lengths). Token counts
    are our estimates (architecture.md, sections 1.3 and 8.2); past_frames is the mean number of
    valid past frames after history dropout; labelled the share of robot samples with reasoning
    labels; split the run's --reason-split (None: REASON_SPLIT). An estimate, not a measurement: the v2 pilot measures it."""
    split = reason_split(split)
    lm, vis, exp, val = 1.4094e9, 303.4e6, 443.6e6, 154.4e6
    fast, prompt_v1, prompt_v2 = 22, 18 + 1, 22 + 1
    # reasoning tokens per labelled sample in the full mode, by role, over a 40-frame episode:
    # 6 task steps (~315 tokens: memory in 90, effort 6, think ~50, subtask 12, memory out 90, motion 65),
    # 34 motion or context frames (~167: memory 90, subtask 12, motion 65)
    full = (6 * 315 + 34 * 167) / 40
    reason = labelled * (split[0] * full + split[1] * 12)
    mem_in = labelled * split[0] * 90
    img_v1, img_v2 = 2 + V.N_IMAGE_MERGE, 2 + V.N_IMAGE_MERGE + past_frames * HISTORY_TOKENS     # the 1.7B model of V2.md
    t_v1 = img_v1 + prompt_v1 + fast
    t_v2 = img_v2 + prompt_v2 + 1 + reason + fast
    v_prefix = img_v2 + prompt_v2 + mem_in
    video_exp = (8 * exp * 200 + 2 * 0.7 * exp * 200) if video else 0.0     # 8 actions + 192 video tokens; self-flow teacher
    robot_v1 = 8 * lm * t_v1 + 8 * vis * 256 + 6 * exp * 8
    robot_v1_video = 8 * lm * t_v1 + 8 * vis * 256 + video_exp
    robot_v2 = (8 * lm * t_v2 + 2 * lm * v_prefix + 8 * vis * 256 + 2 * vis * 256 * past_frames
                + (video_exp or 6 * exp * 8) + 8 * val * 10 + 2 * val * 10)
    text = 8 * lm * 160 + 8 * vis * 256          # an image-text sample of about 160 tokens (the same in v1 and v2)
    step = lambda r: 256 * (r + text)
    return dict(lm_tokens_v1=t_v1, lm_tokens_v2=round(t_v2, 1), value_prefix_tokens=round(v_prefix, 1),
                robot_flops_v1=robot_v1, robot_flops_v1_video=robot_v1_video, robot_flops_v2=robot_v2,
                step_flops_v1=step(robot_v1), step_flops_v1_video=step(robot_v1_video), step_flops_v2=step(robot_v2),
                ratio_robot=robot_v2 / robot_v1, ratio_step=step(robot_v2) / step(robot_v1),
                ratio_step_vs_video=step(robot_v2) / step(robot_v1_video))


# ---------- train.py's data and validation for v2 ----------
def make_source(a, split, frames_cls, fast, codes, augment, latents, text=None):
    """The raw-sample source of a v2 run. --v2-data bridge: Bridge alone through BridgeV2Source
    (reasoning from --reasoning-parquet; synthetic reasoning and a few made-up failures with
    --smoke). --v2-data <module>:<function>: the v2 loader, called as function(split=, args=,
    fast=, augment=, latents=); it returns an object with __len__, get(i, draw) and partner(i)
    (V2.md, "Interface"). text: the ViT head's instruction embeddings for Bridge (--vit-head-text;
    a v2 loader gives its own optional text_emb / has_text)."""
    if a.v2_data == "bridge":
        frames = frames_cls(split, root=a.data_root, state_clip=getattr(a, "state_clip", None) or 1.0,
                            action_clip=getattr(a, "action_clip", None) or 1.0, action_scale=getattr(a, "action_scale", None) or "range")
        reasoning = None
        if a.reasoning:
            if a.reasoning_parquet:
                reasoning = load_reasoning(a.reasoning_parquet)
            elif a.smoke:
                reasoning = synthetic_reasoning(frames)
        outcomes = real_fail = None
        if a.smoke:      # made-up outcomes so the value loss sees both, in both domains
            eps = np.unique(frames.ep)
            if stage5_settings(vars(a)) == STAGE5_OLD:
                outcomes = {int(e): False for e in eps[::4]}       # as before 21 Dec: every fourth a failure
            else:      # every fourth episode a practice run (half of them failed), every eighth a real failure
                outcomes = {int(e): bool(k % 2) for k, e in enumerate(eps[::4])}
                real_fail = [int(e) for e in eps[2::8]]
        src = BridgeV2Source(frames, fast, codes=codes, augment=augment, reasoning=reasoning, latents=latents,
                             outcomes=outcomes, real_failures=real_fail, fps=1 if a.smoke else 5,
                             value_step=getattr(a, "value_step", None) or VALUE_STEP_S, text=text,
                             text_dropout=getattr(a, "vit_text_dropout", 0.0) if split == "train" else 0.0,
                             text_seed=a.seed)
        src.label_files = {"bridge": RE.file_hash(a.reasoning_parquet)} if a.reasoning and a.reasoning_parquet else {}
        return src
    import importlib
    mod, fn = a.v2_data.split(":")
    return getattr(importlib.import_module(mod), fn)(split=split, args=a, fast=fast, augment=augment, latents=latents)


def _per_source_terms(vla, b, h, ctx, seed):
    """Per sample: the FAST cross-entropy sum and count (from the LM pass h), and the flow error sum
    and count over valid steps, from one more action pass with its own noise (seed), so the
    validation's other numbers keep their draws."""
    Bn = b["ids"].shape[0]
    dev = h.device
    fast_sum, fast_n = torch.zeros(Bn, device=dev), torch.zeros(Bn, device=dev)
    sel = b["fast_tgt"] >= 0
    if bool(sel.any()):
        ce = F.cross_entropy(vla.fast_head(h[sel]).float(), b["fast_tgt"][sel], reduction="none")
        rows = sel.nonzero()[:, 0]
        fast_sum.index_add_(0, rows, ce)
        fast_n.index_add_(0, rows, torch.ones_like(ce))
    g = torch.Generator().manual_seed(seed)
    actions, mask = b["actions"], b["action_mask"].float()
    tau = V.S1.sample_tau(Bn, g).to(actions.device)
    noise = torch.randn(actions.shape, generator=g).to(actions.device)
    t = tau[:, None, None]
    v = vla.action_velocity(ctx, t * noise + (1 - t) * actions, tau, b)
    err = V.dim_mean((v.float() - (noise - actions)) ** 2, b)
    return fast_sum, fast_n, (err * mask).sum(1), mask.sum(1)


def source_batches(src, n, batch, seed=0) -> list[list[int]]:
    """Index batches for source_report: about n fixed samples spread evenly over the sources of a mix (without their
    reasoning views, which hold the same rows, and the value-only sources), each batch from one source, so that a
    sample finds a partner of its own robot. A single source gives n of its own."""
    sets = [(k, x) for k, x in enumerate(getattr(src, "sets", []))
            if not src.names[k].endswith("+reason") and not getattr(x.f, "value_only", False)]
    parts = [(len(src) + int(src.raw[k]), len(x)) for k, x in sets] or [(0, len(src))]
    each, out = max(2, n // len(parts)), []
    for j, (first, size) in enumerate(parts):         # past the pool an index names a row directly (V2Mix.locate)
        pick = first + np.sort(np.random.default_rng((seed, 89, j)).choice(size, min(each, size), replace=False))
        out += [x.tolist() for x in np.array_split(pick, -(-len(pick) // max(2, batch)))]
    return out


def same_robot(b, ok) -> list[int]:
    """Per sample with ok, another ok sample of its source and robot tag: the next one of another episode, else the
    next one; -1 without any."""
    tag, ep, B_ = list(zip(b["source"], b["embodiment"])), b["v_epid"].tolist(), len(b["index"])
    ok, out = [bool(x) for x in ok], []
    for i in range(B_):
        c = [j % B_ for j in range(i + 1, i + B_) if ok[i] and ok[j % B_] and tag[j % B_] == tag[i]]
        out.append(next((j for j in c if ep[j] != ep[i] or ep[j] < 0), c[0] if c else -1))      # -1: human video
    return out


@torch.no_grad()
def source_checks(vla, b, gen, steps=10) -> dict:
    """What the video part does on a batch, name -> (sum, count) per sample.
    moving_*: the video loss at noise 0.95 on the fifth of the target tokens that change most, all with the same video
    noise. With the sample's true actions (true), pure noise at noise time 1 (noise) or the true actions of another
    sample of its robot (swapped) to read; and the prediction made with the true actions held against other targets:
    that other sample's frames (target_swapped) or noise (target_noise). true below swapped: the actions are used;
    true below target_swapped: the prediction is of this scene. moving_true_acts: true over the samples with actions alone,
    the ones noise and swapped are measured on; compare those three where a robot tag has samples without actions (hands).
    video: the held-out video loss as v1 logged it, at drawn noise times and with the actions as noisy as the policy's.
    mae_clean_*: the mean absolute error of the sampled actions (normalised units, valid steps) with the current
    frame's own clean latent (real), that of another sample of its robot (swapped) or none (hidden)."""
    b = encode_video(b, vla.latent_encoder, (vla.video.lat_mean, vla.video.lat_std)) if vla.latent_encoder is not None else b
    dev, Bn, out = b["actions"].device, len(b["index"]), {}
    _, img = image_tokens(vla, b, False)
    emb = lm_inputs(vla, b, img, torch.zeros(Bn) if vla.v2.quality is not None else None)
    _, kv = vla.lm(emb, b["attn"], b["pos"], capture=True)
    ctx = vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
    acts = b["action_mask"].any(1)
    f = lambda x: x.float().cpu()

    p = torch.tensor(same_robot(b, b["has_video"]), device=dev)
    if bool((p >= 0).any()):
        q = p.clamp(min=0)
        vd = vla.video_draws(b, gen, tau_t=torch.full((Bn,), 0.95, device=dev))
        noise, other = (torch.randn(x.shape, generator=gen).to(dev) for x in (b["actions"], vd["x"]))
        change = (vd["x"] - vla.video.normalise(b["latents"])[:, :1]).pow(2)
        change = V.patchify(change).mean(-1)
        w = V.VLA.video_token_weight(vd)
        w = torch.ones_like(change) if w is None else w
        change = change.masked_fill(w == 0, -1.0)     # a target past the episode's end is no moving token
        w = w * (change >= change.quantile(0.8, dim=1, keepdim=True)) * (p >= 0)[:, None]
        zero, keys = torch.zeros(Bn, device=dev), b.get("action_valid")
        for name, x, ta, ak in (("true", b["actions"], zero, keys), ("noise", noise, zero + 1, keys),
                                ("swapped", b["actions"][q], zero, None if keys is None else keys[q])):
            _, extra = vla.expert(ctx, V.mask_dims(x, b), ta, b["state"], b["act_pos"], vla.lm.rope,
                                  video=vla.video_inputs(b, vd, ta), act_keys=ak)
            pred = vla.video.video_out(vla.video_target_rows(extra["video_h"], vd)).float()
            err = lambda x0: ((pred - V.patchify(vd["noise"] - x0)).pow(2).mean(-1) * w).sum(1)
            if name == "true":
                out.update(moving_true=(f(err(vd["x"])), f(w.sum(1))), moving_true_acts=(f(err(vd["x"]) * acts), f(w.sum(1) * acts)),
                           moving_target_swapped=(f(err(vd["x"][q])), f(w.sum(1))),
                           moving_target_noise=(f(err(other)), f(w.sum(1))))
            else:                                     # human video without actions has none to swap
                out["moving_" + name] = f(err(vd["x"]) * acts), f(w.sum(1) * acts)

    if vla.clean_route():
        p = torch.tensor(same_robot(b, vla.clean_ok(b) & acts), device=dev)
        if bool((p >= 0).any()):
            nz = torch.randn(b["actions"].shape, generator=gen).to(dev)
            m = b["action_mask"].float() * (p >= 0)[:, None]
            swapped = b["latents"].clone()
            swapped[:, 0] = b["latents"][p.clamp(min=0), 0]
            for name, bb in (("real", b), ("swapped", dict(b, latents=swapped)),
                             ("hidden", dict(b, has_clean=torch.zeros_like(vla.clean_ok(b))))):
                x = V.S1.sample_actions(V._Velocity(vla, bb), ctx, nz, steps=steps).float()
                out["mae_clean_" + name] = f((V.dim_mean((x - b["actions"]).abs(), b) * m).sum(1)), f(m.sum(1))

    if bool(b["has_video"].any()):                    # drawn last, so the numbers above keep their draws
        noise, tau = vla.flow_noise(b["actions"], gen)
        vd, t = vla.video_draws(b, gen), tau[:, None, None]
        _, extra = vla.expert(ctx, V.mask_dims(t * noise + (1 - t) * b["actions"], b), tau, b["state"], b["act_pos"], vla.lm.rope,
                              video=vla.video_inputs(b, vd, tau), act_keys=b.get("action_valid"))
        out["video"] = tuple(map(f, vla.video_loss(extra, vd, tau)["video_rows"]))
    return out


def source_report(vla, loader, device, amp, steps=10, share=None) -> tuple[dict, dict]:
    """source_checks over a loader of source_batches, with fixed draws: ({source: numbers}, {robot tag: numbers}),
    each with check_samples, the samples it saw. share: as in validate."""
    per: tuple[dict, dict] = ({}, {})

    def check(bi, b):
        b = B.to_device(b, device)
        with amp:
            got = source_checks(vla, b, torch.Generator().manual_seed(30_000 + bi), steps)
        return list(zip(b["source"], b["embodiment"])), {k: (x.tolist(), n.tolist()) for k, (x, n) in got.items()}
    for rows, got in (share or B.Share()).map(check, loader):
        for i, names in enumerate(rows):
            for tot, nm in zip(per, names):
                t = tot.setdefault(nm, {"check_samples": 0})
                t["check_samples"] += 1
                for k, (x, n) in got.items():
                    a = t.setdefault(k, [0.0, 0.0])
                    a[0], a[1] = a[0] + x[i], a[1] + n[i]
    return tuple({nm: {k: x if k == "check_samples" else round(x[0] / x[1], 5) if x[1] else None for k, x in t.items()}
                  for nm, t in sorted(tot.items())} for tot in per)


ACC_WITHIN = (0.05, 0.1, 0.2, 0.3, 0.5)      # train.ACC_THRESHOLDS
TURN_DEG = 45.0                              # a large wrist turn in the validation (fixed_val.py's set "turn")


def chunk_errors(pred, b) -> dict:
    """The squared error of a batch's sampled chunks [B, chunk, D] and of standing still, by sample: {name: [B]}, sums over the
    valid steps. Standing still is no movement of the arm (0: true of every source whose actions are deltas or relative targets
    at the symmetric scale, as in run v2) with each gripper held at the chunk's first value; an all-zero chunk would mean
    a closed gripper. mse and still: the mean over the robot's own numbers; arm_* and grip_*: over its arm's numbers and its
    grippers (GRIP_SLOTS) alone. n: the steps; grip_n: those of robots with a gripper (tracked hands have none)."""
    true, m = b["actions"].float(), b["action_mask"].float()
    dm = b.get("action_dim_mask")
    dm = torch.ones(true.shape[0], true.shape[-1], device=true.device) if dm is None else dm.to(true.device).float()
    slot = torch.zeros(true.shape[-1], device=true.device)
    slot[[k for k in GRIP_SLOTS if k < true.shape[-1]]] = 1.0
    grip, arm = dm * slot, dm * (1 - slot)
    still = true[:, :1] * grip[:, None]
    part = lambda err, of: ((err * of[:, None]).sum(-1) / of.sum(-1).clamp(min=1)[:, None] * m).sum(1)
    err, base = (pred - true) ** 2, (still - true) ** 2
    return dict(mse=(V.dim_mean(err, b) * m).sum(1), still=(V.dim_mean(base, b) * m).sum(1), n=m.sum(1),
                arm_mse=part(err, arm), arm_still=part(base, arm), grip_mse=part(err, grip), grip_still=part(base, grip),
                grip_n=m.sum(1) * (grip.sum(-1) > 0))


ERROR_SUMS = ("mse", "still", "n", "arm_mse", "arm_still", "grip_mse", "grip_still", "grip_n")
TURN_SUMS = ("turn_n", "turn_rec", "turn_pred", "turn_share")


def error_means(t) -> dict:
    """chunk_errors' sums as the logged means, None where nothing was measured."""
    r5 = lambda a, n: round(a / n, 5) if n else None
    return dict(chunk_mse=r5(t["mse"], t["n"]), still_mse=r5(t["still"], t["n"]), chunk_rel=r5(t["mse"], t["still"]),
                arm_mse=r5(t["arm_mse"], t["n"]), arm_still_mse=r5(t["arm_still"], t["n"]),
                gripper_mse=r5(t["grip_mse"], t["grip_n"]), gripper_still_mse=r5(t["grip_still"], t["grip_n"]))


def turn_rows(turns, pred, b, deg=TURN_DEG) -> dict:
    """The wrist turns of a batch's sampled chunks, by sample: {name of TURN_SUMS: [B]}. turns (v2_frames.V2Mix.chunk_turns):
    (sample index, its valid steps of the chunk) -> (the recorded chunk's largest turn, the sampled one's, both in degrees, and
    the signed share of the recorded one that the sampled chunk makes), or None where there is no wrist to measure."""
    out = {k: [0.0] * len(pred) for k in TURN_SUMS}
    x = pred.float().cpu().numpy()
    for j, (i, n) in enumerate(zip(b["index"].tolist(), b["action_mask"].sum(1).tolist())):
        got = turns(i, x[j, :int(n)]) if n else None
        if got is not None:
            rec, made, share = got
            out["turn_n"][j], out["turn_rec"][j], out["turn_pred"][j] = 1.0, float(rec > deg), float(made > deg)
            out["turn_share"][j] = float(share) if rec > deg else 0.0
    return out


def turn_means(t) -> dict:
    """turn_rows' sums as the logged numbers: turn_rate, the share of the frames whose sampled chunk turns the wrist more than
    TURN_DEG, beside the recorded chunks' (turn_rate_recorded); turn_share_done, how much of the recorded turn the sampled chunk
    makes, signed (1: all of it, 0: none, below 0: the other way), the mean over the turn_frames whose recorded chunk turns that far."""
    if not t["turn_n"]:
        return {}
    return dict(turn_rate=round(t["turn_pred"] / t["turn_n"], 5), turn_rate_recorded=round(t["turn_rec"] / t["turn_n"], 5),
                turn_frames=int(t["turn_rec"]), **({"turn_share_done": round(t["turn_share"] / t["turn_rec"], 5)} if t["turn_rec"] else {}))


@torch.no_grad()
def validate(vla, s, loader, raws, prompter, device, amp, sample_steps=10, copycat=True, view_raws=None,
             source_loader=None, value_only=False, one_lm_pass=False, share=None, turns=None):
    """Held-out v2 terms with q = 0 and fixed draws: flow, FAST, reasoning text, value; the sampled
    chunk's error (valid steps and numbers, the model's units) against standing still, in all and for the arm and the gripper apart (chunk_errors); the
    value checks of architecture.md, section 9.7; and (with history) the copycat check. per_source:
    the same flow, FAST, chunk error and value split by the samples' source (the v2 loader's source
    name, else the robot tag), with its sample count; its flow uses its own noise draws. chunk_rel is
    chunk_mse over still_mse (1: no better than standing still). per_robot: the same by robot tag. turns (V2Mix.chunk_turns):
    also how far the sampled chunks turn the wrist (turn_means), in all and in both splits. With the
    wrist camera on (s["wrist"]): views, view_report() on view_raws (default raws): the wrist view on,
    off and swapped, and the instruction swapped. Both take the samples whose actions show the task done (shown_right) and leave
    the rest out. action_accuracy: the share of the valid steps with every number of the robot within t of the truth, for each t
    of ACC_WITHIN (v1's action_accuracy). source_loader (a run with video): source_report's numbers join
    per_source and per_robot. value_only: the value terms alone, no policy pass
    (fixed_val.py's domains). The policy's terms, the sampled chunks and the split by source read one LM pass.
    one_lm_pass (train.py --pack): the value expert reads it too (value_pass, kv), the same numbers up to rounding;
    without it, and with value_only, the value prefix runs on its own.
    share (batches.Share, train.py --parallel-val): several GPUs measure, each the batches of its own loaders; the
    draws follow the batch's number, the sums are added up in the batches' order, and every GPU returns the whole answer.
    The value expert's slow copy is never read here."""
    share = share or B.Share()
    vla.eval()
    raws, view_raws = [r for r in raws if shown_right(r)], None if view_raws is None else [r for r in view_raws if shown_right(r)]
    acc = dict(flow=0.0, flow_n=0.0, fast=0.0, fast_n=0, reason=0.0, reason_n=0, reason_ok=0, value=0.0, value_n=0.0,
               **dict.fromkeys(ERROR_SUMS + TURN_SUMS, 0.0), **{f"within {t}": 0.0 for t in ACC_WITHIN})
    per: dict[tuple, dict] = {}                     # (source, robot tag) -> sums
    vs, fr, ln, ok, hz, dm, ky, ep = lists = [], [], [], [], [], [], [], []

    def measure(bi, b):
        """One batch as plain numbers: its samples' names, what it adds to acc and to per, and to the value checks' lists."""
        got = dict(acc={}, per=[], lists=[])
        b = B.to_device(b, device)
        b = b if value_only else clean_ready(vla, b)
        g = torch.Generator().manual_seed(10_000 + bi)
        Bn = b["ids"].shape[0]
        names = got["names"] = list(zip(b.get("source") or b["embodiment"], b["embodiment"]))
        with amp:
            feats, img = image_tokens(vla, b, False)
            emb = lm_inputs(vla, b, img, torch.zeros(Bn) if vla.v2.quality is not None else None)
            h, kv = lm = policy_lm(vla, b, emb) if not value_only else (None, None)
            if vla.v2.value is not None:
                vl, ql, _, _ = value_pass(vla, b, emb, None, kv=kv if one_lm_pass and vla.lm.flat and not value_only else None)
                o = value_loss(b, vl, ql, None)
                got["acc"].update(value=float(o["value_sum"]), value_n=o["value_n"])
                for nm in set(names):
                    w = torch.tensor([x == nm for x in names], dtype=torch.float32)
                    o_s = value_loss(b, vl, ql, None, weight=w)
                    got["per"].append((nm, dict(value=float(o_s["value_sum"]), value_n=o_s["value_n"])))
                has = b["v_has"].bool()
                hl = has.cpu().tolist()
                got["lists"] = [expectation(vl)[has].cpu().tolist(), *(b[k][has].cpu().tolist() for k in ("v_frame", "v_len", "v_success", "v_fps")),
                                [x for x, h_ in zip(b.get("v_domain", [""] * Bn), hl) if h_], [x for x, h_ in zip(b["v_key"], hl) if h_],
                                b["v_epid"][has].cpu().tolist() if "v_epid" in b else [0] * int(sum(hl))]
            if value_only:
                return got
            o = policy_terms(vla, b, emb, feats, g, vit=False, lm=lm)
            ctx = vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
            noise = torch.randn(b["actions"].shape, generator=g).to(device)
            pred = V.S1.sample_actions(V._Velocity(vla, b), ctx, noise, steps=sample_steps).float()
            ps = _per_source_terms(vla, b, h, ctx, 20_000 + bi)
        m = b["action_mask"].float()
        true = b["actions"].float()
        rows = {k: x.tolist() for k, x in chunk_errors(pred, b).items()}
        rows.update(turn_rows(turns, pred, b) if turns is not None else {})
        got["acc"].update(flow=float(o["flow_sum"]), flow_n=o["flow_n"], fast=float(o["fast_sum"]), fast_n=o["fast_n"],
                          reason=float(o["reason_sum"]), reason_n=o["reason_n"], reason_ok=o["reason_correct"],
                          **{k: sum(x) for k, x in rows.items()})
        far = (pred - true).abs() * (b["action_dim_mask"][:, None] if b.get("action_dim_mask") is not None else 1)
        got["acc"].update({f"within {t}": float(((far < t).all(-1) * m).sum()) for t in ACC_WITHIN})
        rows.update({k: x.tolist() for k, x in zip(("fast", "fast_n", "flow", "flow_n"), ps)})
        got["per"] += [(nm, dict(samples=1, **{k: x[j] for k, x in rows.items()})) for j, nm in enumerate(names)]
        return got
    for got in share.map(measure, loader):
        for nm in got["names"]:
            per.setdefault(nm, {k: 0.0 for k in ("samples", "flow", "flow_n", "fast", "fast_n", *ERROR_SUMS, *TURN_SUMS,
                                                 "value", "value_n")})
        for k, x in got["acc"].items():
            acc[k] += x
        for nm, d in got["per"]:
            for k, x in d.items():
                per[nm][k] += x
        for whole, x in zip(lists, got["lists"]):
            whole += x
    out = dict(flow=acc["flow"] / max(acc["flow_n"], 1), fast=acc["fast"] / max(acc["fast_n"], 1),
               chunk_mse=acc["mse"] / max(acc["n"], 1), still_mse=acc["still"] / max(acc["n"], 1),
               **{k: v for k, v in error_means(acc).items() if v is not None and k not in ("chunk_mse", "still_mse", "chunk_rel")}, **turn_means(acc))
    if acc["n"]:
        out["action_accuracy"] = {str(t): round(acc[f"within {t}"] / acc["n"], 4) for t in ACC_WITHIN}
    r5 = lambda a, n: round(a / n, 5) if n else None
    def split(part):                                 # part 0: by source, 1: by robot
        tot: dict[str, dict] = {}
        for nm, p in per.items():
            t = tot.setdefault(nm[part], dict.fromkeys(p, 0.0))
            for k, x in p.items():
                t[k] += x
        return {nm: dict(samples=int(p["samples"]), flow=r5(p["flow"], p["flow_n"]), fast=r5(p["fast"], p["fast_n"]),
                         **error_means(p), **turn_means(p), value=r5(p["value"], p["value_n"]))
                for nm, p in sorted(tot.items())}
    out["per_source"], out["per_robot"] = split(0), split(1)
    if source_loader is not None:
        for part, got in zip((out["per_source"], out["per_robot"]), source_report(vla, source_loader, device, amp, sample_steps, share)):
            for nm, x in got.items():
                part.setdefault(nm, dict(samples=0)).update(x)
    if acc["reason_n"]:
        out.update(reason=acc["reason"] / acc["reason_n"], reason_acc=acc["reason_ok"] / acc["reason_n"])
    if acc["value_n"]:
        out["value"] = acc["value"] / acc["value_n"]
        out.update({f"value_{k}": round(v, 4) for k, v in value_diagnostics(vs, fr, ln, ok, hz, list(zip(dm, ky))).items()})
        if s.get("value_diagnostics_domains", True) and dm:
            ac = anti_cheat_diagnostics(vs, fr, ln, ok, hz, dm, ky, ep)
            out.update({f"value_{k}": (round(v, 4) if isinstance(v, float) else v) for k, v in ac.items()
                        if not (isinstance(v, float) and v != v)})
    vr = view_raws if view_raws is not None else raws
    jobs = {}
    if copycat and s.get("history") and len(raws) >= 4:
        jobs["copycat"] = lambda: copycat_report(vla, prompter, s, raws, steps=sample_steps)
    if s.get("wrist") and len(vr) >= 2:
        jobs["views"] = lambda: view_report(vla, prompter, s, vr, steps=sample_steps)
    with amp:      # several GPUs with bf16 weights: outside autocast the projector gets float32 features
        done = dict(zip(jobs, share.each(list(jobs.values()))))
    if "copycat" in done:
        cc = done["copycat"]
        out["copycat"] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in
                          ((k2, v2) for k2, v2 in cc.items() if not isinstance(v2, dict))}
        for name in ("history", "none", "shuffled"):
            out["copycat"].update({f"{name}_{k}": round(v, 5) for k, v in cc[name].items()})
    if "views" in done:
        out["views"] = done["views"]
    vla.train()
    return out
