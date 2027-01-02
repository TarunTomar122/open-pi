# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
#   "diffusers==0.39.0",
#   "accelerate==1.14.0",
# ]
#
# # diffusers: the Wan VAE that encodes the current frame for a --action-latent checkpoint (as train.py). accelerate: as in train.py.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Serve a stage-2 policy to the simulator over localhost (the policy half of the SimplerEnv bridge).

The simulator runs in the pipeline-check environment (Python 3.10, torch 2.5, SAPIEN 2); the
stage-2 model needs Python 3.12, torch 2.14 and transformers 4.57. They cannot share a process,
so this server holds the model and sim_client.py drives the simulator and calls it. One call:

  POST /act   body: an .npz with
                image        [256, 256, 3] uint8, the camera frame already resized by the client
                             (sim_eval.resize_frame: 640 x 480 squashed with cv2 Lanczos, the
                             way the Bridge frames were made)
                state        [7] float32, the raw Bridge state (x y z, roll pitch yaw, gripper)
                instruction  a string
                noise        [8, 7] float32, the starting noise of the flow (the client keys it on
                             task, layout, seed and call number, as stage 1 does)
              answer: an .npz with chunk_raw [8, 7] (metres, radians, gripper 0 ... 1),
                chunk_norm [8, 7] (the model's units), state_norm [7], seconds (model time) and
                nonfinite (how many chunk numbers were infinite or missing and were replaced)
  GET /health JSON: ok, how many calls it answered (and how many had nonfinite numbers), and "latency": total_ms of the
              last call, with --profile-latency 1 its stages too. It answers during a call too and closes its connection
  GET /info   JSON: the checkpoint, its step, the precision, the stats file's hash; for a run-v2
              checkpoint also "v2": what the client must send (past frames and their seconds) and
              the run-time settings below, and "fast_files": the hashes of the FAST tokenizer it trained with
Every connection has a thread of its own, and the model runs one call at a time (Server).

A run-v2 checkpoint (V2.md, section 5d) takes, in the same body, the client's past frames:
                past_images  [5, 256, 256, 3] uint8, the frames 5, 4, 3, 2 and 1 s before this one
                             (oldest first), resized as the current one; zeros where there is none
                past_valid   [5] bool, which of them exist (the episode's first seconds have fewer)
                episode      a string naming the episode, and step, the environment step of this
                             frame (the reasoning state is kept per episode and starts at step 0)
              and builds the sample training builds (v2.v2_example: 256 + 5 x 16 image tokens, the
              "widowx" tag, the Bridge numbers padded to 32), with
                --quality q       the quality token (default 0: behaviour cloning. In training q stays 0 on
                                  demonstrations unless --quality-start is reached, and only failures see a q
                                  above 0, so 1.0 needs a run whose quality token was switched on, or one trained with
                                  --offline-recap-frac: there 1 asks for the quick demonstrations' way)
                --reasoning m     off (default), subtask (the model writes its subtask first) or on
                                  (effort, think, subtask, memory and motion on P13's cadence: a task
                                  step every 8 frames, motion steps in between; the memory it writes
                                  is its next input memory)
                --best-of N       N chunks from N noises (the client's first) in one batched flow,
                                  each scored by the value expert's Q(s, a); the best is returned
                                  (--best-of-pick mean: E[Q], V-GPS's greedy choice; q25: Q's 25th
                                  percentile). N = 1 (default): one chunk, as before. Q reads the
                                  chunks as the robot would execute them, inside the training range (scored_in_range)
                --cfg-scale w     language classifier-free guidance (trained by --instruction-dropout;
                                  default 1 = off)
              The answer gains text (what the model wrote), scores [N] and best (the chunk sent).
              A run-v1 checkpoint refuses these flags and serves exactly as before.
              Optional in the body, for a checkpoint trained with --wrist 1 (V2.md, section 5e):
                wrist_image  [256, 256, 3] uint8, the wrist camera's current frame, resized as the
                             main one; never centre-cropped. Without it the sample has no wrist block,
                             as training's samples without a wrist view; a checkpoint without the
                             wrist camera refuses it
                wrist_left_image, wrist_right_image  the same for a two-arm robot, one picture per
                             camera, in place of wrist_image; one may be missing. Never both views in
                             one picture
              A checkpoint trained with --action-latent 1 (V2.md, section 5g) also reads the Wan latent of
              the current frame, which the server encodes itself:
                --clean-latent auto|skip   auto (default): as trained (or as finetune.py adapted it); skip: without it (no VAE needed)
              One trained with --jepa-bidir above 0 (section 5n) can also serve with rows that read the actions:
                --jepa-bidir-serve 0|1     0 (default): the actions read the rows and the rows no action, as in the
                                     other training samples; 1: both ways
                --jepa-hide-serve 0|1      1: the actions do not read the rows, as in 15% of the training samples
              Test-time scaling without a value expert (test_time.py), off by default:
                --tts-n N --tts-pick P     N chunks a call; P picks one: medoid (default), cluster, coherent or jepa
              A new chunk that goes on where the last one was cut off (inpainted), off by default:
                --prefix-inpaint-steps K   a call may also hold
                                       prev_tail  [n, slots] float32, the steps of the last chunk_raw that the robot has not executed when
                                                  the new chunk takes over, in the same units. Its row 0 is the step the new chunk's row 0 is for
                                     The first min(K, n) steps of the new chunk are then those, and the flow makes the others to fit
                                     them. The answer says how many (inpainted). A call without it is an ordinary one; with K = 0 one
                                     with it is refused. K must leave steps to make: at most the horizon less one
              and, for a robot other than the simulator's WidowX (a physical SO-100, say):
                --robot TAG          the robot tag of the prompt (default widowx), as the v2 loader
                                     wrote it (so100, so101, franka_droid, ...)
                --robot-store DIR    a packed v2 store of that robot (datasets/v2/<source>): its
                                     meta/stats.json and meta/info.json give the normalisation, the
                                     used slots and the chunk horizon in place of Bridge's
                --stats-key KEY      the statistics entry of that store (per set for SO-100); needed
                                     when the store holds more than one
                --so100-arm U        in place of --robot-store: an SO-100/101 the run never saw, with no
                                     statistics of its own. U says how it counts its joints: degrees or
                                     percent (LeRobot's present calibration, zero in the middle of each
                                     joint's range, with use_degrees or in -100 ... 100), or old (the
                                     calibration before June 2025, in degrees). The chunk comes back by the
                                     checkpoint's own scale, five degrees that are the same on every arm;
                                     only the state and the gripper take the training arms' typical range
                                     (so100_arm in the checkpoint). With --robot so100 or so101. A
                                     checkpoint that reads the clean latent also needs --robot-store
                                     <so100_v3>, only for its meta/latent_stats.json
                --so100-gripper S,O  with --so100-arm: what this arm's gripper reads shut and as wide open as the
                                     task needs, in 0 ... 100 after the client's signs and offsets, in place of the typical arm's range, for
                                     the state and the target. The model says how open as a share of that range,
                                     so without the option the jaws cannot be told to open past the typical
                                     arm's upper end (about 44 of 100). The five joints are scaled as without it
                --so100-relative     arm targets relative to the state, as OPI_V2_SO100_RELATIVE trained
                                     (only for a checkpoint that does not say; the scale is the checkpoint's)
                --so100-calib FILE   so100_calib.py's verdicts, for a community SO-100 store: a set the
                                     loader trained with shoulder_lift turned over is turned back here.
                                     Default as the loader: $OPI_V2_SO100_CALIB, else the file under the
                                     store's data root; "off" only if the run trained without it
                --allow-mismatch     serve although a setting differs from the run's (below)
              A run on a v2 mix wrote its settings and each source's action statistics into the checkpoint
              ("fast_settings", "key_stats"), and how it scaled the SO-100 family (so100_relative, so100_scale: the
              five degrees that count as 1, so100_scales: the same in each set's units, so100_degrees: what a unit
              of a joint counted in -100 ... 100 is). The server scales by those
              alone; an OPI_V2_SO100_RELATIVE or _SCALE set to something else here stops it. It compares the robot tag and the
              statistics of the set it serves with them, and --quality with the step at which the quality token
              switched on, and stops on a difference: the policy would still answer, with wrong actions.
              The state is then the robot's raw numbers in the store's units (convert.py), 7 for one arm and 14 for
              two (the length of dim_mask in /info), and chunk_raw comes back in the same units, [8, 14] for two arms.
              noise may stay [8, 7] or have the robot's width.

What happens to a call is what training does to a Bridge sample (loader.BridgeFrames and
batches.robot_example / collate): the instruction is normalised (lower case, no full stop), the
first 6 state numbers are mapped to -1 ... 1 with stats.json's 1st-99th percentiles (a v2 chunk by -m ... m,
OPI_V2_ACTION_SCALE, if the checkpoint says symmetric; one that does not say was range), the prompt is
"[start] [64 image tokens] [end] Task: <instruction>\\n [STATE]" with the same positions, read mask
and action positions, and the image goes through vla.prepare_image. The action expert then takes
10 Euler steps from the noise (vla.sample_actions), and the chunk goes back to metres and radians
with loader.Normaliser.action_inverse. The client turns that into simulator actions exactly as
stage 1 does (sim_eval.actions_to_simpler) and executes the first 4 of the 8.

Faster calls, for a robot that waits for its next chunk (fast_serve.py; all off by default, and then every number is as before):
  --skip-unused-value 1   with one chunk a call, leave out the value expert and the second pass of the language model that it
                          needs. The chunk is the same to the last bit. The answer's value is then nan and its scores are empty, as from a
                          checkpoint without a value expert. With --best-of above 1 the value expert picks the chunk, so it stays
  --compile-flow 1        torch.compile the action expert's step. The server compiles and checks it before it answers: if
                          that fails, or a chunk is not the plain one's up to the rounding it measures, it serves the plain flow and
                          says so; so it does when a later compiled step fails, makes numbers that are not finite or would compile again
  --profile-latency 1     one line a call, and /health, with the milliseconds of vision, language model, flow, value expert and
                          the rest

The whole frame is used by default, also for a model trained with random crops (batches.ImageAug):
evaluation keeps the full frame. --center-crop 0.9 (the share of the area kept) exists for
comparisons only.

--ema evaluates the EMA weights that train.py --eval-ema keeps (in final.pt, weights/step<N>.pt and
ckpt/latest.pt) instead of the raw weights; a checkpoint without them is refused (vla.ema_weights),
also when it holds a self-flow teacher under "ema". Whether raw or EMA weights go forward is chosen
on practice layouts only, before any test score (docs/evaluation.md).

Precision: on a card with bfloat16 the weights stay float32 under bfloat16 autocast, as in training.
An 11 GB card has no bfloat16 and cannot hold the 2.8B weights in float32, so there the weights are
cast to float16 and run under float16 autocast.

Run from the repo root:
  uv run stages/02-base-vla/sim_server.py --ckpt outputs/stage2/s2b-qwen3-1/final.pt
  uv run stages/02-base-vla/sim_server.py --ckpt outputs/stage2/s2b-qwen3-1/final.pt --ema   # the EMA weights
  uv run stages/02-base-vla/sim_server.py --random qwen3            # random weights, for a smoke test
  uv run stages/02-base-vla/sim_server.py --random qwen3 --tiny --self-test   # laptop check, no client
  uv run stages/02-base-vla/sim_server.py --random qwen3 --tiny --v2 --best-of 4 --reasoning on --self-test
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import queue
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402  (also puts the stage-0 data folder on the path)
from batches import Prompter, collate, make_prompter, robot_example, to_device  # noqa: E402
import fast_record  # noqa: E402
import fast_serve as FS  # noqa: E402
from common import Paths, normalise_instruction  # noqa: E402
from loader import Normaliser  # noqa: E402


def video_settings(a: dict):
    """The VideoParts settings a stage-3 (--video) checkpoint was built with; train.video_settings
    on the saved arguments."""
    return V.video_settings(a)


# The v2 parts a random --v2 model gets (as test_v2.py's S_ALL): history, reasoning, value, quality.
RANDOM_V2 = dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32, pad_mask=1,
                 state_clip=5.0, action_clip=2.0, action_scale="symmetric")
V2_FLAGS = dict(quality=None, reasoning=None, best_of=None, cfg_scale=None, best_of_pick=None, robot=None,
                robot_store=None, stats_key=None, so100_relative=None, so100_calib=None, so100_arm=None, so100_gripper=None, clean_latent=None,
                jepa_bidir_serve=None, jepa_hide_serve=None, tts_n=None, tts_pick=None, tts_mirror=None, prefix_inpaint_steps=None)
SO100_ARMS = ("degrees", "percent", "old")
NO_DEGREES = ("the checkpoint does not say how many degrees a unit of a joint counted in -100 ... 100 was in its run (so100_degrees), "
              "and by another number the arm would move too far or not far enough")
SO100_DEGREES_BEFORE = np.degrees([1.91986, 1.74533, 1.69, 1.65806, 2.79253]) / 100      # v2_frames.SO100_DEGREES until 26 December: the SO-101 description's limits


def gripper_ends(text) -> tuple[float, float]:
    """--so100-gripper SHUT,OPEN as two numbers."""
    try:
        lo, hi = (float(x) for x in str(text).split(","))
    except ValueError:
        lo, hi = np.nan, np.nan
    if not (0 <= lo and lo + 5 <= hi <= 100):                 # also false for nan
        raise SystemExit(f"--so100-gripper {text}: two numbers, shut and open, such as 0,80: within 0 ... 100, the second at least 5 above the first")
    return lo, hi


def in_range(chunks, action_clip):
    """Normalised chunks [..., D] inside the range training showed: the arm's numbers in -action_clip ... action_clip, a gripper (the last
    slot of each arm) in 0 ... 1. action_inverse cuts what goes to the robot in the same way."""
    lo, hi = chunks.new_full(chunks.shape[-1:], -float(action_clip)), chunks.new_full(chunks.shape[-1:], float(action_clip))
    grippers = [g for g in (V.ACT_DIM - 1, 2 * V.ACT_DIM - 1) if g < chunks.shape[-1]]
    lo[grippers], hi[grippers] = 0.0, 1.0
    return torch.minimum(torch.maximum(chunks, lo), hi)


def scored_in_range(value, action_clip):
    """From here on the served value expert reads every chunk as the robot would execute it (in_range). A sampled chunk may lie outside, most
    of all with --cfg-scale above 1, and Q was never trained there. The chunks themselves stay as the flow made them."""
    return value.register_forward_pre_hook(lambda _, a: (a[0], in_range(a[1], action_clip), *a[2:]))


@contextmanager
def inpainted(vla, first):
    """The flow's Euler steps with the first len(first) steps of every chunk held on the straight path from their noise to `first`
    [k, D] (the model's units): x_t = (1 - t) first + t noise. Their velocity is (x_t - first) / t = noise - first, whatever the model says, so
    each step ends on the path again, and on `first` at t = 0. The other steps read them at the noise level that training would show."""
    plain, own = vla.action_velocity, "action_velocity" in vars(vla)                # the compiled flow stands there already

    def velocity(ctx, x, tau, b):
        v, k = plain(ctx, x, tau, b).float(), len(first)
        return torch.cat([(x[:, :k].float() - first) / tau[:, None, None], v[:, k:]], 1)
    vla.action_velocity = velocity
    try:
        yield
    finally:
        if own:
            vla.action_velocity = plain
        else:
            del vla.action_velocity


class RobotNorm:
    """A v2 store's normalisation for a robot other than the WidowX (--robot-store): state in, chunk
    out, through v2_frames.Normaliser with the store's statistics entry (as the v2 loader applies it),
    and the store's used slots and chunk horizon. calib: so100_calib.py's verdict file for a community
    SO-100 store (None: the loader's own choice, "off": none). A set it marks "flip" was trained with
    shoulder_lift (on a few sets elbow_flex too) turned over, so its state is turned over and its chunk turned back.
    relative, scale: arm targets relative to the state, and OPI_V2_SO100_SCALE as the run had it ("range": a checkpoint from
    before 26 December). scales: this source's scales of them in the checkpoint (V2Frames.rel_scale). degrees: for a set in
    -100 ... 100 without one there, what a unit was in the run (trained_degrees; None: it does not say). state_clip,
    action_clip: the checkpoint's --state-clip and --action-clip (None: the v2 loader's). action_scale: the checkpoint's
    OPI_V2_ACTION_SCALE."""
    new = False                            # new_arm: an arm the run never saw
    gripper = None                         # and its --so100-gripper

    def __init__(self, store, key=None, relative=False, calib=None, state_clip=None, action_clip=None, scale="range",
                 action_scale="range", scales=None, degrees=None):
        sys.path.insert(0, str(HERE.parent / "06-v2-data"))
        import v2_frames as VF
        store = Path(store)
        info = json.loads((store / "meta" / "info.json").read_text())
        self.stats_file = store / "meta" / "stats.json"
        stats = json.loads(self.stats_file.read_text())
        known = sorted(set(stats["keys"]) | set(stats.get("fallback", {})))
        if key is None:
            if len(stats["keys"]) != 1:
                raise SystemExit(f"{store}: --stats-key is needed, one of {len(known)}: {', '.join(known[:8])}"
                                 + (" ..." if len(known) > 8 else ""))
            key = next(iter(stats["keys"]))
        if key not in known:
            raise SystemExit(f"{store}: no statistics entry {key!r}")
        self.key, self.embodiment, self.source = key, info["embodiment"], stats["source"]
        self.action_stats = fast_record.stats_hash(stats, (scales or {}).get(stats["source"]))       # with the run's load-time scales, as the run's
        self.key_stats = fast_record.key_hashes(stats)[key]
        self.two_wrists = stats["source"] in VF.TWO_WRISTS
        self.robots, self.rate = self.recorded(store, key, info)
        self.n = VF.Normaliser(stats, key, self.turn_of(VF, store, stats["source"], key, calib),
                               VF.STATE_CLIP if state_clip is None else state_clip,
                               VF.ACTION_CLIP if action_clip is None else action_clip, action_scale)
        self.turn = self.n.turn            # with the source's own (ArmnetBench)
        self.community = VF.SOURCES[stats["source"]].kind == "community"
        self.calib = self.calib_file(store, calib) if self.community else ""
        mine = (scales or {}).get(stats["source"]) or {}
        mine = mine.get(key, mine.get(""))          # a set the run did not scale on its own: the pooled scale
        if relative and mine is not None:
            VF.use_scale(self.n, mine)
        elif relative and scale == "symmetric":
            raise SystemExit(f"{key}: the checkpoint trained on relative targets with scales made at load time, and has none for {stats['source']}")
        elif relative:                              # a store or set new to the run: one scale in degrees needs nothing of it but its units
            try:
                file = self.calib_file(store, calib)
                if scale != "range" and degrees is None and VF.so100_percent(file, stats["source"], key, stats):
                    raise SystemExit(f"{key}: {NO_DEGREES}")
                ends = VF.so100_relative_scales(scale, store, stats, [key], file, horizon=int(info["horizon"]), degrees=degrees)[key]
            except RuntimeError:
                raise SystemExit(f"{key}: the run scaled its targets in degrees, and only so100_calib.py's verdicts say whether this set counts in "
                                 "degrees (--so100-calib <file>); or serve the arm as a new one (--so100-arm)")
            if scale == "range":
                self.n.set_relative(*ends)
            else:
                VF.use_scale(self.n, ends[1])
        self.relative = bool(relative)
        self.dim_mask = np.array(info["dim_mask"], bool)
        self.horizon = int(info["horizon"])
        self.a_lo, self.a_hi = self.n.a_lo, self.n.a_hi

    @classmethod
    def new_arm(cls, units, arm, scale, state_clip=None, action_clip=None, action_scale="symmetric", store=None, degrees=None, gripper=None):
        """An SO-100/101 that the run never saw, without statistics of its own. units: how it counts its joints (SO100_ARMS).
        scale: the run's five degrees, the same on every arm, so the chunk needs nothing else. arm: the checkpoint's so100_arm
        (v2_frames.so100_arm), the typical range of the training arms of the same calibration, for the state and the
        gripper. shoulder_lift counts the other way under the present calibration, so it is turned over, as in training.
        degrees: for an arm in percent, what a unit was in the run (trained_degrees).
        store: a packed SO-100 store, only for the statistics of its picture latents. gripper: this arm's own (shut, open) in place of
        the typical gripper range, for the state and the target."""
        sys.path.insert(0, str(HERE.parent / "06-v2-data"))
        import v2_frames as VF
        from convert import DIM_MASK
        kind = "old" if units == "old" else "new"
        if units not in SO100_ARMS:
            raise SystemExit(f"--so100-arm {units}: use {', '.join(SO100_ARMS)}")
        if scale in (None, "", "symmetric", "range"):
            raise SystemExit("--so100-arm needs a checkpoint that trained on relative SO-100 targets with one scale in degrees; this one "
                             "needs the arm's own statistics (--robot-store and --stats-key)")
        if kind not in (arm or {}):
            raise SystemExit(f"--so100-arm {units}: the checkpoint has no typical range of an arm of that calibration (so100_arm)")
        if units == "percent" and degrees is None:
            raise SystemExit(f"--so100-arm percent: {NO_DEGREES}. An arm that counts in degrees can be served (--so100-arm degrees)")
        per = np.asarray(degrees, np.float64) if units == "percent" else np.ones(5)
        ends = lambda d, j: [*(np.array(arm[kind]["state"][j]) / per).tolist(), 0.0, float(gripper[j] if gripper else arm[kind][f"gripper_{d}"][j])]
        self = cls.__new__(cls)
        self.new, self.key, self.source, self.embodiment = True, f"new arm, {units}", "so100_v3", "so100"
        stats = dict(source=self.source, state_angles=[], gripper_state="minmax", gripper_action="minmax",
                     keys={self.key: dict({d: dict(p01=ends(d, 0), p99=ends(d, 1)) for d in ("state", "action")}, state_center=[0.0] * 7)})
        self.n = VF.Normaliser(stats, self.key, (1,) if kind == "new" else (), VF.STATE_CLIP if state_clip is None else state_clip,
                               VF.ACTION_CLIP if action_clip is None else action_clip, action_scale)
        VF.use_scale(self.n, np.array([float(x) for x in scale.split(",")]) / per)
        self.stats_file = Path(store) / "meta" / "stats.json" if store else None
        self.stats_sha = hashlib.sha256(json.dumps([units, arm[kind], *([list(gripper)] if gripper else [])], sort_keys=True).encode()).hexdigest()
        self.action_stats = self.key_stats = None
        self.two_wrists, self.robots, self.rate, self.horizon = False, [], 5.0, VF.CHUNK
        self.turn, self.community, self.calib, self.relative = self.n.turn, False, "", True
        self.gripper = gripper
        self.dim_mask = np.array(DIM_MASK["so100"], bool)
        self.a_lo, self.a_hi = self.n.a_lo, self.n.a_hi
        return self

    @staticmethod
    def calib_file(store, calib) -> str:
        """The verdict file: calib as given, or where the loader finds it; "" for none."""
        from load_options import OFF, LoadOptions
        if calib is None:
            return LoadOptions.from_env().resolved(Path(store).resolve().parent).calib
        return "" if calib.lower() in OFF else calib

    @staticmethod
    def recorded(store, key, info):
        """(the robots of the entry's episodes, the store's grid rate for them in rows per second: 5, or 3 for Fractal). A
        copy of the store's meta folder without episodes.parquet has no robots, and its info.json gives the rate."""
        import pyarrow.parquet as pq
        f = store / "meta" / "episodes.parquet"
        if not f.exists():
            return [], float(np.median([r / s for r, s in zip(info.get("source_fps", [5.0]), info.get("steps", [1]))]))
        t = pq.read_table(f)
        rows = t.select([c for c in ("robot", "stats_key", "fps", "step") if c in t.column_names]).to_pylist()
        rows = [r for r in rows if r.get("stats_key") == key] or rows
        return sorted({r.get("robot") or "" for r in rows}), float(np.median([r["fps"] / r["step"] for r in rows]))

    def tags(self, split):
        """The prompt tags training gave this entry's episodes (sources.tag_of)."""
        from sources import tag_of
        return sorted({tag_of(self.source, r, split=split) for r in self.robots or ('so100', 'so101')})

    @staticmethod
    def turn_of(VF, store, source, key, calib):
        """The slots the loader turned over on this set. A missing verdict file stops the server: the
        robot's shoulder could move the wrong way."""
        if VF.SOURCES[source].kind != "community":
            return ()
        calib = RobotNorm.calib_file(store, calib)
        if not calib:
            print(f"WARNING {source}: no calibration check (off); right only for a run trained without it", flush=True)
            return ()
        if not Path(calib).exists():
            raise SystemExit(f"{source}: no calibration check at {calib}, so whether {key} was trained with shoulder_lift "
                             "turned over is unknown. Give the run's so100_calib.json (--so100-calib), or off if it "
                             "trained without one")
        from so100_calib import outdated
        if outdated(calib):
            print(f"WARNING {source}: {calib} is from before 26 December: right only for a run that trained with it", flush=True)
        turns, verdicts = VF.community_turns(source, calib)
        if verdicts.get(key, "none") not in ("keep", "flip"):
            print(f"WARNING {key}: the calibration check says {verdicts.get(key, 'nothing')} of this set; served as recorded. "
                  "Check the direction of shoulder_lift before moving the arm", flush=True)
        return turns.get(key, ())

    def state7(self, s):
        return self.n.state(np.asarray(s, np.float32))

    def action_inverse(self, a, state=None):
        return self.n.action_inverse(a, state)


def so100_mismatch(norm: RobotNorm, record: dict | None) -> str | None:
    """Why a community set would not be served the way the checkpoint's run took it (shoulder_lift, elbow_flex or the gripper the
    other way round), or None. record: the run's so100_record (v2_frames.V2Mix), None in a checkpoint from before 26 December.
    Only warns when the file differs elsewhere, or when there is nothing to compare."""
    if not norm.community:
        return None
    from so100_calib import digest, outdated
    from sources import gripper_low_open, reason_gripper_wrong
    if record is None:
        old = "the checkpoint does not say how its run took the SO-100 sets (made before 26 December)"
        if reason_gripper_wrong(norm.key):
            return f"{old}; until then the loader turned the gripper of {norm.key} over, and it no longer does"
        if norm.calib and not outdated(norm.calib):
            return (f"{old}, and {norm.calib} is by the rule of 26 December, which turns other sets over. Give the verdict file the run "
                    "trained with (--so100-calib), or off if it trained without one")
        print(f"WARNING {old}: the calibration is not compared", flush=True)
        return None
    if not record["sources"]:
        print("WARNING the run trained on no community SO-100 set", flush=True)
        return None
    say = lambda slots: "+".join({1: "shoulder_lift", 2: "elbow_flex"}.get(k, str(k)) for k in slots) + " turned over" if slots else "every joint as recorded"
    was = list(record["turned"].get(norm.key, ()))
    if was != norm.turn:
        return (f"the run trained {norm.key} with {say(was)}; {norm.calib or 'no calibration file (off)'} gives {say(norm.turn)}. Give the "
                "run's so100_calib.json (--so100-calib)")
    if (norm.key.split("/")[-2:][0] in record["gripper_low_open"]) != gripper_low_open(norm.key):
        return f"the run took the gripper of {norm.key} the other way round (sources.GRIPPER_LOW_OPEN_OWNERS was {record['gripper_low_open']})"
    now = digest(norm.calib) if norm.calib else None
    if now != record["calib"]:
        print(f"WARNING another so100_calib.json than the run's ({record['calib']}, now {now}); it takes {norm.key} the same way", flush=True)
    return None


def trained_so100(a: dict) -> dict:
    """{so100_relative, so100_scale} as the checkpoint's run had them, so100_scale as text ("58,98.2,...", "symmetric"; a checkpoint from
    before 26 December: "range" or nothing). Empty for a run that does not say. They are written twice, by
    train.settle_so100 and in the FAST settings: two answers stop the server."""
    out = {k: v for k, v in (a.get("fast_settings") or {}).items() if k in ("so100_relative", "so100_scale")}
    if a.get("so100_relative") is None:
        return out
    how = a.get("so100_scale")
    mine = dict(so100_relative=bool(a["so100_relative"]), so100_scale=how if how is None or isinstance(how, str) else ",".join(f"{float(x):g}" for x in how))
    for k, v in out.items():
        if v != mine[k]:
            raise SystemExit(f"this checkpoint contradicts itself: {k} is {mine[k]}, its FAST settings say {v}")
    return mine


def trained_degrees(a: dict) -> list | None:
    """Degrees per unit of an SO-100 joint counted in -100 ... 100, as the checkpoint's run had them (so100_degrees). A checkpoint from
    before the run wrote its SO-100 settings down (so100_relative, 26 December) had the older numbers; None: it does not say."""
    return a.get("so100_degrees") if "so100_relative" in a else SO100_DEGREES_BEFORE.tolist()


def so100_asked(relative: bool, scale: str | None) -> str | None:
    """Why OPI_V2_SO100_RELATIVE or OPI_V2_SO100_SCALE, set here, asks for other SO-100 targets than the checkpoint's run had
    (somebody expects another model), or None."""
    from load_options import _on, so100_scale
    rel, how = (os.environ.get(k, "").strip() for k in ("OPI_V2_SO100_RELATIVE", "OPI_V2_SO100_SCALE"))
    if rel and _on("OPI_V2_SO100_RELATIVE") != relative:
        return f"OPI_V2_SO100_RELATIVE={rel}, but this checkpoint trained on {'relative' if relative else 'absolute'} SO-100 targets"
    if how:
        try:
            asked = so100_scale(how)
        except ValueError:
            asked = how
        if not relative or asked != scale:
            return f"OPI_V2_SO100_SCALE={how}, but this checkpoint trained with {scale if relative else 'absolute targets'}"
    return None


def trained_scale(a: dict, v2: bool) -> str:
    """How the checkpoint's run scaled the arm's movements (OPI_V2_ACTION_SCALE); its chunks are only right on the same scale.
    A checkpoint from before the setting (26 December) trained on p01 ... p99. For a v2 one, the variable set to another
    value here stops the server: somebody expects another model."""
    how = a.get("action_scale")
    if how is None:
        how = "range"
        print("note: this checkpoint does not say how its actions are scaled (it is from before 26 December), so it is served as they "
              "were then: by p01 ... p99 (range)", flush=True)
    asked = os.environ.get("OPI_V2_ACTION_SCALE", "").strip().lower()
    if v2 and asked and asked != how:
        raise SystemExit(f"OPI_V2_ACTION_SCALE={asked}, but this checkpoint trained with {how}. The server takes the checkpoint's: "
                         "unset the variable, or give the other checkpoint")
    return how


def load_model(args):
    """(model, info) from a checkpoint, or a random stage-2b model for a smoke test."""
    if args.random:
        if getattr(args, "ema", False):
            raise SystemExit("--ema needs a checkpoint")
        v2 = None
        if getattr(args, "v2", False):
            import v2 as W
            v2 = W.settings_from_args(RANDOM_V2)
        vla = V.build(args.random, "2b", weights="random", tiny=args.tiny, seed=0, projector=getattr(args, "projector", None),
                      v2=v2)
        return vla, dict(lm=args.random, stage="2b", step=0, ckpt="random weights", tiny=args.tiny, run_id=None,
                         weights="random", state_clip=RANDOM_V2["state_clip"] if v2 is not None else 1.0,
                         action_clip=RANDOM_V2["action_clip"] if v2 is not None else 1.0,
                         action_scale=RANDOM_V2["action_scale"] if v2 is not None else "range")
    ck = V.read_checkpoint(args.ckpt)
    a = ck["args"]
    if a["stage"] != "2b":
        raise SystemExit(f"{args.ckpt} is a stage-{a['stage']} checkpoint, which has no action expert")
    ema = V.ema_weights(ck, args.ckpt) if getattr(args, "ema", False) else None      # refuses before the model is built
    if a.get("wrist"):
        import v2 as W
        if W.wrist_layout_problem(a):
            raise SystemExit(f"{args.ckpt}: {W.wrist_layout_problem(a)}; serve it with the code that trained it")
    # Built as gate.load_checkpoint_model does: its projector, and the video parts of a stage-3 run or
    # the v2 parts of a run-v2 checkpoint (not used here, but the weights load strictly); kept on the
    # CPU until the precision is chosen.
    vla = V.build_from_args(a, stage="2b")
    filled = V.load_weights(vla, ck["model"])       # an older checkpoint lacks the ViT head's instruction parts
    which = "raw"
    if ema is not None:
        V.apply_ema(vla, ema[0], filled)
        which = f"EMA ({ema[1].get('decay', '?')})"
    elif V.has_eval_ema(ck):
        print("the checkpoint also holds EMA weights; serving the raw ones (--ema serves the EMA)", flush=True)
    p = Path(args.ckpt).resolve()
    run = p.parent.parent if p.parent.name in ("ckpt", "weights") else p.parent
    return vla, dict(lm=a["lm"], stage="2b", step=int(ck["step"]), ckpt=p.name, tiny=a["tiny"], run_id=run.name,
                     video=bool(a.get("video")), weights=which, so100_record=a.get("so100_record"),
                     state_clip=float(a.get("state_clip") or 1.0),        # a checkpoint without the setting clipped at 1
                     action_clip=float(a.get("action_clip") or 1.0),      # the same
                     action_scale=trained_scale(a, getattr(vla, "v2", None) is not None), so100_scales=a.get("so100_scales"),
                     so100_arm=a.get("so100_arm"), so100_degrees=trained_degrees(a), **trained_so100(a),
                     tags=(a.get("fast_settings") or {}).get("tags"),     # the robot tags' OPI_V2_TAGS; None: not a v2-mix run
                     trained=a.get("fast_settings"), fast_files=a.get("fast_files"), key_stats=a.get("key_stats"), quality_start=a.get("quality_start"), fail_policy=a.get("fail_policy"),
                     latent={k: a.get(k) for k in ("video_encoder", "latent_stats", "latent_stats_used", "video_augment")},
                     **(dict(jepa_bidir=float(a["jepa_bidir"])) if a.get("jepa_future") and a.get("jepa_bidir") else {}),
                     **(dict(so100_finetune=a["so100_finetune"]) if a.get("so100_finetune") else {}),      # adapted by tools/so100_kit/finetune.py
                     **(dict(offline_recap=float(a["offline_recap_frac"])) if a.get("offline_recap_frac") else {}))


class Policy:
    def __init__(self, args):
        t0 = time.time()
        self.device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
            "cpu" if args.device == "auto" else args.device)
        prec = args.precision
        if prec == "auto":
            prec = ("bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16") if self.device == "cuda" else "fp32"
        self.precision, self.flow_steps = prec, args.flow_steps
        vla, self.info = load_model(args)
        if prec == "fp16":
            vla.half()     # 11 GB cards: the float32 weights do not fit
        self.vla = vla.to(self.device).eval()
        self.amp = (torch.autocast(device_type=self.device.split(":")[0], enabled=False) if prec == "fp32" else
                    torch.autocast(device_type=self.device.split(":")[0],
                                   dtype=torch.bfloat16 if prec == "bf16" else torch.float16))
        self.p = make_prompter(self.info["lm"], self.vla.n_image)
        self.so100_scales, self.so100_arm = (self.info.pop(k, None) for k in ("so100_scales", "so100_arm"))          # long: not for /info
        allow = bool(getattr(args, "allow_mismatch", False))
        if getattr(args, "robot_store", None) or getattr(args, "so100_arm", None):      # another robot's v2 store, or a new SO-100 (setup_v2 checks it is a v2 checkpoint)
            self.norm = self.robot_norm(getattr(args, "robot_store", None), getattr(args, "stats_key", None), getattr(args, "so100_arm", None),
                                        getattr(args, "so100_relative", None), getattr(args, "so100_calib", None), allow, getattr(args, "so100_gripper", None))
            stats_file = self.norm.stats_file
        else:
            if getattr(args, "so100_gripper", None) is not None:
                raise SystemExit("--so100-gripper needs --so100-arm")
            if any(getattr(args, k, None) for k in ("stats_key", "so100_relative", "so100_calib")):
                raise SystemExit("--stats-key, --so100-relative and --so100-calib need --robot-store")
            stats_file = Path(args.stats) if args.stats else Paths(args.data_root).store_meta / "stats.json"
            if not stats_file.exists():
                raise SystemExit(f"no {stats_file}: the policy needs the training statistics (--stats or --data-root)")
            self.norm = Normaliser(json.loads(stats_file.read_text()), self.info["state_clip"], self.info["action_clip"], self.info["action_scale"])
        self.info.update(params=sum(p.numel() for p in self.vla.parameters()), precision=prec,
                         flow_steps=self.flow_steps,
                         stats_sha256=self.norm.stats_sha if getattr(self.norm, "new", False) else hashlib.sha256(stats_file.read_bytes()).hexdigest(),
                         device=card_label(self.device), torch=torch.__version__,
                         load_seconds=round(time.time() - t0, 1))
        self.crop = args.center_crop
        self.info["center_crop"] = self.crop
        self.calls = self.nonfinite_calls = 0
        self.last_ms = {}              # /health: the last call's milliseconds
        self.tts = None                # --tts-n above 1: test_time.Chooser
        self.setup_v2(args)
        self.setup_fast(args)

    def setup_fast(self, args):
        """--skip-unused-value, --compile-flow and --profile-latency (fast_serve.py)."""
        self.skip_value = bool(getattr(args, "skip_unused_value", 0)) and self.v2 is not None and self.v2.value is not None
        self.flow = self.latency = self.made = None        # made: with the compiled flow, the last call's normalised chunks
        if self.skip_value:
            self.info["skip_unused_value"] = self.best_of == 1
            if self.best_of > 1:
                print(f"note: --skip-unused-value does nothing with --best-of {self.best_of}: the value expert picks the chunk", flush=True)
        if getattr(args, "compile_flow", 0):
            self.flow = FS.CompiledFlow(self.vla, self.device)
            self.info["compile_flow"] = self.warm_flow()
        if getattr(args, "profile_latency", 0):
            self.latency = FS.Latency(self.vla, self.device)

    def warm_flow(self) -> dict:
        """Compiles the flow and checks it on made-up calls, so the first real call finds it ready. The first call has every picture this
        server can get; the others leave out the wrist or the past, with a short and a long instruction and other states."""
        v2, written, rng = self.v2 is not None, 0, np.random.default_rng(0)
        if v2 and self.reasoning != "off":           # text makes the prefix longer; writing some here would only take time
            written = self.W.MAX_NEW + self.W.CAPS["memory"]
        n = getattr(self.norm, "n", self.norm)
        some = lambda: np.append(n.s_lo + rng.random(len(n.s_lo)) * (n.s_hi - n.s_lo), [rng.random()] * (len(n.s_lo) == 6)).astype(np.float32)      # Bridge's has no gripper in it
        long = "Pick up the small red cube next to the blue bowl and " + "then " * 6 + "put it down on the green plate."
        made = [made_up_call(self, rng, 4, wrist=True, state=some()), made_up_call(self, rng, 0, state=some(), text="Stop."),
                made_up_call(self, rng, 2, wrist=True, state=some(), text=long), made_up_call(self, rng, 4, state=some(), text=long)]

        def ask(call):
            out = call()                             # with several chunks a call the best may change by rounding: compare them all
            return self.made.float().cpu().numpy(), out["chunk_raw"] if not v2 or self.draws == 1 else None
        asked = getattr(self, "reasoning", None)
        try:
            if v2:
                self.reasoning = "off"
            return self.flow.warm_up([lambda c=c: ask(c) for c in made], self.draws if v2 else 1, written, self.precision,
                                     self.in_fp32 if self.precision == "bf16" else None)
        finally:
            if v2:
                self.reasoning = asked
            self.calls = self.nonfinite_calls = 0

    @contextlib.contextmanager
    def in_fp32(self):
        """The policy without autocast (its weights are float32, but for --precision fp16)."""
        kept, self.amp = self.amp, torch.autocast(device_type=self.device.split(":")[0], enabled=False)
        try:
            yield
        finally:
            self.amp = kept

    def flowed(self, ask, chunks):
        """ask(), and once more with the plain flow if --compile-flow made numbers that are not finite. chunks(out): its chunks."""
        if self.flow is None:
            return ask()
        out = self.flow.sure(ask, chunks)
        self.made = chunks(out)
        return out

    def told_info(self) -> dict:
        """/info as it is now. q_clamp: Q reads the chunks clamped to the training range (scored_in_range), so its scores compare with those of a server that says so too."""
        return dict(self.info, q_clamp=True, **({} if self.flow is None else dict(compile_flow=self.flow.report())),
                    calls=self.calls, nonfinite_calls=self.nonfinite_calls)

    def no_value(self):
        """Around act_plan: hides a value expert that would only score the one chunk there is."""
        return FS.without_value(self.v2) if (self.skip_value and self.best_of == 1) or self.tts is not None else contextlib.nullcontext()

    def called(self, t0) -> np.float32:
        """The end of a call: its seconds, and its milliseconds for /health."""
        took = time.time() - t0
        ms = dict(total_ms=round(1000 * took, 1))
        if self.latency is not None:
            ms.update(self.latency.stages(1000 * took))
        self.last_ms = ms              # whole at once: /health reads it from another thread
        if self.latency is not None:
            print(f"call {self.calls}: " + " | ".join(f"{k.removesuffix('_ms')} {v:.0f}" for k, v in self.last_ms.items()) + " ms", flush=True)
        if self.flow is not None:
            self.flow.forget()
        return np.float32(took)

    def robot_norm(self, store=None, key=None, arm=None, asked=None, calib=None, allow=False, gripper=None) -> RobotNorm:
        """The RobotNorm of a robot under this checkpoint: its clips, its action scale and, for the SO-100 family, its own relative targets
        and their scale. store and key: a packed store and its statistics entry; arm: a new SO-100/101 instead
        (RobotNorm.new_arm), gripper: its --so100-gripper. asked: --so100-relative. A setting that is not the run's stops the server, or with allow
        only warns; the chunk is scaled back by the checkpoint's numbers either way. suite_server.py calls this too."""
        i, trained = self.info, self.info.get("so100_relative")       # trained None: the run does not say
        if trained is None and self.so100_scales is not None:
            trained = bool(self.so100_scales)
        if asked and trained is False:
            raise SystemExit("--so100-relative: this checkpoint trained on absolute SO-100 targets")
        if gripper is not None and not arm:
            raise SystemExit("--so100-gripper needs --so100-arm: a recorded set has a gripper range of its own")
        clips = dict(state_clip=i["state_clip"], action_clip=i["action_clip"], action_scale=i["action_scale"])
        if arm:
            if key or asked or calib:
                raise SystemExit("--so100-arm is an arm the run never saw: no --stats-key, --so100-relative or --so100-calib")
            norm, so100 = RobotNorm.new_arm(arm, self.so100_arm, i.get("so100_scale") if trained else None, store=store,
                                            degrees=i.get("so100_degrees"), gripper=gripper_ends(gripper) if gripper is not None else None, **clips), True
        else:
            so100 = json.loads((Path(store) / "meta" / "info.json").read_text())["embodiment"] == "so100"
            norm = RobotNorm(store, key, relative=bool(asked or (trained and so100)), calib=calib, scale=i.get("so100_scale") or "range",
                             scales=self.so100_scales, degrees=i.get("so100_degrees"), **clips)
        wrong = [so100_mismatch(norm, i["so100_record"]) if "so100_record" in i else None,      # random weights: no run
                 so100_asked(trained, i.get("so100_scale")) if so100 and trained is not None else None]
        for w in filter(None, wrong):
            if not allow:
                raise SystemExit(f"{w} (--allow-mismatch serves it anyway, with a warning)")
            print(f"WARNING {w}", flush=True)
        return norm

    def setup_v2(self, args):
        """The run-v2 settings (None for a v1 checkpoint, which refuses the v2 flags)."""
        self.v2 = getattr(self.vla, "v2", None)
        given = {k: getattr(args, k, None) for k in V2_FLAGS if getattr(args, k, None) is not None}
        if self.v2 is None:
            if given:
                raise SystemExit(f"{sorted(given)} need a run-v2 checkpoint; this one is v1 (served as before)")
            return
        import v2 as W
        self.W = W
        self.s = dict(self.v2.s)
        self.quality = float(given.get("quality", 0.0)) if self.v2.quality is not None else None
        self.reasoning = given.get("reasoning", "off")
        if self.reasoning != "off" and not self.s.get("reasoning"):
            raise SystemExit("--reasoning needs a checkpoint trained with reasoning")
        self.best_of = int(given.get("best_of", 1))
        self.pick = given.get("best_of_pick", "mean")
        if self.best_of > 1 and self.v2.value is None:
            raise SystemExit("--best-of needs a checkpoint with a value expert")
        self.cfg = float(given.get("cfg_scale", 1.0))
        self.D = int(self.s.get("act_dim", V.ACT_DIM))
        self.p = make_prompter(self.info["lm"], self.vla.n_image)
        self.episodes = {}
        self.wrist = bool(self.s.get("wrist"))
        self.robot = given.get("robot", "widowx")
        if self.robot != "widowx" and not isinstance(self.norm, RobotNorm):
            raise SystemExit(f"--robot {self.robot} needs --robot-store (a new SO-100: --so100-arm): the WidowX's Bridge statistics would scale it wrongly")
        rn = self.norm if isinstance(self.norm, RobotNorm) else None
        self.two_wrists = rn is not None and rn.two_wrists       # the store says how many wrist cameras its robot has
        self.rate = rn.rate if rn is not None else 5.0
        wrong = self.mismatches(rn, "robot" in given)
        if wrong and not getattr(args, "allow_mismatch", False):
            raise SystemExit("not what the checkpoint was trained with:\n  " + "\n  ".join(wrong) + "\n(--allow-mismatch serves it anyway)")
        for w in wrong:
            print(f"WARNING not what the checkpoint was trained with: {w}", flush=True)
        self.dim_mask = rn.dim_mask if rn is not None else np.ones(V.ACT_DIM, bool)
        self.horizon = rn.horizon if rn is not None else V.CHUNK
        self.info["v2"] = dict(history=int(self.s.get("history", 0)), past_seconds=list(W.PAST_SECONDS), fps=self.rate,
                               quality=self.quality, reasoning=self.reasoning, best_of=self.best_of, best_of_pick=self.pick,
                               cfg_scale=self.cfg, act_dim=self.D, embodiment=self.robot, wrist=self.wrist,
                               stats_key=rn.key if rn is not None else None, horizon=self.horizon,
                               dim_mask=self.dim_mask.tolist(), relative=bool(rn is not None and rn.relative),
                               arm_scale=np.round(rn.n.rel_m, 4).tolist() if rn is not None and rn.n.rel_m is not None else None,      # the store's units
                               turned_slots=list(rn.turn) if rn is not None else [])
        if rn is not None and rn.gripper:
            self.info["v2"]["gripper_range"] = list(rn.gripper)

        self.setup_latent(args, given.get("clean_latent", "auto"))
        self.setup_two_way(bool(given.get("jepa_bidir_serve")), getattr(args, "allow_mismatch", False))
        if given.get("jepa_hide_serve"):
            if self.vla.jepa is None:
                raise SystemExit("--jepa-hide-serve 1 needs a checkpoint trained with --jepa-future 1")
            import test_time as TT
            TT.hide_rows(self.vla)
            self.info["v2"]["jepa_hide_serve"] = 1
        self.setup_tts(int(given.get("tts_n", 1)), given.get("tts_pick"), rn)
        self.setup_mirror(given.get("tts_mirror"))
        if self.v2.value is not None:
            scored_in_range(self.v2.value, self.info["action_clip"])
        self.keep = int(given.get("prefix_inpaint_steps", 0))
        if not 0 <= self.keep < self.horizon:
            raise SystemExit(f"--prefix-inpaint-steps {self.keep}: 0 (off) to {self.horizon - 1}, as a chunk has {self.horizon} steps here")
        if self.keep:
            self.info["v2"]["prefix_inpaint_steps"] = self.keep

    def setup_tts(self, n, how, rn):
        """--tts-n and --tts-pick (test_time.py): N chunks a call and one of them picked without a value expert."""
        if n < 1:
            raise SystemExit(f"--tts-n {n}: 1 (off) or more")
        if n == 1:
            if how:
                raise SystemExit("--tts-pick needs --tts-n above 1")
            return
        how = how or "medoid"
        if self.best_of > 1:
            raise SystemExit("--tts-n and --best-of both choose the chunk: give one of them")
        if how == "jepa" and (self.vla.jepa is None or not self.info.get("jepa_bidir")):
            raise SystemExit("--tts-pick jepa needs a checkpoint trained with --jepa-bidir above 0: the rows of this one never read an action")
        if how == "jepa" and self.cfg != 1:
            raise SystemExit("--tts-pick jepa does not work with --cfg-scale: the flow then has two contexts, with and without the instruction")
        if how == "coherent" and rn is not None and rn.relative:
            raise SystemExit("--tts-pick coherent compares chunks of two calls, and this robot's targets count from each call's own state")
        import test_time as TT
        slots = [i for i, on in enumerate(self.dim_mask) if on]
        self.tts = TT.Chooser(self.vla, n, how, slots, [i for i in slots if i % V.ACT_DIM == V.ACT_DIM - 1], self.horizon)
        self.info["v2"].update(tts_n=n, tts_pick=how)

    def setup_mirror(self, on):
        """--tts-mirror 1 (test_time.py): an SO-100/101 call is answered for its mirror image too. Nothing for another robot."""
        self.mirror = bool(on) and self.robot in ("so100", "so101")
        if on is not None:                 # /info is as before without the flag
            self.info["v2"]["tts_mirror"] = self.mirror
        if on and not self.mirror:
            print(f"note: --tts-mirror does nothing for {self.robot}: only an SO-100/101 has a mirror image here", flush=True)
        if not self.mirror:
            return
        if self.best_of > 1:
            raise SystemExit("--tts-mirror averages two chunks, and --best-of sends the one that the value expert scored: give one of them")
        if self.reasoning != "off":
            raise SystemExit("--tts-mirror needs --reasoning off: training mirrors no sample with written reasoning, which names places in the picture")
        if self.tts is not None and self.tts.how == "coherent":
            raise SystemExit("--tts-mirror does not work with --tts-pick coherent, which follows one plan an episode")

    def with_mirror(self, out, raw, noise, first, episode, step) -> tuple[dict, bool]:
        """(drawn()'s answer with the mirrored call's chunk averaged in, whether it was). The mirrored call has the same settings and noises of its own,
        keyed on the plain ones. A text that --so100-mirror leaves alone, or a mirrored chunk with broken numbers: the plain answer."""
        import test_time as TT
        other = TT.mirrored(raw)
        if other is None:
            return out, False
        key = hashlib.sha256(b"mirror" + noise.cpu().numpy().tobytes()).hexdigest()[:15]
        noise = torch.randn(noise.shape, generator=torch.Generator().manual_seed(int(key, 16))).to(self.device)
        hold = inpainted(self.vla, TT.turned_back(first)) if first is not None else contextlib.nullcontext()
        if self.latency is not None:
            self.latency.flowed = False          # the language model starts again: its time is not the value expert's
        try:
            with FS.without_value(self.v2), hold:
                x = TT.turned_back(self.drawn(other, noise, episode, step)["actions"])
        except TT.NothingWhole:
            return out, False
        if not torch.isfinite(x).all():
            self.nonfinite_calls += 1
            return out, False
        return dict(out, actions=TT.halved(out["actions"], x, [V.ACT_DIM - 1])), True

    @property
    def draws(self) -> int:
        """The chunks of one call."""
        return self.tts.n if self.tts is not None else self.best_of

    def drawn(self, raw, noise, episode, step) -> dict:
        """v2.act_plan's answer; with --tts-n above 1 the chunk is test_time's choice among its chunks."""
        ask = lambda: self.W.act_plan(self.vla, self.p, raw, self.s, mode=self.reasoning, q=self.quality, noise=noise, steps=self.flow_steps,
                                      cfg=self.cfg, pick=self.pick)
        if self.tts is None:
            return self.flowed(ask, lambda out: out["chunks"])
        import test_time as TT
        with TT.watched(self.vla) as seen:
            out = self.flowed(ask, lambda out: out["chunks"])
        try:
            x, best, scores = self.tts.pick(out["chunks"], seen, episode, step)
        except TT.NothingWhole:            # the client gets an error and no chunk; /health counts it
            self.nonfinite_calls += 1
            raise
        return dict(out, actions=x, best=best, scores=scores)

    def first_steps(self, prev_tail, state_in):
        """[k, D] the first steps of the new chunk in the model's units, from what the last one still had (--prefix-inpaint-steps); None without.
        Targets relative to the state are counted anew from this call's state."""
        if prev_tail is None:
            return None
        if not self.keep:
            raise ValueError("prev_tail needs a server started with --prefix-inpaint-steps above 0")
        tail, dm = np.asarray(prev_tail, np.float32), self.dim_mask
        if tail.ndim != 2 or tail.shape[1] != len(dm) or not np.isfinite(tail).all():
            raise ValueError(f"prev_tail must be n x {len(dm)} finite numbers in chunk_raw's units, got {tail.shape}")
        tail = tail[:self.keep]
        if not len(tail):
            return None
        a = self.norm.n.action(tail, state_in) if isinstance(self.norm, RobotNorm) else self.norm.action(tail)
        first = torch.zeros(len(a), self.D)
        first[:, :len(dm)] = torch.from_numpy(np.asarray(a, np.float32) * dm)
        return in_range(first, self.info["action_clip"]).to(self.device)

    def setup_two_way(self, on, allow):
        """--jepa-bidir-serve 1: at every Euler step the rows that predict the future read the actions as they are then, as in the --jepa-bidir samples
        of training. Without it they read none, as in training's other samples."""
        share = self.info.get("jepa_bidir", 0.0)
        if on and self.vla.jepa is None:
            raise SystemExit("--jepa-bidir-serve 1 needs a checkpoint trained with --jepa-future 1")
        wrong = ("--jepa-bidir-serve 1: this checkpoint's rows never read an action in training (--jepa-bidir 0)" if on and not share else
                 "without --jepa-bidir-serve 1: this checkpoint's rows read the actions in every training sample (--jepa-bidir 1)" if share >= 1 and not on else None)
        if wrong and on and not allow:
            raise SystemExit(f"{wrong} (--allow-mismatch serves it anyway)")
        if wrong:
            print(f"WARNING {wrong}", flush=True)
        self.vla.jepa_two_way = on
        if on:
            self.info["v2"]["jepa_bidir_serve"] = 1

    def mismatches(self, rn, named) -> list[str]:
        """What this server was asked to serve that the run did not train (a checkpoint from before a record passes its
        check). How the run took a SO-100 set is checked before this, where its store is opened. A robot whose store the run did
        not have only gets a warning. rn: the --robot-store's RobotNorm, or None
        for the WidowX; named: --robot was given."""
        out, was = [], self.info.get("trained") or {}
        start = self.info.get("quality_start")
        if self.info.get("offline_recap"):          # train.py --offline-recap-frac: its labels, whatever quality_start says (frontier.py)
            if self.quality not in (-1.0, 0.0, 1.0):
                out.append(f"--quality {self.quality:g}: this run trained the quality token at 1 (the quick demonstrations), -1 (the others) and 0 (no label) only")
        elif self.quality and start is not None and self.info["step"] <= start and self.info.get("fail_policy") != "low_q":
            out.append(f"--quality {self.quality:g}: the quality token stayed at 0 up to step {start:,}, and this is step {self.info['step']:,}")
        tags = rn.tags(was.get("tags") == "split") if rn is not None else []
        if rn is not None and self.robot not in tags and (was.get("tags") or not named):      # a WidowX store (soar) needs no --robot
            out.append((f"--robot {self.robot}" if named else f"--robot-store {rn.source} without --robot: the prompt would say {self.robot}")
                       + f": training said {' or '.join(tags)} for {rn.source}")
        stats = was.get("stats") or {}
        name = rn.source if rn is not None else "bridge"
        keys = (self.info.get("key_stats") or {}).get(name)
        if rn is not None and rn.new:                 # no statistics of its own: nothing to compare
            print(f"{rn.key}: chunks scaled by the run's {self.info.get('so100_scale')} degrees; its state and gripper by the training arms' typical range"
                  + (f", but the gripper by this arm's own {rn.gripper[0]:g} to {rn.gripper[1]:g}" if rn.gripper else ""), flush=True)
        elif rn is not None and keys:                   # by entry: the store may have gained sets since
            if rn.key not in keys:
                print(f"WARNING the run had no set {rn.key} of {name}: its scaling is new to the checkpoint", flush=True)
            elif keys[rn.key] != rn.key_stats:
                out.append(f"the action statistics of {rn.key} ({name}) are not the ones the run used")
        elif name in stats and stats[name] != (rn.action_stats if rn is not None else fast_record.bridge_hash(self.norm)):
            out.append(f"the action statistics of {name} are not the ones the run used")
        elif stats and name not in stats:
            print(f"WARNING {name} is not a policy source of this run: its robot, scaling and tag are new to the checkpoint", flush=True)
        return out

    def setup_latent(self, args, mode):
        """The clean current-frame latent the actions of an --action-latent checkpoint read (V2.md,
        section 5g): the frozen encoder the run trained with, on the current picture alone. No future
        frame and no video denoising. mode "auto" follows training (on if the checkpoint has the route);
        "skip" hides the latent, as in training's samples without one, for a machine without the VAE."""
        self.latent, self.latent_stats = False, None
        route = self.vla.video is not None and self.vla.video.action_latent
        if route and mode == "auto" and (self.info.get("so100_finetune") or {}).get("clean_latent") == "skip":
            print("finetune.py adapted this checkpoint without the clean latent: served without it", flush=True)
            mode = "skip"
        self.vla.skip_clean_latent = route and mode == "skip"
        if self.vla.jepa is not None:        # its rows run beside the actions, as in training: no V-JEPA 2 and no Wan encoder here
            self.info["v2"]["jepa_future"] = self.vla.jepa.tokens
        self.info["v2"]["clean_latent"] = "none" if not route else ("skipped" if mode == "skip" else "read")
        if not self.vla.clean_route():
            return
        import video_encoder as VE
        tr = self.info.get("latent") or {}
        kind = tr.get("video_encoder") or "auto"
        kind = kind if kind != "auto" else ("tiny" if self.info["tiny"] else "wan")
        try:
            enc = VE.VideoEncoder(kind, self.device, paths=Paths(args.data_root))
        except (ImportError, SystemExit) as e:
            raise SystemExit(f"this checkpoint's actions read the current frame's Wan latent, and its encoder is not "
                             f"here ({e}). Fetch it (stages/00-set-the-table/data/p8_latents.py --fetch), or serve "
                             "without the latent (--clean-latent skip; only samples without a latent trained that way)")
        if isinstance(self.norm, RobotNorm) and tr.get("latent_stats") == "per_source":
            # this robot's latents were normalised with its store's own statistics in training
            if not args.robot_store:
                raise SystemExit("the run normalised each source's picture latents with the source's own statistics: give the store of the SO-100 "
                                 f"sets it trained on (--robot-store <so100_v3>; only its meta/{VE.STATS_FILE} is read), or --clean-latent skip")
            f = Path(args.robot_store) / "meta" / VE.STATS_FILE
            st = VE.read_stats(f)
            if st is None:
                raise SystemExit(f"no {f}: the run normalised this robot's latents with it (source_latent_stats.py)")
            want = (tr.get("latent_stats_used") or {}).get(Path(args.robot_store).resolve().name)
            if want is not None and want != VE.stats_hash(st["mean"], st["std"]):
                raise SystemExit(f"{f} is not the file the checkpoint was trained with")
            self.latent_stats = np.stack([st["mean"], st["std"]]).astype(np.float32)
        self.vla.latent_encoder, self.latent = enc, True

    def noises(self, noise):
        """[N, chunk, D]: the client's noise (7 numbers a step, or the robot's 14) in the first numbers of the first chunk; the
        others and the other N - 1 noises from a generator keyed on the client's noise, so a run
        is repeatable and N = 1 is the client's noise alone."""
        if noise.shape not in ((V.CHUNK, V.ACT_DIM), (V.CHUNK, len(self.dim_mask))):
            raise ValueError(f"noise must be {V.CHUNK} x {V.ACT_DIM}" + (f" or {V.CHUNK} x {len(self.dim_mask)}" if len(self.dim_mask) != V.ACT_DIM else "")
                             + f", got {noise.shape}")
        g = torch.Generator().manual_seed(int(hashlib.sha256(np.ascontiguousarray(noise, np.float32).tobytes())
                                              .hexdigest()[:15], 16))
        x = torch.randn(self.draws, V.CHUNK, self.D, generator=g)
        x[0, :, :noise.shape[1]] = torch.from_numpy(np.asarray(noise, np.float32))
        return x

    def raw_v2(self, image, state_raw, instruction, past_images, past_valid, wrist_image=None, wrist_left_image=None,
               wrist_right_image=None) -> tuple[dict, np.ndarray, dict]:
        """(the raw sample of v2.act_plan for one call, the state as it came, the wrist views)."""
        W = self.W
        if past_images.shape != (W.N_PAST, V.IMAGE_SIDE, V.IMAGE_SIDE, 3) or past_images.dtype != np.uint8:
            raise ValueError(f"past_images must be {W.N_PAST} x {V.IMAGE_SIDE} x {V.IMAGE_SIDE} x 3 uint8, got "
                             f"{past_images.shape} {past_images.dtype}")
        wrist = W.served_wrist(dict(wrist_image=wrist_image, wrist_left_image=wrist_left_image, wrist_right_image=wrist_right_image),
                               self.wrist, V.IMAGE_SIDE, two=self.two_wrists)
        whole = image
        if self.crop < 1:            # the external view only: a wrist view is never cropped (nor in training)
            image = center_crop(image, self.crop)
            past_images = np.stack([center_crop(f, self.crop) for f in past_images])
        dm = self.dim_mask           # 7 slots, or 14 for a two-arm robot (the store's info.json)
        state_in = np.asarray(state_raw, np.float32).reshape(len(dm))
        state = self.norm.state7(state_in)
        raw = dict(image=image, past_images=past_images, past_valid=np.asarray(past_valid, bool).reshape(W.N_PAST),
                   past_seconds=np.array(W.PAST_SECONDS, np.float32), instruction=normalise_instruction(instruction),
                   embodiment=self.robot, state=state, state_dim_mask=dm.copy(),
                   actions=np.zeros((V.CHUNK, len(dm)), np.float32),
                   action_mask=np.arange(V.CHUNK) < self.horizon,       # a shorter horizon hidden, as in training
                   action_dim_mask=dm.copy(), codes=None, reason=None, value=None, fps=self.rate)
        raw.update(wrist)
        if self.latent:
            # the current frame, no target: the picture the policy sees, or for a run without --video-augment the
            # whole frame, as that run encoded the stored one
            same = bool((self.info.get("latent") or {}).get("video_augment"))
            raw.update(video_frames=(image if same else whole)[None], has_video=False)
            if self.latent_stats is not None:
                raw["video_stats"] = self.latent_stats
        return raw, state_in, wrist

    def chunk_v2(self, norm_chunk, state_in):
        """A run-v2 chunk in the robot's units."""
        return (self.norm.action_inverse(norm_chunk, state_in) if isinstance(self.norm, RobotNorm)
                else self.norm.action_inverse(norm_chunk))

    @torch.no_grad()
    def chunks_v2(self, raws, noise) -> np.ndarray:
        """[N, chunk, slots]: act_v2's normalised chunks for N samples of raw_v2 in one batch, for the plain policy (no written
        reasoning, one chunk a sample, no guidance); noise [N, chunk, D] (noises()). For many simulators or recorded frames at once."""
        W, vla = self.W, self.vla
        b = W.collate([W.v2_example(self.p, dict(W._act_raw(r, self.D, vla), reason=None), self.s, None, mode="none") for r in raws])
        q = torch.full((len(raws),), float(self.quality or 0.0)) if self.v2.quality is not None else None
        with self.amp:
            b = W.clean_ready(vla, to_device(b, self.device))
            emb = W.lm_inputs(vla, b, W.image_tokens(vla, b, False)[1], q)
            _, kv = vla.lm(emb, b["attn"], b["pos"], capture=True)
            ctx = vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
            x = self.flowed(lambda: V.mask_dims(V.S1.sample_actions(V._Velocity(vla, b), ctx, noise.to(self.device), steps=self.flow_steps), b), lambda x: x)
        return x[..., :len(self.dim_mask)].float().cpu().numpy()

    @torch.no_grad()
    def act_v2(self, image, state_raw, instruction, noise, past_images, past_valid, episode="", step=0,
               wrist_image=None, wrist_left_image=None, wrist_right_image=None, prev_tail=None) -> dict:
        W, t0 = self.W, time.time()
        if self.latency is not None:
            self.latency.start()
        raw, state_in, wrist = self.raw_v2(image, state_raw, instruction, past_images, past_valid, wrist_image, wrist_left_image,
                                           wrist_right_image)
        dm, state = self.dim_mask, raw["state"]
        first = self.first_steps(prev_tail, state_in)
        rs, role = None, None
        if self.reasoning == "on":
            # one episode at a time: the last one's state goes. A new instruction halfway starts afresh too: the memory, the
            # plan and the subtask were for the old one
            if int(step) == 0 or episode not in self.episodes or self.told != raw["instruction"]:
                self.episodes, self.told = {episode: W.Reasoner(self.rate)}, raw["instruction"]
            rs = self.episodes[episode]
            raw["reason"] = rs.reason(int(step))
            role = raw["reason"]["role"]
        with self.amp, self.no_value(), inpainted(self.vla, first) if first is not None else contextlib.nullcontext():
            out = self.drawn(raw, x0 := self.noises(noise).to(self.device), episode, int(step))
        if self.mirror:
            with self.amp:
                out, twice = self.with_mirror(out, raw, x0, first, episode, int(step))
        if rs is not None:
            rs.update(int(step), role, out["text"])
        norm_chunk = out["actions"][:, :len(dm)].float().cpu().numpy()
        bad = int((~np.isfinite(norm_chunk)).sum())
        if bad:
            norm_chunk = np.nan_to_num(norm_chunk, nan=0.0, posinf=1.0, neginf=-1.0)
            self.nonfinite_calls += 1
        self.calls += 1
        scores = out["scores"]
        return dict(chunk_norm=norm_chunk, chunk_raw=self.chunk_v2(norm_chunk, state_in), state_norm=state, wrist=np.bool_(bool(wrist)),
                    seconds=self.called(t0), nonfinite=np.int32(bad), text=np.array(out["text"]),
                    role=np.array(role or ""), best=np.int32(out["best"]),
                    scores=(scores.cpu().numpy().astype(np.float32) if scores is not None else np.zeros(0, np.float32)),
                    value=np.float32(out["value"] if out["value"] is not None else np.nan),
                    cut=np.bool_(W.cut_text(out["text"])),      # the text ran into the token cap before its last tag
                    **(dict(mirrored=np.bool_(twice)) if self.mirror else {}),
                    **(dict(inpainted=np.int32(0 if first is None else len(first))) if self.keep else {}))

    @torch.no_grad()
    def act(self, image: np.ndarray, state_raw: np.ndarray, instruction: str, noise: np.ndarray) -> dict:
        if image.shape != (V.IMAGE_SIDE, V.IMAGE_SIDE, 3) or image.dtype != np.uint8:
            raise ValueError(f"image must be {V.IMAGE_SIDE} x {V.IMAGE_SIDE} x 3 uint8, got {image.shape} {image.dtype}")
        if noise.shape != (V.CHUNK, V.ACT_DIM):
            raise ValueError(f"noise must be {V.CHUNK} x {V.ACT_DIM}, got {noise.shape}")
        t0 = time.time()
        if self.latency is not None:
            self.latency.start()
        if self.crop < 1:
            image = center_crop(image, self.crop)
        state = self.norm.state7(np.asarray(state_raw, np.float32).reshape(V.STATE_DIM))
        ex = robot_example(self.p, normalise_instruction(instruction), None)
        ex.update(image=image, state=state, actions=np.zeros((V.CHUNK, V.ACT_DIM), np.float32),
                  action_mask=np.ones(V.CHUNK, bool), index=0, pad_id=self.p.pad_id)
        b = to_device(collate([ex]), self.device)
        x0 = torch.from_numpy(np.asarray(noise, np.float32))[None].to(self.device)
        with self.amp:
            chunk = self.flowed(lambda: self.vla.sample_actions(b, x0, steps=self.flow_steps), lambda x: x)
        norm_chunk = chunk[0].float().cpu().numpy()
        bad = int((~np.isfinite(norm_chunk)).sum())
        if bad:   # an overflow (float16): send the middle of the range rather than NaN, and count it
            norm_chunk = np.nan_to_num(norm_chunk, nan=0.0, posinf=1.0, neginf=-1.0)
            self.nonfinite_calls += 1
        self.calls += 1
        return dict(chunk_norm=norm_chunk, chunk_raw=self.norm.action_inverse(norm_chunk), state_norm=state,
                    seconds=self.called(t0), nonfinite=np.int32(bad))


def center_crop(frame: np.ndarray, area: float) -> np.ndarray:
    """The middle `area` share of the frame, resized back (bicubic, as batches.ImageAug resizes its
    random crops). For a model trained with random crops, if the evaluation should match."""
    from PIL import Image
    H, W = frame.shape[:2]
    h, w = round(H * area ** 0.5), round(W * area ** 0.5)
    top, left = (H - h) // 2, (W - w) // 2
    return np.asarray(Image.fromarray(frame).crop((left, top, left + w, top + h)).resize((W, H), Image.Resampling.BICUBIC))


def card_label(device: str) -> str:
    if device.startswith("cuda") and torch.cuda.is_available():
        return f"{round(torch.cuda.get_device_properties(0).total_memory / 2**30)} GB card"
    return device


def npz_bytes(d: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **d)
    return buf.getvalue()


class Server(ThreadingHTTPServer):
    """Every connection has a thread of its own, so none can hold up another. The model's calls run one after the other, all on the
    thread that serve_forever() was called from: the main one, which also warmed the model up (CUDA graphs belong to a thread)."""

    def __init__(self, *a):
        super().__init__(*a)
        self.jobs = queue.SimpleQueue()
        self.episode = threading.Lock()       # with written reasoning: held by the connection whose episode the policy remembers

    def model(self, call):
        """call() on the model's thread; its result or its error here."""
        job = dict(call=call, done=threading.Event())
        self.jobs.put(job)
        job["done"].wait()
        try:
            if "error" in job:
                raise job["error"]
            return job["out"]
        finally:
            del job                    # an error that is held by what it points at would keep the call's tensors until the garbage collector comes

    def serve_forever(self, poll_interval=0.5):
        threading.Thread(target=super().serve_forever, args=(poll_interval,), daemon=True).start()
        while (job := self.jobs.get()) is not None:
            try:
                job["out"] = job["call"]()
            except Exception as e:  # noqa: BLE001 - the connection's thread reports it
                job["error"] = e
            job["done"].set()
            del job                    # the same: not until the next call

    def shutdown(self):
        super().shutdown()
        self.jobs.put(None)


HTTPServer = Server       # tools/sim_practice/server.py puts its own in this place: it batches the calls that wait at the same moment


def make_handler(policy: Policy):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"      # keep the connection open between calls
        timeout = 10                       # seconds for a connection's first request; one that sent it may wait as long as it likes
        mine = False                       # this connection holds server.episode

        def parse_request(self):
            self.connection.settimeout(None)
            return super().parse_request()

        def model(self, call):
            """call() when the model is free. With written reasoning the policy remembers one episode, so another client waits until
            this connection closes."""
            if not isinstance(self.server, Server):
                return call()
            if getattr(policy, "reasoning", "off") == "on" and not self.mine:
                self.mine = self.server.episode.acquire()
            return self.server.model(call)

        def finish(self):
            try:
                super().finish()
            finally:
                if self.mine:
                    self.server.episode.release()

        def _send(self, code, body: bytes, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if self.path == "/health":           # a monitor does not keep its connection
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/info":
                self._send(200, json.dumps(policy.told_info()).encode(), "application/json")
            elif self.path == "/health":
                self._send(200, json.dumps(dict(ok=True, calls=policy.calls, nonfinite_calls=policy.nonfinite_calls,
                                                latency=policy.last_ms)).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/act":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                z = np.load(io.BytesIO(self.rfile.read(n)), allow_pickle=False)
                if policy.v2 is not None:
                    if "past_images" not in z:
                        raise ValueError("a run-v2 checkpoint needs past_images and past_valid (sim_client.py sends "
                                         "them when /info has v2)")
                    a = (z["image"], z["state"], str(z["instruction"]), z["noise"], z["past_images"], z["past_valid"],
                         str(z["episode"]) if "episode" in z else "", int(z["step"]) if "step" in z else 0)
                    k = {k: z[k] for k in (*policy.W.WRIST_VIEWS, "prev_tail") if k in z}
                    out = self.model(lambda: policy.act_v2(*a, **k))
                else:
                    a = (z["image"], z["state"], str(z["instruction"]), z["noise"])
                    out = self.model(lambda: policy.act(*a))
                self._send(200, npz_bytes(out), "application/octet-stream")
            except Exception as e:  # noqa: BLE001 - report to the client, keep serving
                self._send(500, f"{type(e).__name__}: {e}".encode(), "text/plain")
                raise

        def log_message(self, fmt, *a):   # one line per request is too much at 5 calls a second
            pass

    return Handler


def made_up_call(policy: Policy, rng, k=0, wrist=False, state=None, text="Put the carrot on the plate."):
    """The kth call of self_test() as a function without arguments: made-up pictures and, unless given, a middle state. wrist: with
    every wrist view the checkpoint takes."""
    pic = lambda *n: rng.integers(0, 256, (*n, V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8)
    img, given, state = pic(), state, np.array([0.30, 0.02, 0.07, 0.05, -0.10, 0.20, 1.0], np.float32)
    noise = rng.standard_normal((V.CHUNK, len(policy.dim_mask) if policy.v2 is not None else V.ACT_DIM)).astype(np.float32)
    if policy.v2 is None:
        return lambda: policy.act(img, state if given is None else given, text, noise)
    past = pic(5)
    views = (("wrist_left_image", "wrist_right_image") if policy.two_wrists else ("wrist_image",)) if policy.wrist and wrist else ()
    views = {v: pic() for v in views}
    st = state if not isinstance(policy.norm, RobotNorm) else (policy.norm.n.s_lo + policy.norm.n.s_hi) / 2
    st = st if given is None else given
    return lambda: policy.act_v2(img, st, text, noise, past, np.arange(5) >= 4 - k, "self-test", 4 * k, **views)


def self_test(policy: Policy, n=5):
    """A few calls on a made-up frame and state, timed."""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8)
    state = np.array([0.30, 0.02, 0.07, 0.05, -0.10, 0.20, 1.0], np.float32)
    width = len(policy.dim_mask) if policy.v2 is not None else V.ACT_DIM       # 14 for a two-arm robot
    times = []
    for k in range(n):
        nz = rng.standard_normal((V.CHUNK, width)).astype(np.float32)
        if policy.v2 is not None:
            past = rng.integers(0, 256, (5, V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8)
            views = (("wrist_left_image", "wrist_right_image") if policy.two_wrists else ("wrist_image",)) if policy.wrist and k % 2 else ()
            wrist = {v: rng.integers(0, 256, (V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8) for v in views}
            st = state if not isinstance(policy.norm, RobotNorm) else (policy.norm.n.s_lo + policy.norm.n.s_hi) / 2
            out = policy.act_v2(img, st, "Put the carrot on the plate.", nz, past, np.arange(5) >= 4 - k,
                                "self-test", 4 * k, **wrist)
        else:
            out = policy.act(img, state, "Put the carrot on the plate.", nz)
        times.append(float(out["seconds"]))
    raw = out["chunk_raw"]
    assert raw.shape == (V.CHUNK, width) and np.isfinite(raw).all(), raw
    if not getattr(policy.norm, "relative", False):     # relative targets add the state to the arm slots
        n = getattr(policy.norm, "n", policy.norm)
        k = [i for i in range(width) if i % V.ACT_DIM != V.ACT_DIM - 1 and i not in getattr(n, "rel_slots", ())]      # not the grippers
        lo, hi = n.a_lo[k], n.a_hi[k]
        more = (n.action_clip - 1) / 2 * (hi - lo) + 1e-5      # with --action-clip 2 a chunk may pass p01 and p99 by half the range
        assert np.all(raw[:, k] >= lo - more) and np.all(raw[:, k] <= hi + more), raw
    print(f"self-test: {n} calls, first {times[0] * 1000:.0f} ms, then median {np.median(times[1:]) * 1000:.0f} ms; "
          f"chunk range {out['chunk_norm'].min():.3f} ... {out['chunk_norm'].max():.3f}", flush=True)
    return times


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="a stage-2b (or stage-3) final.pt, ckpt/latest.pt or weights/step<N>.pt")
    g.add_argument("--random", choices=list(V.LMS), help="random weights of this LM's stage-2b model (a smoke test)")
    ap.add_argument("--tiny", action="store_true", help="with --random: the small laptop config")
    ap.add_argument("--v2", action="store_true", help="with --random: the run-v2 parts (history, reasoning, value, quality)")
    ap.add_argument("--ema", action="store_true", help="evaluate the EMA weights that train.py --eval-ema keeps, not the raw ones")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data-root", default=None, help="for datasets/bridge_jpeg/meta/stats.json (default $OPI_DATA)")
    ap.add_argument("--stats", default=None, help="the stats.json to use instead")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--center-crop", type=float, default=1.0,
                    help="share of the frame's area to keep around the middle, resized back (default 1: the whole frame)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--skip-unused-value", type=int, choices=[0, 1], default=0,
                    help="1: with one chunk a call, leave out the value expert, which only fills the answer's value and scores (the same chunk)")
    ap.add_argument("--compile-flow", type=int, choices=[0, 1], default=0,
                    help="1: torch.compile the action expert's step at the start (the plain flow serves if that fails)")
    ap.add_argument("--profile-latency", type=int, choices=[0, 1], default=0, help="1: print where each call's time goes (and in /health)")
    ap.add_argument("--self-test", action="store_true", help="time a few calls on a made-up frame and exit")
    g2 = ap.add_argument_group("run v2 (a run-v2 checkpoint only; a v1 one refuses them)")
    g2.add_argument("--quality", type=float, default=None, help="the quality token q (default 0 = BC; above 0 only for a run that passed --quality-start or had --offline-recap-frac, which 1 is for)")
    g2.add_argument("--reasoning", default=None, choices=["off", "subtask", "on"], help="written reasoning (default off)")
    g2.add_argument("--best-of", type=int, default=None, help="value-guided Best-of-N: N chunks, the best by Q (default 1)")
    g2.add_argument("--best-of-pick", default=None, choices=["mean", "q25"], help="rank by E[Q] (default) or its 25th percentile")
    g2.add_argument("--cfg-scale", type=float, default=None, help="language classifier-free guidance (default 1 = off)")
    g2.add_argument("--robot", default=None, help="the robot tag of the prompt (default widowx; another needs --robot-store)")
    g2.add_argument("--robot-store", default=None, help="a packed v2 store of that robot: its statistics, slots and horizon")
    g2.add_argument("--stats-key", default=None, help="the store's statistics entry (per set for SO-100)")
    g2.add_argument("--so100-relative", action="store_true", default=None,
                    help="arm targets relative to the state (as OPI_V2_SO100_RELATIVE trained; not needed for a checkpoint that says so)")
    g2.add_argument("--so100-calib", default=None,
                    help="so100_calib.py's verdict file of the run, or off (default: as the loader finds it)")
    g2.add_argument("--so100-arm", default=None, choices=SO100_ARMS,
                    help="an SO-100/101 the run never saw, without statistics of its own: how it counts its joints (LeRobot's present "
                         "calibration in degrees or in percent of the range, or the old one)")
    g2.add_argument("--so100-gripper", default=None, metavar="SHUT,OPEN",
                    help="with --so100-arm: this arm's own gripper range in 0 ... 100 after the client's --joint-signs and --joint-offsets, such as 0,80 (default: the typical arm's, which ends at about 44)")
    g2.add_argument("--allow-mismatch", action="store_true",
                    help="serve although the robot tag, the statistics, --quality, OPI_V2_SO100_RELATIVE and _SCALE or how the run took this "
                         "SO-100 set are not what it trained with (a warning instead of a refusal)")
    g2.add_argument("--clean-latent", default=None, choices=["auto", "skip"],
                    help="the current frame's Wan latent as an input of the actions: auto (default) as the checkpoint "
                         "was trained; skip = serve without it (no VAE needed)")
    g2.add_argument("--jepa-bidir-serve", type=int, choices=[0, 1], default=None,
                    help="1: the rows that predict the future also read the actions at every flow step (a checkpoint trained with --jepa-bidir above 0; "
                         "default 0: they read none)")
    g2.add_argument("--jepa-hide-serve", type=int, choices=[0, 1], default=None,
                    help="1: the actions do not read the rows that predict the future, as in 15%% of the training samples (default 0)")
    g2.add_argument("--tts-n", type=int, default=None, help="test-time scaling without a value expert (test_time.py): N chunks a call, one picked (default 1 = off)")
    g2.add_argument("--tts-pick", default=None, choices=["medoid", "cluster", "coherent", "jepa", "mean"],
                    help="with --tts-n: the draw nearest to the others (default), the mean of the tightest half, the draw nearest to the last chunk's plan, or "
                         "the draw whose predicted future is nearest to the one predicted without an action (--jepa-bidir checkpoints), or the mean of all")
    g2.add_argument("--tts-mirror", type=int, choices=[0, 1], default=None,
                    help="1: an SO-100/101 call is answered for its mirror image too, and the two chunks are averaged (twice the time a call); not where the "
                         "instruction names a side or a chess square, as --so100-mirror in training (default 0)")
    g2.add_argument("--prefix-inpaint-steps", type=int, default=None, metavar="K",
                    help="the first K steps of a chunk are the ones the last chunk still had, where the call sends them (prev_tail), and the flow fits the "
                         "others to them (default 0 = off)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))
    policy = Policy(args)
    i = policy.info
    print(f"== policy server | {i['ckpt']} step {i['step']} ({i['weights']} weights) | {i['lm']} | {i['params'] / 1e9:.2f}B parameters | "
          f"{i['device']} {i['precision']} | {i['flow_steps']} flow steps | loaded in {i['load_seconds']} s", flush=True)
    if i.get("fast_files"):        # the flow makes the actions, so the server needs no tokenizer: this names the run's
        print(f"trained with the FAST tokenizer files {fast_record.digest(i['fast_files'])} (tokenizers.json {i['fast_files'].get('tokenizers.json')}; all in /info)",
              flush=True)
    if policy.v2 is not None:
        v = i["v2"]
        if i.get("offline_recap"):
            print(f"trained with --offline-recap-frac {i['offline_recap']:g}: --quality 1 asks for the quick demonstrations' way, 0 (the default) for all of them; "
                  f"now {v['quality']:g}", flush=True)
        print(f"== run v2 | {v['history']} past frames at {v['past_seconds']} s | q {v['quality']} | reasoning {v['reasoning']} | "
              f"best of {v['best_of']} ({v['best_of_pick']}) | action scale {i['action_scale']} | cfg {v['cfg_scale']} | robot {v['embodiment']}"
              + (f" ({v['stats_key']}, horizon {v['horizon']}, turned slots {v['turned_slots']}"
                 + (f", relative targets, 1 is {v['arm_scale']}" if v["arm_scale"] else "") + ")" if v["stats_key"] else "")
              + f" | wrist camera {'accepted' if v['wrist'] else 'no'} | clean latent {v['clean_latent']}"
              + (" | future rows read the actions" if v.get("jepa_bidir_serve") else "")
              + (" | actions do not read the future rows" if v.get("jepa_hide_serve") else "")
              + (f" | {v['tts_n']} chunks a call, picked by {v['tts_pick']}" if v.get("tts_n") else "")
              + (" | averaged with the mirrored call" if v.get("tts_mirror") else "")
              + (f" | the first {v['prefix_inpaint_steps']} steps from the last chunk where the call sends it" if v.get("prefix_inpaint_steps") else ""), flush=True)
    times = self_test(policy)          # also the warm-up
    policy.info["warm_call_ms"] = round(float(np.median(times[1:])) * 1000, 1)
    policy.calls, policy.nonfinite_calls, policy.last_ms = 0, 0, {}
    if policy.flow is not None:
        policy.flow.compiled_steps = policy.flow.plain_steps = 0
    if args.self_test:
        return
    if policy.device.startswith("cuda"):
        print(f"memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak on the card", flush=True)
    srv = HTTPServer((args.host, args.port), make_handler(policy))
    print(f"serving on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
