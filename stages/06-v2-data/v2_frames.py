"""The v2 robot loader: packed sources (pack_v2.py), the v2 sample format, and the robot mix.

Three layers, no PyTorch needed here:
  V2Frames   one packed source as a flat list of grid rows, like v1's BridgeFrames (__len__ and
             __getitem__; RobotSamples in stages/02-base-vla/batches.py can read it, since every
             sample also has image, state, actions, action_mask and instruction)
  V2Source   the same rows in the sample format of stages/02-base-vla/V2.md, section 2: __len__,
             get(i, draw) and partner(i)
  V2Mix      several sources, Bridge included (through the model side's BridgeV2Source), as one
             weighted pool for v2.PairedNumbered
and source() / source_cooldown(), the functions train.py calls with --v2-data v2_frames:source (train.py
moves from the main mix to its cool-down by itself, V2Mix.cooldown).

One V2Source sample, for grid row r of an episode with n rows (a grid row is one model step:
0.2 s, or 0.333 s for Fractal; convert.py):
  image             uint8 [256, 256, 3]     main camera at row r
  past_images       uint8 [5, 256, 256, 3]  the same camera 5, 4, 3, 2, 1 s earlier in real time,
                                            oldest first; a copy of the first frame where invalid
  past_valid        bool [5]                False before the episode start (or before the start of a
                                            chained predecessor, if `prev` links one)
  past_seconds      float32 [5]             5, 4, 3, 2, 1
  instruction       str                     DROID has up to 3 phrasings; the draw number picks one. Fractal
                                            and BC-Z: a paraphrase in 30% of training draws (PARAPHRASES)
  embodiment        str                     widowx, google_robot, franka, so100, so101 (with
                                            OPI_V2_TAGS=split one per source: sources.SPLIT_TAGS)
  state             float32 [7]             normalised with this source's own statistics (per set
                                            for the community data): p01 ... p99 to -1 ... 1, the arm
                                            clipped at +-5 (train.py --state-clip); zeros under state dropout
  state_dim_mask    bool [7]                which slots the robot uses (SO-100: not slot 5); all
                                            False under state dropout (OPI_V2_STATE_DROPOUT)
  actions           float32 [8, 7]          rows r ... r + 7, normalised (OPI_V2_ACTION_SCALE: a movement
                                            slot around 0, an absolute one p01 ... p99); past the episode's end no motion:
                                            zero arm deltas (the last target where actions are absolute)
                                            and the last gripper command; past the source's horizon
                                            (Fractal: 5) but inside the episode the last valid action;
                                            SO-100 arm slots: target minus the state of row r, in degrees
                                            over load_options.SO100_SCALE (OPI_V2_SO100_RELATIVE, _SCALE)
  action_mask       bool [8]                the valid steps: False past the episode's end and past
                                            the horizon (Fractal's steps 6-8); the flow and ViT
                                            losses already skip those steps
  action_dim_mask   bool [7]                a two-arm robot (YAM) has 14 numbers here, in state, actions and
                                            prev_action: the left arm in 0-6, the right in 7-13
  codes             None                    FAST codes come later from a tokenizer refit on the mix
  prev_action       float32 [7]             row r - 1's action, normalised (row 0: its own)
  reason            None                    on a plain source; set by a ReasonView of the source's
                                            labelled rows (reason_v2.py), drawn by REASON_MIX, and, in a store
                                            whose info.json says "step_texts": true, by the step that a person
                                            wrote for row r: dict(role="task", subtask, subtask_only True) (robot_step)
  value             dict                    episode, frame (= r), ep_len (= n), success (True for
                                            demonstrations, False for droid_fail and soar_fail), bc
                                            (False for value-only sources), key ("<tag>/<family>":
                                            droid_fail ranks with droid), domain ("real", "sim" or "<x>_paired"), task (the
                                            instruction), t_ref (typical successful length in seconds
                                            of the same source and task), fps, time
  fps               float                   the grid rate the rows and actions are spaced at: 5.0, or
                                            3.0 for Fractal (V2.md's value expert works in seconds)
  time              float                   r / fps, seconds since the episode start
  future_frames     int [F]                 rows of the video targets, future_seconds later
                                            (clamped to the last row)
  future_valid      bool [F]                False for a target past the episode's end
  future_seconds    float32 [F]             0.8, 1.6 (OPI_V2_VIDEO_SECONDS)
  future_images     uint8 [F, 256, 256, 3]  only with OPI_V2_FUTURE_IMAGES: the target frames
  has_wrist         bool                    only with V2Source(wrist=True) (train.py --wrist 1): whether
                                            this row has a usable wrist view in the store's sidecar
                                            (wrist/shard-XXXX.parquet and .tar; offset -1 or size 0:
                                            none; a near-blank frame, wrist_std < WRIST_BLANK_STD: none)
  wrist_image       uint8 [256, 256, 3]     a one-wrist store's view, colour jitter only (its own draw),
                                            when has_wrist; absent otherwise
  wrist_left_image, wrist_right_image       a two-arm store's views (sources.TWO_WRISTS; wrist_left/ and
                    uint8 [256, 256, 3]     wrist_right/, wrist_pair.py), each with a colour draw of its
                                            own; a camera without a usable frame is absent, and has_wrist
                                            says whether either is there
  video_frames, has_video, video_valid      in a run with video (a latent cache is passed) and
                    uint8 [1 + F, 256, 256, 3], bool, bool [F]
                                            video "frames" (train.py --video-all 1, the v2 recipe):
                                            the current frame and the target frames, augmented as `image`,
                                            which the model side encodes with the Wan VAE on the GPU
                                            (stages/02-base-vla/video_encoder.py); has_video True
                                            (False with OPI_V2_VIDEO_PAST_END=drop when a target is
                                            past the end); video_valid = future_valid
  latents, has_video, video_valid           video "zeros" (the earlier behaviour, --video-all 0):
                                            zeros and False (latents exist for Bridge only)
  text_emb, has_text  float32 [768], bool   only with V2Source(text=...) (train.py --vit-head-text): the cached
                                            SigLIP 2 embedding of the instruction as shown (this phrasing or
                                            paraphrase), from the store's meta/text_siglip2_base.npy; zeros and
                                            False without an instruction or under --vit-text-dropout
  source, episode, frame, index             bookkeeping
Tracked human hands (role human_pose: human1m_real, human1m_studio, egodex; hand_pose.py) have 14 slots like a two-arm
robot, with AgiBot's axes. state is both wrists in the levelled head frame of row r (cm; roll, pitch, yaw in degrees),
actions are the wrists at rows r + 1 ... r + 8 in that same frame, relative to the state. The grippers (6, 13) are
always masked, and a hand that is lost anywhere in the chunk is masked alone, with a robot tag that says which hands
are there (sources.HAND_TAGS). A row is sampled when a hand is there for the whole chunk, the chunk and the video
targets lie inside the clip, and the hands move. value is None. reason is None or dict(role="task", subtask, subtask_only
True) (human_text).
Human video without poses (role video_only: epic_kitchens, holoassist; human_video.py) keeps the format and trains the video loss
only: state, actions and prev_action are zeros, every mask of them False, codes and value None, reason
None; its targets are 0.6 and 1.2 s ahead (sources.HUMAN_SECONDS) and always inside the clip. No filter
list, idle rule, statistics, FAST refit or FrameSkip touches it; clips whose text is known to be wrong
(sources.HUMAN_BAD_TEXT) are left out. It needs --pad-mask 1 and --video-all 1.
The load-time options (load_options.py; the quality filters are on by default) change some of these
without a repack.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import functools
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "00-set-the-table" / "data"))
sys.path.append(str(HERE.parent / "02-base-vla"))       # last: only for fast_record and wrong_text
from convert import MEASURED_TURNS, short_turns, turn_angle  # noqa: E402
from episode_faults import Faults, weak_label  # noqa: E402
import fast_record  # noqa: E402
import wrong_text  # noqa: E402
import hand_pose as H  # noqa: E402
from convert import CONVERTER, GRIPPER_ACTION, GRIPPER_STATE, RELATIVE, ROTATIONS, _rotvec, absolute_target, relative_target, rpy_to_matrix, wrap  # noqa: E402
import store_manifest  # noqa: E402
import wrist_pair as WP  # noqa: E402
from fd_lru import lru_open  # noqa: E402
from loader import centred  # noqa: E402
from load_options import NO_RANGE, LoadOptions  # noqa: E402
from sources import (ACTION_CLIP, CHUNK, EMBODIMENTS, HAND_TAGS, HUMAN_BAD_TEXT, HUMAN_POSE, MANIFEST_LAST, ON_REQUEST, PAST_SECONDS, SOURCES, STATE_CLIP, TWO_WRISTS, arm_slots, gripper_low_open, reason_gripper_wrong,  # noqa: E402
                     SIM_SOURCES, SO100_IN_DEGREES, gripper_slots, label_dropped, label_mode, manifest_rows, requested, set_camera, tag_of, value_only)

VIDEO_ONLY = "video_only"        # sources.Source.role of human video
VALUE_N = 4                      # the TD partner on the 5 Hz grid: 4 rows later (td_frames for any rate)
VALUE_STEP_S = 0.8               # the TD step (stages/02-base-vla/v2.VALUE_STEP_S)
FUTURE_SECONDS = (1, 2)
LATENT_SHAPE = (3, 16, 32, 32)
LATENT_STATS_FILE = "latent_stats.json"    # a source's own Wan latent statistics (V2Source latent_stats)
# The robot mix (24 Dec, the user's decision, for the ~3,900 h stack): shares of ALL robot draws, by group. No arm
# is the main one: the WidowX the simulator tests gets no more than its share. A source that is not here gives
# its share to its own group first, and only a group with nothing here gives its share to the other groups
# (regroup), so a missing YAM store does not feed Bridge. Every name is here whether or not this checkout has its
# store. Human video is 15% (24 Dec, with Human-1M: 2 points from the value pool, 3 from the robots, each source by the
# same factor). epic_kitchens and holoassist have the role video_only (human_segments.py: video targets, no actions,
# no value); human1m_real, human1m_studio and egodex have the role human_pose (hand_pose.py: video, and both wrists'
# poses as actions). roboarena_paired and robocolosseum_* hold wins and failures in pairs,
# each set its own balance domain. build_mix warns loudly about each one that is missing.
# bridge_ivy (bridge_ivy.py): Bridge's teleoperated train episodes without an instruction, with one written by
# Ivy (GPT 6.1 Sol). TO REVIEW: OpenAI's terms on training with its models' output. To switch it off, give its
# share back to bridge here, or name a mix without it in $OPI_V2_MIX.
# The value pool (stage 5; docs/pilots/2026-12-21-real-failures.md) trains V and Q only (train.py --fail-policy none), SOAR (used
# with approval, never redistributed) the value expert only; $OPI_V2_FAILURES=off leaves the pool out. At 0:
# droid_fail, whose instructions alone give its failures away (README.md, D2; its 1.85% went to the next three on 25 Dec),
# roboarena_fail, which roboarena_paired replaces, and sim_practice, left out on merit: the real paired failure
# sets now cover the value expert, and simulator pictures are a different domain.
# Trimmed on 25 Dec for 750,000 steps of 256 (V2.md, section 5f): no demonstration source above about 10 passes over its
# rows, no value-only one above about 12 (since 26 Dec the one-outcome rule leaves out whole tasks, so roboarena_paired comes
# round about 16 times and robocolosseum_yam about 14: kept, trimmed only if the pilot overfits them), the large two-arm sets above 1.3. One group-level move, the rest inside groups:
# WidowX 9.62 -> 6.46 (its 1.27M rows would have come round 15 times), Bimanual 19.23 -> 22.39.
# taco_play is out since 26 December: the main picture runs about a row late and not by the same amount everywhere, half of its clips
# repeat rows of another clip, and "switch on" and "switch off" name the same motion. Its 0.33% went to the rest of Franka.
# yam_abc_mistake (yam_abc's "mistake" segments against clean rows of the same task: MistakeView) is not in the mix yet. To put it in: a
# share here, in the value pool. Until then it is made only when $OPI_V2_MIX or $OPI_V2_SOURCES names it.
# armnetbench and armnetbench_fail are one balance domain: scale them together (test_v2.test_armnetbench_balance).
# 28 Dec: galaxea, habit, raiden_teleop and raiden_paired came in (V2.md, section 5f). Every other robot source, demonstrations and value pool
# alike, was multiplied by 0.95, so they all keep their ratios to each other (hence the long numbers); human video stays at 15%. The freed
# 3.75% of demonstrations went to the three new two-arm sets, 0.5% of the value pool to raiden_paired. 0.95 is as low as yam_abc
# (1.3 passes) allows. The two large new sets make 1.3 passes, raiden_teleop 4.5 like yam_molmoact, raiden_paired about 12 or 13.
HUMAN, VALUE_POOL = "Human video", "Value pool"
MIX_GROUPS = {
    "Franka": {"droid": 0.157035, "molmoact_household": 0.014915, "fmb": 0.018525, "molmoact_tabletop": 0.005795,
               "hydra": 0.004655, "taco_play": 0.0},                                            # 20.0925
    "Google": {"fractal": 0.10279, "bc_z": 0.02508},                                            # 12.787
    "WidowX": {"bridge": 0.05548, "bridge_ivy": 0.00589},                                       # 6.137
    "SO-100/101": {"so100_v1": 0.022325, "so100_v2": 0.0228, "so100_v3": 0.061655, "armnetbench": 0.00285},     # 10.963
    "Bimanual": {"yam_abc": 0.098325, "fineart": 0.05415, "agibot": 0.04199, "yam_molmoact": 0.01824,
                 "galaxea": 0.0145, "habit": 0.0145, "raiden_teleop": 0.0085},                  # 25.0205
    HUMAN: {"human1m_real": 0.065, "human1m_studio": 0.035, "egodex": 0.02, "epic_kitchens": 0.02, "holoassist": 0.01},     # 15
    VALUE_POOL: {"soar": 0.049685, "roboarena_paired": 0.01558, "robocolosseum_franka": 0.017385,
                 "robocolosseum_yam": 0.007125, "armnetbench_fail": 0.005225, "raiden_paired": 0.005,     # 10
                 "droid_fail": 0.0, "roboarena_fail": 0.0, "sim_practice": 0.0},
}
DEFAULT_MIX = {n: v for group in MIX_GROUPS.values() for n, v in group.items()}
# The approved mix of a run that asks for so100_v4 (2 January 2027): its 4.4% come out of so100_v2 and so100_v3, every other share is DEFAULT_MIX's. The run
# still names the whole mix in $OPI_V2_MIX; drift() holds it against this table. so101_sim has no approved share: --allow-mix-drift.
MIX_WITH_V4 = {**DEFAULT_MIX, "so100_v2": 0.010921, "so100_v3": 0.029534, "so100_v4": 0.044}
GROUP_OF = {n: g for g, group in MIX_GROUPS.items() for n in group}
# The cool-down (train.py --cooldown-frac, the last 12% of the steps by default, while the learning rate falls):
# the value pool at 4% of all draws, human video at 4.5%, so the robots' demonstrations go from 75 to 91.5%, each
# source by the same factor (no lean to any arm), with more reasoning (cooldown_weights, COOLDOWN_MIX).
COOLDOWN_FAILURES, COOLDOWN_HUMAN = 0.04, 0.045
def _reason_ends():
    p = str(HERE.parent / "00-set-the-table" / "data")
    if p not in sys.path:
        sys.path.insert(0, p)
    import reason_ends
    return reason_ends


# Reasoning draws by robot, as first decided (the user, 23 December 2026; REASON_MIX below has today's numbers): of the robot samples that carry
# reasoning text, 35% WidowX (Bridge), 35% Franka (25% DROID; 10% for the long-horizon slice of
# Stanford Hydra, FMB and MolmoAct Household and Tabletop, split by their chain counts, 570, 1,000, 310
# and 120; the keys are the store's source names), 20% Google robot
# (Fractal) and 10% SO-100/101 (ArmnetBench). These draws come from views of each
# source's labelled rows ("<source>+reason" in V2Mix); every other draw carries no reasoning, so the
# robot shares hold however many episodes each source has labelled. A source without labels gives
# its share to the other sources of its robot, and a robot with none to the other robots in
# proportion (reason_weights). REASON_SHARE is the share of all robot draws that carry reasoning
# ($OPI_V2_REASON_SHARE overrides it), REASON_SHARE_COOLDOWN in the cool-down ($OPI_V2_REASON_SHARE_COOLDOWN).
# A source's reasoning draws come out of its own share of the mix, so every source and robot keeps exactly
# its share of DEFAULT_MIX (24 Dec; before, they came on top and took WidowX to about 20%). At most
# REASON_CAP of a source's share can carry reasoning; what does not fit (ArmnetBench: 10% of the reasoning
# would be five times its 0.5% of the mix) goes to the other labelled sources, its robot's first.
# 25 Dec, with the second round of labels (stages/00-set-the-table/data/reason_more.py): the community SO-100 sets and
# YAM joined. WidowX, Franka and Google keep their ratio to each other (35 : 35 : 20), and SO-100/101 and YAM get as much
# as Google, so that the Franka, Google, SO-100/101 and YAM families carry reasoning on about the same part of their own
# draws. Since DROID, YAM, so100_v2, so100_v3, Fractal, Hydra and FMB left (below) that part is 68% for WidowX (its cap), 6% for SO-100/101, 0.3% for Franka and none for Google and YAM: 4.9% of all draws, 6.0% in the cool-down
# (counted with this loader on the full stores). so100_v1 and MolmoAct are at the limit of passes, so $OPI_V2_REASON_PASSES moves theirs and $OPI_V2_REASON_SHARE hardly does (V2.md, section 5f). The launch guard refuses a run while a source named here has no labels.
# 27 Dec: DROID, Fractal, yam_abc, yam_molmoact, so100_v2 and so100_v3 give none any more (reason_ends.NO_REASONING). The others keep their ratio to each other, but Fractal's share goes to those other than Bridge; the rest of the
# Franka family has too few labelled rows to take DROID's place. $OPI_V2_DROID_REASONING=1 and $OPI_V2_YAM_REASONING=1 bring DROID and yam_abc back, $OPI_V2_SO100_V3_REASONING=1 so100_v3, $OPI_V2_FRACTAL_REASONING=1 Fractal (once labels of its count, reason_ends.ASKS),
# $OPI_V2_DROID_REASONING=pick DROID's pick-and-place tasks alone. 28 Dec: hydra and fmb left too (the final audit, 20261228-0354: 56 and 33% wrong steps).
# REASON_MIX and REASON_ROBOT are made from these when somebody first asks for them (reason_tables): that reads reason_ends.py, which the packers' images do not have,
# and a packer opens its store with this module (V2Frames) without ever drawing reasoning.
_REASON_ALL = {"bridge": 0.27,
               "droid": 0.192, "hydra": 0.022, "fmb": 0.038, "molmoact_household": 0.012, "molmoact_tabletop": 0.005,     # 26.9
               "fractal": 0.154,
               "so100_v1": 0.031, "so100_v2": 0.031, "so100_v3": 0.088, "armnetbench": 0.004,                             # 15.4
               "yam_abc": 0.153}
_REASON_ROBOTS = {"bridge": "widowx", "droid": "franka", "hydra": "franka", "fmb": "franka", "molmoact_household": "franka",
                  "molmoact_tabletop": "franka", "fractal": "google_robot", "so100_v1": "so100/so101", "so100_v2": "so100/so101",
                  "so100_v3": "so100/so101", "armnetbench": "so100/so101", "yam_abc": "yam"}


def reason_tables() -> tuple[dict[str, float], dict[str, str]]:
    """(REASON_MIX, REASON_ROBOT): the share of each source that gives reasoning (reason_ends.NO_REASONING gives none), and its robot. The same two dicts at every call."""
    if "REASON_MIX" not in globals():
        mix = {s: w for s, w in _REASON_ALL.items() if s not in _reason_ends().NO_REASONING}
        if "fractal" not in mix:              # its share goes to the others but Bridge, by their ratios (27 Dec), so that Bridge's stays as it was with Fractal
            others = sum(w for s, w in mix.items() if s != "bridge")
            mix = {s: w if s == "bridge" else w * (1 + _REASON_ALL["fractal"] / others) for s, w in mix.items()}
        globals().update(REASON_MIX={s: w / sum(mix.values()) for s, w in mix.items()}, REASON_ROBOT={s: r for s, r in _REASON_ROBOTS.items() if s in mix})
    return globals()["REASON_MIX"], globals()["REASON_ROBOT"]


def __getattr__(name: str):
    """v2_frames.REASON_MIX and .REASON_ROBOT, made at the first use."""
    if name in ("REASON_MIX", "REASON_ROBOT"):
        return reason_tables()[name == "REASON_ROBOT"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


REASON_SHARE, REASON_SHARE_COOLDOWN = 0.25, 0.35
REASON_CAP = 0.75
REASON_SUFFIX = "+reason"
# No labelled row is drawn more than REASON_PASSES times on average, its plain draws counted, over the launch run (25 Dec: over 750,000 steps
# Fractal's 152k labelled rows would have come round 92 times). A view above that is scaled down, by one factor in
# both phases, and its source's plain samples take the draws, so every source keeps its share (reason_keep). The
# run is written here and not read from --steps: a short test, a resume and the launch then draw from one mix.
# $OPI_V2_REASON_PASSES sets another limit; 0 is none (the made-up test stores have a few hundred rows).
REASON_PASSES = 16.0                 # 12 until 27 Dec: with DROID, Fractal, YAM and so100_v3 out it left reasoning on 3.2% of the draws
REASON_RUN = dict(steps=750_000, batch=256, cooldown=0.12)
# The launch guard (V2Mix.drift, train.py): a run does not start when a source gets more than DRIFT_SOURCE times
# its share of DEFAULT_MIX, or a group more than DRIFT_GROUP times, unless --allow-mix-drift says so.
DRIFT_SOURCE, DRIFT_GROUP = 1.5, 1.25
# Failures that FrameSkip prunes as it prunes the successes they are ranked against (24 Dec): left whole, the
# value expert would see failures mostly at idle and transit rows and successes at the busy ones, and could
# tell them apart by that. SOAR holds both outcomes and is left whole; so are the practice runs.
PRUNED_FAILURES = ("droid_fail", "roboarena_fail", "armnetbench_fail")
# The sources one number in OPI_V2_TASK_TEMP balances by task: many hours, few instructions (yam_abc 196 in 871 h, fineart 142,
# fractal 577, bc_z 104).
TASK_SOURCES = ("yam_abc", "fineart", "fractal", "bc_z")
# When an arm counts as used in an episode (V2Frames.arm_parts): centimetres and degrees that its hand covers, the change of its jaw in
# points (0 = closed ... 100 = open) and the seconds that it has to last. A jaw ARM_LESS points under this robot's own open reading is not
# open, and under ARM_SHUT it is closed all the way. Set on pictures of the real AgiBot store (27 December, README.md, "Draw weights"): 37 of
# 39 open hands that went 4 to 12 cm or turned 20 to 60 degrees only drifted, and 45 of 45 still hands with a jaw that is not open held something.
ARM_CM, ARM_DEG, ARM_GRIP, ARM_HELD, ARM_LESS, ARM_SHUT = 12.0, 60.0, 25.0, 1.2, 20.0, 10.0
# AgiBot's draws by OPI_V2_AGIBOT_STATIC_WEIGHT, counted on that store with this rule: weight -> % of them from episodes that use both arms
# (36.2% of the episodes). Under AGIBOT_LOW build_mix warns.
AGIBOT_BOTH, AGIBOT_EPISODES, AGIBOT_LOW = {1.0: 41.3, 0.5: 58.5, 0.25: 73.8}, 36.2, 0.5
T_REF_MIN_EPISODES = 5
# A person drove these episodes (policy_type), so they give no value data: some wins of a paired domain, and every episode of raiden_teleop, whose
# robots and tasks are those of the rollouts in raiden_paired. The stores that must say so.
BY_HAND, BY_HAND_SOURCES = "teleoperated", ("armnetbench", "raiden_teleop")
# The most slots of a V2Mix. The launch mix needs about 154 million (321 million in its cool-down) for a slot for every row; at
# 64 million, the limit until 25 Dec, yam_abc, fineart and agibot had none for over half of their rows. Slots cost no
# memory (v2.shuffled), except under --frame-importance: 4 bytes each.
MAX_POOL = 1 << 30
FAST_MAX = 48                    # vla.FAST_MAX: a chunk with more codes is left out of the FAST loss
# A chunk counts as near still (OPI_V2_IDLE) when, over its valid steps, the arm moves less than this
# (end-effector robots: metres and radians of the measured pose, and the commanded translation;
# SO-100: joint units) and the gripper changes by less than IDLE_GRIP of its range. OPI_V2_IDLE=<x>
# scales the arm thresholds by x.
IDLE_POS, IDLE_ROT, IDLE_JOINT, IDLE_GRIP = 0.005, 0.03, 2.0, 0.05
# The same rule on tracked human hands (no gripper): every hand of the chunk stays within this. Twice the arms'
# thresholds, because a still hand's tracked pose wavers by a few millimetres.
IDLE_HAND_CM, IDLE_HAND_DEG = 1.0, 4.0
STEP_AS_TASK, STEP_STREAM = 0.5, 7171      # role human_pose: how often a step's text is the instruction, by its own stream
# The optional wrist camera (stages/02-base-vla/V2.md, section 5e): a sidecar beside frames/, one
# wrist/shard-XXXX.parquet (episode, row, wrist_offset, wrist_size, wrist_std; offset -1 and size 0 for
# a row without a wrist view) and wrist/shard-XXXX.tar of JPEG bytes per data shard. A source without
# the folder has no wrist view. A wrist frame whose pixel spread is under filter_v2.BLANK_STD counts
# as no view (a lens cap, a dead camera).
# A two-arm store (sources.TWO_WRISTS) has a sidecar for each wrist camera, wrist_left/ and wrist_right/ (wrist_pair.py),
# and gives two views. Its older wrist/ holds both in one picture, each squeezed to 128 columns: a shard without a pair
# is read from there, cut in two and stretched back, and every such row is counted and reported (V2Frames.stitched_rows);
# train.py refuses such a run without --allow-stitched-wrists (check_stitched); with OPI_V2_HIDE_STITCHED_WRISTS=1 such a row has no
# wrist view instead (V2Frames.stitched_hidden). Once meta/wrist_pair.json says the pairs are
# complete, a shard without a whole pair is an error: nothing may fall back, or lose its views, unseen.
WRIST_DIR = "wrist"
WRIST_COLUMNS = ("episode", "row", "wrist_offset", "wrist_size", "wrist_std")
WRIST_BLANK_STD = 5.0
# Community sets whose "wrist" camera films the whole board from beside the arm, not the gripper (the
# Chojins and bensprenger chess games, Tier-1 eye check 23 Dec): their wrist views are ignored at load time.
WRIST_DENY_SET = re.compile(r"/chess_game_")
WRIST_DENY_SOURCE = ("taco_play",)     # its wrist camera is 84 x 84, a blur at 256: no wrist view (24 Dec)
# Sources whose main camera runs late: the picture stored with row r shows the arm where the state and the wrist picture had it a row
# (0.2 s) before (audit of 26 December 2026). Row r takes the main picture of row r + 1, the last row keeps its own.
MAIN_LATE = {"hydra": 1}
# V2Frames._mend_turns: how much worse than the stored numbers the small ones may do after the clip. Of the rows with a false turn, 2,012 of
# DROID's 11,764 and 201 of the 332 of MolmoAct's household stay as they are for it (scaled by range).
MEND_LOSS = np.radians(0.1)
ROBOARENA_DONE = HERE / "roboarena_done.csv"      # rollouts called failures whose task was done (V2Frames._deny_done)
# Other wordings of the Google robot's instructions (Fractal and BC-Z have few, each repeated thousands of
# times): {"<instruction as stored>": [paraphrases]}, made by paraphrase/paraphrase.py. A training draw takes
# one with probability PARAPHRASE_P, by its own random stream; $OPI_V2_PARAPHRASES=off, or another file.
PARAPHRASES = HERE / "paraphrase" / "google_paraphrases.json"
PARAPHRASED, PARAPHRASE_P, PARAPHRASE_STREAM = ("fractal", "bc_z"), 0.3, 6161
WRIST_AUG_SEED = 1_000_003       # stages/02-base-vla/v2.WRIST_AUG_SEED: the wrist view's own colour draw


def td_frames(fps: float) -> int:
    """Rows from a sample to its TD partner at this row rate, as stages/02-base-vla/v2.td_frames counts them (4 at 5 Hz, 2 at
    Fractal's 3 Hz): v2.collate pairs two samples only when they are exactly that far apart."""
    return max(1, int(round(VALUE_STEP_S * float(fps))))


def _task(text) -> str:
    return " ".join(str(text or "").split()).lower().rstrip(".").strip()


def one_sided(sources: dict) -> dict[str, set]:
    """{source: episodes} that must not reach the value expert: those of a paired domain whose task (or whose robot and scene,
    match_group) has only wins or only failures among the domain's rated episodes that are sampled at all. The instruction
    alone would give their outcome away: ArmnetBench's policies never put the Displayport cable into its holder, 266 failures
    and 27% of the domain's failure rows. The other half of a pair goes with it, so a store of pairs stays half and half.
    Repeated until every task, scene and pair left holds both. In validation the rest of the store counts as well (V2Frames.elsewhere): of a task
    with a win in training and a failure here both stay, or nearly all of a small store's held-out episodes would go."""
    eps = {}
    for name, s in sources.items():
        if isinstance(s, V2Source) and s.f.domain.endswith("_paired"):
            f = s.f
            for e in np.unique(f.ep if s.rows is None else f.ep[s.rows]).tolist():
                if e not in f.unrated:
                    where = [(f.domain, "task", f.task[e])] + ([(f.domain, "scene", f.match_group[e])] if f.match_group else [])
                    eps[name, e] = bool(f.success[e]), where, (name, f.pair[e]) if e in f.pair else None
            for e, (ok, task, scene, pair) in getattr(f, "elsewhere", {}).items():          # seen, and never in the answer
                where = [(f.domain, "task", task)] + ([(f.domain, "scene", scene)] if f.match_group else [])
                eps[name, e] = ok, where, None if pair is None else (name, pair)
    here = {n: getattr(s.f, "elsewhere", {}) for n, s in sources.items() if isinstance(s, V2Source)}
    out: dict[str, set] = {}
    while True:
        seen: dict = {}
        for ok, where, _ in eps.values():
            for w in where:
                seen.setdefault(w, set()).add(ok)
        bad = {k for k, (_, where, _) in eps.items() if any(len(seen[w]) < 2 for w in where)}
        halves = {eps[k][2] for k in bad} - {None}
        bad |= {k for k, (_, _, pair) in eps.items() if pair in halves}
        if not bad:
            return out
        for name, e in bad:
            if e not in here[name]:
                out.setdefault(name, set()).add(e)
            del eps[name, e]


def settle_outcomes(sources: dict, split: str, drawn=None):
    """Takes the one_sided episodes away from the value expert, in place, over the sources in drawn (None: all). A win of a
    behaviour-cloning source gives no value data and still trains the policy. Any other episode is not sampled at all: without
    value data it would train the policy as a demonstration."""
    for name, bad in one_sided({n: s for n, s in sources.items() if drawn is None or n in drawn}).items():
        s = sources[name]
        f = s.f
        keep = {e for e in bad if f.role == "bc" and not f.value_only and f.success[e]}
        f.unrated |= keep
        n = len(f.ep_start)
        if bad - keep:
            s.leave_out(bad - keep)
        whole = ", its training split included," if getattr(f, "elsewhere", None) else ""
        print(f"{name} ({split}): {len(bad):,} of {n:,} episodes are of a task or scene with one outcome only in {f.domain}{whole} (or the other half of such a "
              f"pair): {len(keep):,} give no value data, {len(bad - keep):,} are not sampled", flush=True)
        if not len(s):
            print(f"v2 robot mix ({split}): WARNING {name} is left out: no task of {f.domain} has both a win and a failure", flush=True)
            del sources[name]


def reference_times(seconds: dict, task: dict, success: dict, min_eps: int = T_REF_MIN_EPISODES) -> dict:
    """{episode: t_ref}: the median length (seconds) of the successful episodes of the same task when
    there are at least min_eps of them, else of every successful episode, else of every episode
    (the same rule as stages/02-base-vla/v2.reference_times, kept here so this file needs no torch)."""
    ok = [e for e in seconds if success.get(e, True)]
    base = float(np.median([seconds[e] for e in (ok or list(seconds))])) if seconds else 1.0
    by: dict = {}
    for e in ok:
        by.setdefault(task.get(e, ""), []).append(seconds[e])
    med = {t: float(np.median(v)) for t, v in by.items() if len(v) >= min_eps}
    return {e: max(med.get(task.get(e, ""), base), 0.2) for e in seconds}


class UnevenMatch(RuntimeError):
    """A store or view says its wins and failures are matched one for one, and they are not."""


def check_even(name: str, cells, lost, say=str):
    """UnevenMatch unless every cell holds as many failures as wins. cells: a label per episode or row, lost: whether it is a failure."""
    cells, code = np.unique(np.asarray(cells), return_inverse=True)
    n = np.stack([np.bincount(code[np.asarray(lost, bool) == x], minlength=len(cells)) for x in (False, True)], 1)
    bad = np.flatnonzero(n[:, 0] != n[:, 1])
    if len(bad):
        raise UnevenMatch(f"{name}: wins and failures are matched one for one, and {len(bad)} of {len(cells)} cells do not hold as many of each ("
                          + "; ".join(f"{say(cells[k])}: {n[k, 0]:,} wins, {n[k, 1]:,} failures" for k in bad[:3]) + "). What was matched would tell "
                          "the outcome. Match them again without what is gone")


def read_wrist(folder: Path, shard: int):
    """The wrist sidecar table of one data shard (WRIST_COLUMNS), or None if the shard has none."""
    f = Path(folder) / f"shard-{shard:04d}.parquet"
    return pq.read_table(f, columns=list(WRIST_COLUMNS)) if f.exists() else None


def join_wrist(t: pa.Table, w: pa.Table | None, suffix: str = "") -> tuple[pa.Table, int]:
    """t (a data shard as read, every row) with wrist_offset (int64, -1: none), wrist_size (int32, 0:
    none) and wrist_std (float32, NaN: unknown), each name + suffix, from the sidecar w, matched on (episode, row), the row
    as packed. It runs before any episode filter, sort or trim, which carry the columns along.
    Returns the table and the number of its rows the sidecar does not list (0 for a complete one)."""
    n = len(t)
    off, size, std = np.full(n, -1, np.int64), np.zeros(n, np.int32), np.full(n, np.nan, np.float32)
    missing = n if w is not None else 0
    if w is not None and len(w) and n:
        key = lambda e, r: (np.asarray(e, np.int64) << 32) | np.asarray(r, np.int64)
        kt = key(t["episode"].to_numpy(), t["row"].to_numpy())
        kw = key(w["episode"].to_numpy(), w["row"].to_numpy())
        order = np.argsort(kw, kind="stable")
        ks = kw[order]
        if len(ks) > 1 and (ks[1:] == ks[:-1]).any():
            raise ValueError("the wrist sidecar lists a row twice")
        pos = np.minimum(np.searchsorted(ks, kt), len(ks) - 1)
        hit = ks[pos] == kt
        src = order[pos[hit]]
        off[hit] = w["wrist_offset"].to_numpy(zero_copy_only=False)[src]
        size[hit] = w["wrist_size"].to_numpy(zero_copy_only=False)[src]
        std[hit] = w["wrist_std"].to_numpy(zero_copy_only=False).astype(np.float32)[src]
        missing = int((~hit).sum())
    t = t.append_column("wrist_offset" + suffix, pa.array(off, pa.int64())).append_column("wrist_size" + suffix, pa.array(size, pa.int32()))
    return t.append_column("wrist_std" + suffix, pa.array(std, pa.float32())), missing


def wrist_views(source: str) -> tuple[str, ...]:
    """The sample keys of a source's wrist cameras, in the order the model reads them (v2.WRIST_VIEWS)."""
    of = SOURCES[source].view_of if source in SOURCES else ""
    return ("wrist_left_image", "wrist_right_image") if (of or source) in TWO_WRISTS else ("wrist_image",)


def wrist_aug(augment, camera: int = 0):
    """A wrist view's augmentation from the external one (a batches.ImageAug): the same colour
    jitter, no crop (scale and ratio 1), its own draws (seed + WRIST_AUG_SEED for the first or only
    camera, + 2 x that for a right wrist: two cameras drift apart). None without one."""
    if augment is None:
        return None
    import copy
    w = copy.copy(augment)
    w.seed, w.scale, w.ratio = int(augment.seed) + (camera + 1) * WRIST_AUG_SEED, (1.0, 1.0), (1.0, 1.0)
    return w


def _decode_jpeg(data: bytes) -> np.ndarray:
    import io
    from PIL import Image
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


class EmptySplit(ValueError):
    """A store with nothing to train on in this split. build_mix leaves such a source out; every other error of a
    store (rows out of order, statistics that do not fit, ...) stops the start."""


class ShardStore:
    """Reads JPEG bytes out of the shard tar files with one pread each; handles are opened lazily
    and per process (fd_lru: at most 128 at a time), so the object is safe in DataLoader workers."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._fds, self._pid = {}, None

    def read(self, shard: int, offset: int, size: int) -> bytes:
        if self._pid != os.getpid():
            self._fds, self._pid = {}, os.getpid()
        data = os.pread(lru_open(self._fds, shard, self.folder / f"shard-{shard:04d}.tar"), size, offset)
        if len(data) != size:
            raise IOError(f"short read in shard {shard} at {offset}: {len(data)} of {size} bytes")
        return data

    def image(self, shard: int, offset: int, size: int) -> np.ndarray:
        return _decode_jpeg(self.read(shard, offset, size))


def community_turns(source: str, calib: str) -> tuple[dict, dict]:
    """({stats key: slots to turn over}, {stats key: keep | flip | unsure | bad}) of a source under a verdict file
    of so100_calib.py: empty for a source that is not a community one, or with no file named. The loader and
    the policy server (sim_server.RobotNorm) both take the turn from here, so a set trained turned over is
    served turned back."""
    if not calib or SOURCES[source].kind != "community":
        return {}, {}
    from so100_calib import load_flips, load_verdicts
    return load_flips(calib), load_verdicts(calib)


# Degrees per unit of a joint counted in -100 ... 100 of its range (LeRobot's newer calibration): the median over the 214 sets
# of so100_v3 that count so. A servo has 4,096 positions a turn, so the step between a set's values says how many degrees
# its range has. wrist_roll is a full turn (LeRobot sets its range to 0 ... 4095); the others are what people swept (pan 1.17:
# 234 degrees). The joint limits in the SO-101 description, used until 26 December, were 12% short on the roll and the wrist.
# A run saves these numbers (V2Mix.so100_settings) and is served with its own (sim_server.trained_degrees).
SO100_DEGREES = np.array([1.17, 1.031, 0.972, 1.071, 1.8])


@functools.lru_cache(maxsize=4)
def _percent_sets(calib: str, stamp: int) -> frozenset:
    """so100_calib.load_percent, read once and not for each of a store's 459 sets. stamp: the file's time, so a new file is read."""
    from so100_calib import load_percent
    return frozenset(load_percent(calib))


def so100_percent(calib: str, source: str, key: str, stats: dict) -> bool:
    """Whether an SO-100 set counts its arm joints in -100 ... 100 of their range and not in degrees. Only the newer
    calibration does, and a set that goes past 100 is in degrees; so are ArmnetBench, our simulated arm (SIM_SOURCES) whatever its
    numbers or the file say, and the sets of SO100_IN_DEGREES (the step between their values is a servo's in degrees). A set too small for statistics of its own is what the verdict file says: the pooled
    entry it uses holds other sets, in degrees too. stats: the store's stats.json."""
    if SOURCES[source].kind != "community" or source in SIM_SOURCES or key in SO100_IN_DEGREES:
        return False
    if not calib or not Path(calib).exists():
        raise RuntimeError("the scale of the relative SO-100 targets is in degrees and needs so100_calib.py's verdicts: which sets count in "
                           "degrees. Make the file, or set OPI_V2_SO100_RELATIVE=0 (absolute targets, research only)")
    if key not in _percent_sets(str(calib), Path(calib).stat().st_mtime_ns):
        return False
    e = stats["keys"].get(key)
    return e is None or max(abs(x) for d in ("state", "action") for q in ("p01", "p99") for x in e[d][q][:5]) <= 101


def so100_relative_scales(scale: str, store: Path, stats: dict, keys, calib: str = "", chunk_len: int = CHUNK, horizon: int = CHUNK,
                          degrees=None) -> dict:
    """{stats key: (lo, hi)} of SO-100's relative arm targets, for Normaliser.set_relative, under five degrees
    ($OPI_V2_SO100_SCALE). The loader and the policy server both take it from here. "range", each set's p01 ... p99, is only
    for serving a checkpoint from before 26 December; "symmetric" is V2Frames._relative_scale, kept in the checkpoint.
    degrees: a unit of a set in -100 ... 100, in degrees (None: SO100_DEGREES; the server gives the run's own)."""
    if scale == "range":
        rel = relative_stats(store, chunk_len, horizon)
        return {k: rel.get(k, rel[""]) for k in keys}
    deg = np.array([float(x) for x in scale.split(",")])
    unit = SO100_DEGREES if degrees is None else np.asarray(degrees, np.float64)
    one = {k: deg / unit if so100_percent(calib, stats["source"], k, stats) else deg for k in keys}
    return {k: (-x, x) for k, x in one.items()}


def use_scale(n, m):
    """Give a Normaliser the symmetric scale m of its relative SO-100 targets (one number per arm slot, in the set's own units). A
    joint is scaled before it is turned over (Normaliser.action); -m ... m turned over is itself, so a turned one needs
    nothing else."""
    n.set_relative(*centred(-np.asarray(m, np.float32), np.asarray(m, np.float32)))
    m = np.asarray(m, np.float64)
    n.rel_m = np.where(m > 1e-8, m, 1.0)


def so100_ranges(source: str, stats: dict, keys, calib: str, turns: dict) -> dict:
    """{statistics key: dict(kind, state [2, 5] in degrees, gripper_state, gripper_action [2])}: where an arm of each set lives, p01 and
    p99. kind: "new" (the newer calibration, counted from the middle of the range) or "old" (from the folded pose); a set of
    neither kind, a small one on pooled statistics or one whose gripper counts the other way is left out."""
    out = {}
    for k in keys:
        percent = so100_percent(calib, source, k, stats)
        kind = "new" if percent or SOURCES[source].kind != "community" else "old" if not turns.get(k) else None
        if kind is None or k not in stats["keys"] or gripper_low_open(k):
            continue
        q = {d: np.array([stats["keys"][k][d][x] for x in ("p01", "p99")]) for d in ("state", "action")}
        out[k] = dict(kind=kind, state=q["state"][:, :5] * (SO100_DEGREES if percent else 1), gripper_state=q["state"][:, 6], gripper_action=q["action"][:, 6])
    return out


def so100_arm(ranges: list[dict]) -> dict:
    """{"new" | "old": the typical arm of that calibration}: the median p01 and p99 over the training sets (so100_ranges), in degrees,
    for a policy server with an arm the run never saw (sim_server.py --so100-arm). The targets need none of it: their
    scale is the same on every arm."""
    out = {}
    for kind in ("new", "old"):
        r = [x for part in ranges for x in part.values() if x["kind"] == kind]
        if r:
            out[kind] = dict(sets=len(r), **{q: np.round(np.median([x[q] for x in r], 0), 2).tolist() for q in ("state", "gripper_state", "gripper_action")})
    return out


class Normaliser:
    """One statistics entry of stats.json (stats_v2.py). A class, not closures, so it can be sent to
    DataLoader workers. A community set whose gripper value falls as the jaws open
    (sources.gripper_low_open) has its scaled gripper turned over, so 1 = open on every set.
    turn: slots whose scaled value is turned over (-x), in state and action: shoulder_lift (and on a few sets
    elbow_flex) on the community sets so100_calib.py marks "flip", and the source's own Source.turn when none is given
    (ArmnetBench; so the policy server, which reads the same statistics, turns it too). After scaling
    to -1 ... 1 a sign change is exactly the scaling of the negated value with the negated range: the
    same numbers as statistics computed after the turn, so no statistics change.
    A two-arm robot (14 slots) has every arm slot scaled like slots 0-5 and both grippers (6 and 13)
    like slot 6. Statistics with a "relative" part (convert.RELATIVE) make the arm targets relative to
    the state always. state_clip, action_clip: where the scaled arm state and arm actions are clipped (a min-max
    gripper to 0 ... 1); a policy must be served with the values it was trained with, and so with
    action_scale ($OPI_V2_ACTION_SCALE): "range" scales every arm slot by p01 ... p99, "symmetric" those that are a movement
    (all of a delta_eef source, and the "relative" part) by -m ... m, m the larger of |p01| and |p99|, so that no movement
    is 0. Statistics borrowed from another source (stats_from) give the same numbers as there. Grippers, states and
    absolute targets are the same under both."""

    def __init__(self, stats: dict, key: str, turn=(), state_clip: float = STATE_CLIP, action_clip: float = ACTION_CLIP,
                 action_scale: str = "range"):
        if action_scale not in ("range", "symmetric"):
            raise ValueError(f"action_scale={action_scale!r}: range or symmetric")
        self.state_clip, self.action_clip, self.action_scale = float(state_clip), float(action_clip), action_scale
        e = stats["keys"][stats.get("fallback", {}).get(key, key)]
        f = lambda d, q: np.array(e[d][q], np.float32)
        self.a_lo, self.a_hi = f("action", "p01"), f("action", "p99")
        self.s_lo, self.s_hi = f("state", "p01"), f("state", "p99")
        self.center = np.array(e["state_center"], np.float32)
        self.angles = list(stats["state_angles"])
        self.grip_a, self.grip_s = stats["gripper_action"], stats["gripper_state"]
        self.flip = gripper_low_open(key)
        src = SOURCES.get(stats.get("source"))
        self.turn = [int(k) for k in (turn or (src.turn if src else ()))]
        self.grips = gripper_slots(len(self.a_lo))
        self.arm = [k for k in range(len(self.a_lo)) if k not in self.grips]
        if action_scale == "symmetric":
            if src is None:
                raise ValueError(f"source {stats.get('source')!r} is not in sources.py: whether its actions are movements is unknown")
            if src.action == "delta_eef":
                self.a_lo[self.arm], self.a_hi[self.arm] = centred(self.a_lo[self.arm], self.a_hi[self.arm])
        self.rel, self.rel_slots = None, []           # (lo, hi) of target - state on rel_slots (set_relative)
        self.rel_m = None                             # SO-100: the symmetric scale itself (use_scale); in float64, so a chunk
        #                                               comes back within a hundred-thousandth of a degree
        if "relative" in stats:
            r = stats["relative"]["keys"]
            r = r.get(key) or r[stats["source"]]
            lo, hi = (np.array(r[q], np.float32) for q in ("p01", "p99"))
            self.set_relative(*(centred(lo, hi) if action_scale == "symmetric" else (lo, hi)), stats["relative"]["slots"], stats["relative"].get("rotations", ()))

    def set_relative(self, lo, hi, slots=(0, 1, 2, 3, 4), rotations=()):
        """Relative targets (SO-100 with OPI_V2_SO100_RELATIVE): the arm slots of an action become the target
        minus the current state, scaled from lo ... hi to -1 ... 1; the gripper stays absolute."""
        self.rel_m = None
        self.rel = (np.asarray(lo, np.float32), np.asarray(hi, np.float32))
        self.rel_slots = list(slots)
        self.rel_rot = [self.rel_slots.index(k) for k in rotations]      # convert.ROTATIONS, as positions in rel_slots

    @staticmethod
    def _scale(x, lo, hi, clip=1.0):
        span = np.where(hi - lo > 1e-8, hi - lo, 1.0)
        return np.clip(2 * (x - lo) / span - 1, -clip, clip)

    @staticmethod
    def _unit(x, lo, hi):
        span = hi - lo if hi - lo > 1e-8 else 1.0
        return np.clip((x - lo) / span, 0, 1)

    def state(self, s):
        s = np.array(s, np.float32, copy=True)
        for k in self.angles:
            s[..., k] = wrap(s[..., k] - self.center[k])
        s[..., self.arm] = self._scale(s[..., self.arm], self.s_lo[self.arm], self.s_hi[self.arm], self.state_clip)
        for g in self.grips if self.grip_s == "minmax" else ():
            s[..., g] = self._unit(s[..., g], self.s_lo[g], self.s_hi[g])
            if self.flip:
                s[..., g] = 1 - s[..., g]
        for k in self.turn:
            s[..., k] = -s[..., k]
        return s

    def action(self, a, state=None):
        """state: the raw state of the chunk's first row (or one state per row of a), needed with relative
        targets."""
        a = np.array(a, np.float32, copy=True)
        if self.rel is not None:
            if state is None:
                raise ValueError("relative targets need the state")
            s = np.asarray(state, np.float32)[..., self.rel_slots]
            arm = (a[..., self.rel_slots].astype(np.float64) - s if self.rel_m is not None else
                   relative_target(a[..., self.rel_slots], s, self.rel_rot) if self.rel_rot else a[..., self.rel_slots] - s)
        a[..., self.arm] = self._scale(a[..., self.arm], self.a_lo[self.arm], self.a_hi[self.arm], self.action_clip)
        if self.rel is not None:
            a[..., self.rel_slots] = self._scale(arm, *self.rel, self.action_clip) if self.rel_m is None else np.clip(arm / self.rel_m, -self.action_clip, self.action_clip)
        for g in self.grips if self.grip_a == "minmax" else ():
            a[..., g] = self._unit(a[..., g], self.a_lo[g], self.a_hi[g])
            if self.flip:
                a[..., g] = 1 - a[..., g]
        for k in self.turn:
            a[..., k] = -a[..., k]
        return a

    def action_inverse(self, a, state=None):
        """From the model's range back to the units of convert.py, as a policy output goes to the
        robot. state: the raw state the chunk started from, needed with relative targets."""
        a = np.array(a, np.float32, copy=True)
        c = self.action_clip
        for k in self.turn:
            a[..., k] = -a[..., k]
        arm = None
        if self.rel is not None:
            if state is None:
                raise ValueError("relative targets need the state")
            lo, hi = self.rel
            r = self.rel_slots
            s = np.asarray(state, np.float32)[..., r]
            if self.rel_m is not None:
                arm = np.clip(a[..., r].astype(np.float64), -c, c) * self.rel_m + s
            else:
                arm = (np.clip(a[..., r], -c, c) + 1) / 2 * (hi - lo) + lo
                arm = absolute_target(arm, s, self.rel_rot) if self.rel_rot else arm + s
        k = self.arm
        a[..., k] = (np.clip(a[..., k], -c, c) + 1) / 2 * (self.a_hi[k] - self.a_lo[k]) + self.a_lo[k]
        if arm is not None:
            a[..., self.rel_slots] = arm
        for k in self.grips:
            g = np.clip(a[..., k], 0, 1)
            if self.grip_a == "minmax" and self.flip:
                g = 1 - g
            a[..., k] = g * (self.a_hi[k] - self.a_lo[k]) + self.a_lo[k] if self.grip_a == "minmax" else g
        return a


_REL_SCALE: dict = {}          # V2Frames._relative_scale, by store and options
REL_ROWS = 20_000              # rows per statistics key sampled for the relative-target statistics


def relative_stats(store: Path, chunk_len: int = CHUNK, horizon: int = CHUNK, min_rows: int = 500,
                   seed: int = 0, slots=(0, 1, 2, 3, 4), rotations=()) -> dict[str, tuple]:
    """{stats key: (p01, p99)} of target - state on the arm slots (default SO-100's, 0-4), over the valid steps of
    the chunks of the store's train episodes (every one, whatever the filters, so train and val get
    the same numbers); "" is the store pooled, for keys with fewer than min_rows rows. Computed at
    load time: the packed statistics hold absolute targets only."""
    et = pq.read_table(store / "meta" / "episodes.parquet", columns=["episode", "shard", "split", "stats_key"])
    train = {e: k for e, k, sp in zip(et["episode"].to_pylist(), et["stats_key"].to_pylist(), et["split"].to_pylist())
             if sp == "train"}
    rng = np.random.default_rng(seed)
    by: dict[str, list] = {}
    steps, slots = min(chunk_len, horizon), list(slots)
    rot = [slots.index(k) for k in rotations]
    diff = (lambda a, s: relative_target(a, s, rot)) if rot else (lambda a, s: a - s)
    for shard in sorted(set(et["shard"].to_pylist())):
        t = pq.read_table(store / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "row", "state", "action"])
        t = t.filter(pc.is_in(t["episode"], pa.array(sorted(train)))).sort_by([("episode", "ascending"), ("row", "ascending")])
        if not len(t):
            continue
        ep = t["episode"].to_numpy()
        S = t["state"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)[:, slots].astype(np.float64)
        A = t["action"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)[:, slots].astype(np.float64)
        end = np.r_[np.flatnonzero(ep[1:] != ep[:-1]) + 1, len(ep)]
        last = np.repeat(end, np.diff(np.r_[0, end])) - 1                # each row's episode end
        keys = np.array([train[int(e)] for e in ep], object)
        for k in set(keys.tolist()):
            rows = np.flatnonzero(keys == k)
            if len(rows) > REL_ROWS // 4:
                rows = rng.choice(rows, REL_ROWS // 4, replace=False)
            vals = np.concatenate([diff(A[np.minimum(rows + j, last[rows])], S[rows])[rows + j <= last[rows]]
                                   for j in range(steps)])
            by.setdefault(k, []).append(vals)
    out = {}
    pooled = []
    for k, parts in by.items():
        v = np.concatenate(parts)
        pooled.append(v)
        if len(v) >= min_rows * steps:
            out[k] = (np.percentile(v, 1, 0), np.percentile(v, 99, 0))
    if pooled:
        v = np.concatenate(pooled)
        out[""] = (np.percentile(v, 1, 0), np.percentile(v, 99, 0))
    return out


def store_root(args=None) -> Path:
    """$OPI_DATA/datasets/v2, or under --data-root when train.py has one."""
    root = getattr(args, "data_root", None) if args is not None else None
    if not root:
        sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
        from common import data_root
        root = data_root()
    return Path(root) / "datasets" / "v2"


def paraphrase_file() -> Path | None:
    """$OPI_V2_PARAPHRASES, or this folder's file; None when it is off."""
    path = (os.environ.get("OPI_V2_PARAPHRASES") or "").strip()
    return None if path.lower() in ("off", "0", "no") else Path(path).expanduser() if path else PARAPHRASES


def load_paraphrases(source: str) -> dict[str, list[str]]:
    """The paraphrases of a source's instructions ({} for a source outside PARAPHRASED, or without the file)."""
    path = paraphrase_file()
    if source not in PARAPHRASED or path is None:
        return {}
    if not path.exists():
        print(f"{source}: WARNING no paraphrases at {path}: every draw keeps the original instruction", flush=True)
        return {}
    return {k: [t for t in v if t.strip()] for k, v in json.loads(path.read_text()).items() if v}


# The ViT head's instruction embeddings of a store (text_embed.py): the same two files as Bridge's stage-0 cache
# (p7_text.py), <store>/meta/text_siglip2_base.npy (float32 [rows, 768]) and .parquet (row, instruction).
TEXT_TABLE = "text_siglip2_base"


def shown_texts(instructions, paraphrases=None, steps=()) -> list[str]:
    """Every text a draw can show, sorted: all phrasings of these episodes (a list of lists), the paraphrases of each,
    and the step texts of tracked hands (steps, a list of lists), which human_text shows as the instruction. Blank ones
    are left out: they have no embedding and take the ViT head's null vector."""
    texts = {t for ts in instructions for t in ts or () if t and t.strip()}
    return sorted(texts | {p for t in texts for p in (paraphrases or {}).get(t, ())} | {t for ts in steps for t in ts or () if t and t.strip()})


def require_text_rows(frames, smoke: bool = False):
    """The cached instruction embeddings of a V2Frames for a run whose ViT head reads the instruction
    (--vit-head-text): (float32 [n, 768], {text: row}) over the texts its draws can show, or None when it has no
    instruction at all. SystemExit when the store has instructions but no table, or a text has no row (smoke: a
    missing row only warns): the head would train on its null vector there and nothing would say so."""
    texts = frames.shown_texts()
    if not texts:
        return None
    npy, pqf = (frames.dir / "meta" / f"{TEXT_TABLE}.{x}" for x in ("npy", "parquet"))
    fix = (f"Copy {TEXT_TABLE}.npy and .parquet there, or build them with stages/06-v2-data/text_embed.py --sources "
           f"{frames.source}, or train without them (--no-vit-head-text)")
    if not npy.exists() or not pqf.exists():
        raise SystemExit(f"--vit-head-text: {frames.source} needs its cached instruction embeddings and {npy.parent} does not "
                         f"have them ({TEXT_TABLE}.npy and .parquet). {fix}")
    table, t = np.load(npy, mmap_mode="r"), pq.read_table(pqf, columns=["row", "instruction"])
    if table.ndim != 2 or table.shape[1] != 768 or len(table) != len(t):
        raise SystemExit(f"--vit-head-text: {npy} is {table.shape} for {len(t)} instructions, not one row of 768 each. {fix}")
    row = dict(zip(t["instruction"].to_pylist(), t["row"].to_pylist()))
    have = [x for x in texts if 0 <= row.get(x, -1) < len(table)]
    if len(have) < len(texts):
        none = sorted(set(texts) - set(have))
        msg = (f"--vit-head-text: {len(none):,} of {frames.source}'s {len(texts):,} instructions have no cached embedding in "
               f"{npy.parent}, e.g. {none[0]!r}")
        if not smoke:
            raise SystemExit(f"{msg}. {fix}")
        print(f"WARNING {msg}; their samples get the null vector (--smoke)", flush=True)
    emb = np.array(table[[row[x] for x in have]], np.float32).reshape(-1, 768)      # only the rows this split shows
    if not np.isfinite(emb).all():
        raise SystemExit(f"--vit-head-text: {npy} holds numbers that are not finite. {fix}")
    return emb, {x: k for k, x in enumerate(have)}


def mismatched_line(source: str, split: str, episodes: int, rows: int) -> str:
    return f"{source} ({split}): {episodes:,} episodes ({rows:,} frames) left out, their instruction does not match their video"


class V2Frames:
    """Every grid row of one packed source's episodes in a split, as one flat list of samples.

    source:  a name in sources.SOURCES (not "bridge": Bridge stays v1's BridgeFrames)
    split:   "train" or "val"
    root:    the store root (default $OPI_DATA/datasets/v2)
    prev:    optional {episode: previous episode} for chains: past frames that fall before an
             episode's start come from the end of its predecessor
    labels:  community sets only: "off", "drop" or "strict" (sources.label_mode; default
             $OPI_V2_LABELS, else "drop"): episodes whose instruction is unusable are left out
    options: load_options.LoadOptions (default: from the environment, the quality filters on)
    state_clip, action_clip: where the scaled arm state and actions are clipped (Normaliser)
    mismatched: {episode: instruction} (reason_ends.mismatched): episodes left out because the reasoning labeller saw that
             the instruction does not match the video
    """

    def __init__(self, source: str, split: str = "train", root=None, normalise: bool = True,
                 chunk_len: int = CHUNK, past_seconds=PAST_SECONDS, future_seconds=None,
                 prev: dict[int, int] | None = None, labels: str | None = None, options: LoadOptions | None = None,
                 state_clip: float = STATE_CLIP, action_clip: float = ACTION_CLIP, mismatched: dict[int, str] | None = None):
        root = Path(root if root is not None else store_root())
        self.opts = (options if options is not None else LoadOptions.from_env()).resolved(root)
        self.quality_problems: list[str] = []         # filters that could not run here (train.py refuses to start)
        if future_seconds is None:                    # human video has its own (sources.HUMAN_SECONDS)
            future_seconds = SOURCES[source].future_seconds or self.opts.video_seconds
            if len(future_seconds) != len(self.opts.video_seconds):
                raise RuntimeError(f"{source} has {len(future_seconds)} video targets, the run {len(self.opts.video_seconds)} "
                                   "(OPI_V2_VIDEO_SECONDS): one batch needs the same number")
        self.action_clip, self.action_stats, self.key_stats = float(action_clip), None, {}      # fast_settings, key_stats
        self.rel_scale: dict | None = None            # {stats key: [5]}: the scale of SO-100's relative targets, in the set's own units
        self.arm_ranges: dict = {}                    # so100_ranges of its sets, under one scale in degrees
        self.dir = root / source
        if source in MANIFEST_LAST:
            store_manifest.check(self.dir)
        self.info = json.load(open(H.meta_file(self.dir, "info.json")))
        emb = self.info["embodiment"]
        if (self.info.get("gripper_state"), self.info.get("gripper_action")) != (GRIPPER_STATE[emb], GRIPPER_ACTION[emb]):
            # A store packed before a change of the gripper conversion (Taco Play's state gripper,
            # 21 December): its numbers mean something else; pack it again (and run stats_v2.py).
            raise RuntimeError(f"{self.dir} was packed with gripper {self.info.get('gripper_state')}/"
                               f"{self.info.get('gripper_action')}, the code now gives {GRIPPER_STATE[emb]}/"
                               f"{GRIPPER_ACTION[emb]}: pack {source} again")
        if self.info.get("converter", 1) != CONVERTER.get(source, 1):
            raise RuntimeError(f"{self.dir} was packed by converter {self.info.get('converter', 1)} of {source}, the code now has "
                               f"{CONVERTER.get(source, 1)} (convert.CONVERTER)" + (": run fix_bcz.py on it" if source == "bc_z" else ""))
        self.source, self.chunk_len, self.normalise = source, chunk_len, normalise
        self.embodiment_id = EMBODIMENTS[self.info["embodiment"]]
        self.horizon = int(self.info["horizon"])
        self.dim_mask = np.array(self.info["dim_mask"], bool)
        et = pq.read_table(self.dir / "meta" / "episodes.parquet")
        if SOURCES[source].kind == "community":
            # A store packed before the camera check (21 December) holds the wrist view of some sets and
            # sets the manifest now leaves out: pack it again. (Sets the manifest does not list pass.)
            src = SOURCES[source]
            keep = {r["set"]: r["keep"] for r in manifest_rows(source, keep_only=False)}
            cams = et["camera"].to_pylist() if "camera" in et.column_names else [src.camera] * len(et)
            stale = sorted({st for st, c in zip(et["set"].to_pylist(), cams)
                            if st in keep and (keep[st] != "yes" or c != set_camera(src, st))})
            if stale:
                raise RuntimeError(f"{self.dir}: {len(stale)} sets (first: {stale[0]}) were packed from a camera or a "
                                   f"set the manifest no longer uses: pack {source} again")
        self.role = self.info.get("role", SOURCES[source].role)
        self.video_only = self.role == VIDEO_ONLY      # human video: the video loss and nothing else
        self.human_pose = self.role == HUMAN_POSE      # human video with tracked hands: the action losses too
        if SOURCES[source].role == HUMAN_POSE and not self.human_pose:
            self.quality_problems.append(f"{source}: its store has no hand poses yet (role {self.role}): it trains the video loss only")
            print(f"{source} ({split}): WARNING {self.quality_problems[-1]}", flush=True)
        self.family = self.info.get("family", SOURCES[source].key_family)
        # soar and the paired sources: no policy or video target at all
        self.value_only = value_only(source, self.info)
        # Whether the store says that its subtasks are steps people wrote for the policy to learn (info.json: "step_texts": true).
        # Only that word counts, never the columns alone: yam_abc and fineart have them too, and stay without steps.
        self.robot_steps = self.info.get("step_texts") is True and self.role == "bc" and not self.value_only
        self.domain = self.info.get("domain", SOURCES[source].domain)   # v2.OutcomeBalance: real, sim, <x>_paired
        if self.domain != SOURCES[source].domain:      # a store packed before its source had a domain of its own
            print(f"{source} ({split}): WARNING its info.json says domain {self.domain}; {SOURCES[source].domain} is used "
                  "(correct the store's meta/info.json)", flush=True)
            self.domain = SOURCES[source].domain
        self.no_video = self.value_only or bool(self.info.get("sim_data", False))   # nor from simulator pictures
        packed = dict(zip(et["episode"].to_pylist(), et["n_rows"].to_pylist()))
        sets = dict(zip(et["episode"].to_pylist(), et["set"].to_pylist())) if SOURCES[source].kind == "community" and "set" in et.column_names else None
        et = self._drop_mismatched(et, mismatched, split)
        et = self._episode_fixes(et, split)
        all_eps = et = self._listed_faults(self._drop_junk(et, split), packed, split, sets)
        et = et.filter(pc.equal(et["split"], split)).sort_by("episode")
        et = self._deny_done(et, all_eps, split)
        et = self._set_rules(et, split)
        self.label_drops: dict[str, int] = {}
        if SOURCES[source].kind == "community" and label_mode(labels) != "off" and len(et):
            why = [label_dropped(t, st, labels) for t, st in zip(et["instruction"].to_pylist(), et["set"].to_pylist())]
            why = [None if w == "template" and st in self.sets_text_ok else w for w, st in zip(why, et["set"].to_pylist())]
            for w in why:
                if w:
                    self.label_drops[w] = self.label_drops.get(w, 0) + 1
            et = et.filter(pa.array([w is None for w in why]))
            if self.label_drops:
                print(f"{source} ({split}): {sum(self.label_drops.values())} episodes left out for their instruction "
                      f"({', '.join(f'{k} {v}' for k, v in sorted(self.label_drops.items()))})", flush=True)
        et = self._calibration(et, split)
        et, self.trims = self._filter_lists(et, split)
        for e, k in self.stale_start.items():         # pictures from before the scene reset: cut, with or without OPI_V2_TRIM
            a, b = self.trims.get(e, (0, 0))
            self.trims[e] = (max(a, k), b)
        if len(et) == 0:
            raise EmptySplit(f"{self.dir}: no {split} episodes")
        eps = et["episode"].to_numpy().tolist()
        col = lambda name: dict(zip(eps, et[name].to_pylist()))
        self.instructions, stats_key, self.tag = col("instructions"), col("stats_key"), col("tag")
        self.stats_key = stats_key
        if self.opts.tags == "split":                 # one tag per source and rate (sources.SPLIT_TAGS)
            robot = col("robot") if "robot" in et.column_names else {}
            self.tag = {e: tag_of(source, robot.get(e) or "", split=True) for e in eps}
        # The chunk steps FAST encodes: all 8, or with OPI_V2_FAST_STEPS=valid only the source's own
        # horizon (Fractal: 5 steps of 0.33 s; the rest are padding the flow loss already skips).
        self.fast_steps = self.horizon if self.opts.fast_steps == "valid" else self.chunk_len
        fps, step = col("fps"), col("step")
        # Stores packed before 21 December have no success column: every episode was a success then.
        self.success = col("success") if "success" in et.column_names else {e: True for e in eps}
        # Episodes without value data (value None; the policy trains on them as on any demonstration). ArmnetBench's wins are 515
        # rollouts of policies and 400 of a person's own demonstrations, its failures all policies: a person's motion alone
        # would say "win" (AUROC 0.99 from 5 s of it), so a person's wins say nothing to the value expert. build_mix adds the
        # wins of a task nobody failed at (one_sided).
        # Only a person's wins: a failure a person drove would count as a demonstration once unrated, so it is a problem train.py
        # stops on (none in today's stores).
        self.unrated = set()
        if self.has_by_hand(all_eps, split):
            by_hand = {e for e, p in zip(eps, et["policy_type"].to_pylist()) if p == BY_HAND}
            failed = sorted(e for e in by_hand if not self.success.get(e, True))
            if failed:
                self.quality_problems.append(f"{self.source}: {len(failed):,} failed episodes driven by a person (policy_type "
                                             f"\"{BY_HAND}\", e.g. {failed[:3]}) would train the policy as demonstrations")
                print(f"{self.source} ({split}): WARNING {self.quality_problems[-1]}", flush=True)
            self.unrated = by_hand - set(failed)
        # A paired store's rated episodes of the other split, for one_sided: {episode: (won, task, scene, pair)}. Only in a run that asks for one of
        # sources.ON_REQUEST: every other run keeps its validation frames, and with them its mix cache (mix_cache_same.json).
        if split != "train" and self.domain.endswith("_paired") and requested():
            rest = all_eps.filter(pc.not_equal(all_eps["split"], split))
            have = lambda name, none: rest[name].to_pylist() if name in rest.column_names else [none] * len(rest)
            self.elsewhere = {e: (bool(ok), _task(t[0] if t else ""), scene, pair) for e, ok, t, scene, pair, who in zip(
                have("episode", None), have("success", True), have("instructions", ()), have("match_group", None), have("pair", None), have("policy_type", None))
                if not (ok and who == BY_HAND)}
        # The robot and scene an episode is compared within (soar, the paired sets), and the pair it belongs to; every group
        # and every pair holds both outcomes.
        self.match_group = col("match_group") if "match_group" in et.column_names else {}
        self.pair = col("pair") if "pair" in et.column_names else {}
        # What a store's wins and failures were matched on, one for one, beside the task (raiden_paired: the length). One episode less, from a
        # filter list say, and the length begins to tell the outcome again, so that is an error and not a warning (build_mix: unless the mix does not
        # ask for the store).
        self.matched: tuple = ()
        if "length_bin" in et.column_names:
            self.matched = ("length",)
            cells = [f"{_task(t)}, length bin {b}" for t, b in zip(et["instruction"].to_pylist(), et["length_bin"].to_pylist())]
            check_even(f"{source} ({split})", cells, [not self.success[e] for e in eps])

        parts = []
        self.wrist_keys = wrist_views(source)
        two = len(self.wrist_keys) == 2
        wdir = self.dir / WRIST_DIR
        if two and (self.dir / "meta" / "wrist.json").exists():
            layout = json.loads((self.dir / "meta" / "wrist.json").read_text()).get("layout", "")
            if WP.STITCHED_LAYOUT not in layout:
                raise RuntimeError(f"{self.dir}/wrist: a two-arm store's old sidecar should hold both views side by side, its "
                                   f"meta/wrist.json says {layout!r}")
        self.wrist_missing, self.wrist_shards = 0, 0     # data rows the sidecar does not list; shards with one
        self.stitched_shards: list[int] = []             # two-arm shards read from the old stitched pictures
        self.wristless_shards: list[int] = []            # two-arm shards with neither a whole pair nor a stitched picture
        self.stitched_dead: np.ndarray | None = None     # [episodes, 2]: probe_stitched()
        paired = two and WP.finished(self.dir)
        keep_eps = pa.array(eps)

        def read(shard):
            t = pq.read_table(self.dir / "data" / f"shard-{shard:04d}.parquet",
                              columns=["episode", "row", "state", "action", "jpeg_offset", "jpeg_size"])
            # the wrist sidecar, joined on (episode, row as packed) before the episode filter, the sort
            # and OPI_V2_TRIM (which renumbers rows)
            pair = two and WP.ready(self.dir, shard)
            if paired and not pair:
                return shard
            if pair:
                has, stitched, miss = True, False, 0
                for side in WP.SIDES:
                    t, m = join_wrist(t, read_wrist(self.dir / WP.DIRS[side], shard), f"_{side}")
                    miss = max(miss, m)
            else:
                w = read_wrist(wdir, shard) if wdir.is_dir() else None
                has, stitched = w is not None, two and w is not None
                for sfx in ("_left", "_right") if two else ("",):    # stitched: both views are in the same picture
                    t, miss = join_wrist(t, w, sfx)
            if self.human_pose:
                p = H.read_sidecar(self.dir, shard)
                if p is None or not (p["episode"].equals(t["episode"]) and p["row"].equals(t["row"])):
                    raise RuntimeError(f"{self.dir}: the pose sidecar of shard {shard} is missing or does not fit data/")
                for c in ("wrist", "head", "hand_ok"):
                    t = t.append_column(c, p[c])
            t = t.filter(pc.is_in(t["episode"], keep_eps))
            return t.append_column("shard", pa.array(np.full(len(t), shard, np.int16))), miss, has, stitched, shard

        # hundreds of small files: several at once, in order (one by one, a network disk takes minutes)
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(read, sorted(set(et["shard"].to_pylist()))))
            broken = [k for k in got if isinstance(k, int)]
            if broken:
                raise RuntimeError(f"{self.dir}: meta/wrist_pair.json says every shard has its wrist pair, but {len(broken)} of {len(got)} "
                                   f"do not: {'; '.join(WP.missing(self.dir, k) for k in broken[:5])}. Copy or pack them again (a store "
                                   "moved without all of wrist_left/ and wrist_right/?)")
            for t, miss, has, stitched, k in got:
                self.wrist_missing += miss if has else 0
                self.wrist_shards += has
                if stitched:
                    self.stitched_shards.append(k)
                elif two and not has:
                    self.wristless_shards.append(k)
                parts.append(t)
        t = pa.concat_tables(parts).sort_by([("episode", "ascending"), ("row", "ascending")])
        if source in MAIN_LATE:
            t = self._later_pictures(t, MAIN_LATE[source])
        shift = np.zeros(len(t), np.int32)
        if self.trims:
            # The idle ends filter_v2.py found: rows before trim_start and the last trim_end rows go,
            # and the rest is numbered from 0, so the trimmed episode is all the loader sees.
            ep_all, row_all = t["episode"].to_numpy(), t["row"].to_numpy()
            n_of = dict(zip(*np.unique(ep_all, return_counts=True)))
            ts = np.array([self.trims.get(int(e), (0, 0))[0] for e in ep_all])
            te = np.array([self.trims.get(int(e), (0, 0))[1] for e in ep_all])
            n = np.array([n_of[e] for e in ep_all])
            t = t.filter(pa.array((row_all >= ts) & (row_all < n - te)))
            shift = ts[(row_all >= ts) & (row_all < n - te)].astype(np.int32)
        vec = lambda name: t[name].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(len(t), -1).astype(np.float32)
        self.ep = t["episode"].to_numpy().astype(np.int32)
        self.stored_row = t["row"].to_numpy().astype(np.int32)         # the row as packed (before any trim)
        self.frame = self.stored_row - shift
        self.state, self.action = vec("state"), vec("action")
        if self.human_pose:                           # data/ holds zeros: the numbers come from the sidecar
            self.wrist_pose, self.head, self.hand_ok = vec("wrist"), vec("head"), vec("hand_ok") > 0
            seen = np.repeat(self.hand_ok, 7, 1) & self.dim_mask
            self.state = np.where(seen, H.in_head(self.wrist_pose, self.head, H.facing(self.head)), 0).astype(np.float32)
            self.action = self.state                  # targets depend on the chunk's first row: chunk() makes them
        self.shard = t["shard"].to_numpy()
        self.offset = t["jpeg_offset"].to_numpy()
        self.size = t["jpeg_size"].to_numpy()
        # [rows, cameras]: one column, or the left and the right wrist's
        cams = lambda name: np.stack([t[name + x].to_numpy(zero_copy_only=False) for x in (("_left", "_right") if two else ("",))], 1)
        self.wrist_offset, self.wrist_size = cams("wrist_offset"), cams("wrist_size")
        self.wrist_ok = (self.wrist_offset >= 0) & (self.wrist_size > 0) & ~(cams("wrist_std") < WRIST_BLANK_STD)
        if "set" in et.column_names:
            deny = [e for e, st in zip(et["episode"].to_pylist(), et["set"].to_pylist()) if WRIST_DENY_SET.search(st or "")]
            if deny:
                self.wrist_ok &= ~np.isin(self.ep, np.asarray(deny, dtype=self.ep.dtype))[:, None]   # [rows, cameras]
        if self.no_wrist:                             # a frozen picture, or one of the scene (episode_faults.csv)
            self.wrist_ok &= ~np.isin(self.ep, np.asarray(sorted(self.no_wrist), dtype=self.ep.dtype))[:, None]
        if source in WRIST_DENY_SOURCE:
            self.wrist_ok[:] = False
        self.wrist_store = ShardStore(wdir) if wdir.is_dir() else None
        self.wrist_pair_store = [ShardStore(self.dir / WP.DIRS[s]) for s in WP.SIDES] if two else []
        self.stitched = np.isin(self.shard, np.asarray(self.stitched_shards, self.shard.dtype)) if self.stitched_shards else None
        self.stitched_rows = int((self.stitched & self.wrist_ok.any(1)).sum()) if self.stitched_shards else 0
        self.stitched_hidden = 0                      # rows that lose their stitched views (OPI_V2_HIDE_STITCHED_WRISTS)
        if self.opts.hide_stitched_wrists and self.stitched_rows:
            self.wrist_ok &= ~self.stitched[:, None]
            self.stitched_hidden, self.stitched_rows = self.stitched_rows, 0
        if self.wrist_shards and self.wrist_missing:
            print(f"{source} ({split}): WARNING the wrist sidecar does not list {self.wrist_missing:,} data rows "
                  f"(of {self.wrist_shards} shards with one); they have no wrist view. Pack the sidecar again.", flush=True)
        starts = np.flatnonzero(np.r_[True, self.ep[1:] != self.ep[:-1]])
        lengths = np.diff(np.r_[starts, len(self.ep)])
        self.row_start = np.repeat(starts, lengths).astype(np.int64)
        self.row_len = np.repeat(lengths, lengths).astype(np.int32)
        if not (self.frame == np.arange(len(self.ep)) - self.row_start).all():
            raise ValueError(f"{self.dir}: rows are not 0..n-1 in order")
        if set(np.unique(self.ep).tolist()) != set(eps):
            raise ValueError(f"{self.dir}: some {split} episodes have no rows")
        self.ep_start = dict(zip(self.ep[starts].tolist(), starts.tolist()))
        self.ep_len = dict(zip(self.ep[starts].tolist(), lengths.tolist()))

        # The grid rate of each episode (rows per second): 5, or 3 for Fractal. Past frames are whole
        # seconds back in real time, so 5 rows per second back at 5 Hz and 3 at 3 Hz.
        if self.human_pose:
            self.hands = H.full_rows(self.hand_ok, self.row_start, self.row_start + self.row_len - 1, self.chunk_len)
            some = lambda c: {e: v or [] for e, v in col(c).items()} if c in et.column_names else {}
            self.step_rows, self.step_texts = some("subtask_rows"), some("subtasks")
            self._drop_off_steps(split)
        elif self.robot_steps:
            self._load_steps(et, split)
        self.fps = {e: float(fps[e]) / int(step[e]) for e in eps}
        self.past_seconds = np.array(sorted(past_seconds, reverse=True), np.float32)        # 5, 4, 3, 2, 1
        self.past_rows = {e: np.round(self.past_seconds * v).astype(np.int64) for e, v in self.fps.items()}
        # Video targets: future_seconds later in real time, at each episode's own grid rate (Fractal's
        # 3 Hz included); $OPI_V2_VIDEO_SECONDS sets them (default 0.8 and 1.6 s, Bridge's t + 4 and t + 8).
        self.future_seconds = np.array(future_seconds, np.float32)
        self.future_rows = {e: np.round(np.array(future_seconds) * v).astype(np.int64) for e, v in self.fps.items()}
        self.prev = prev or {}
        self.store = ShardStore(self.dir / "frames")
        self.task = {e: _task(t[0] if t else "") for e, t in self.instructions.items()}
        self.t_ref = self._reference_times(all_eps)
        self._several = None                          # other_instruction: whether there is another task at all
        self.paraphrases = load_paraphrases(source)
        if self.paraphrases:
            have = sum(any(t in self.paraphrases for t in texts) for texts in self.instructions.values())
            print(f"{source} ({split}): paraphrases for the instructions of {100 * have / len(eps):.1f}% of episodes; a training "
                  f"draw takes one with probability {PARAPHRASE_P:g}", flush=True)
        self.sample_rows = None                       # the rows samples come from (None: every row)
        self.norm_of = {}
        if normalise and not self.video_only:
            stats = json.load(open(H.meta_file(self.dir, "stats.json")))
            if emb in RELATIVE and "relative" not in stats:
                raise RuntimeError(f"{self.dir}: no statistics of the relative targets: run stats_v2.py on {source} again")
            if SOURCES[source].stats_from and stats.get("stats_from") != SOURCES[source].stats_from:
                print(f"{source}: WARNING statistics are its own, not {SOURCES[source].stats_from}'s; the value "
                      "expert may tell its failures by their scaling. Run stats_v2.py again.", flush=True)
            self.key_stats = fast_record.key_hashes(stats)
            turn = self.calib_turn
            norms = {k: Normaliser(stats, k, turn.get(k, ()), state_clip, action_clip, self.opts.action_scale) for k in set(stats_key.values())}
            if self.opts.so100_relative and self.info["embodiment"] == "so100":
                how = self.opts.so100_scale
                if how == "range":
                    raise ValueError(NO_RANGE)
                # In degrees: for every entry of stats.json, not only the sets that are left here. The FAST record hashes them, and the
                # refit does not know which episodes the reasoning labels leave out (mismatched), so it may see a set more.
                rel = self.rel_scale = (self._relative_scale(split, labels, norms) if how == "symmetric" else
                                        {k: hi.tolist() for k, (_, hi) in so100_relative_scales(
                                            how, self.dir, stats, [*stats["keys"], *stats.get("fallback", {})], self.opts.calib).items()})
                for k, nm in norms.items():
                    use_scale(nm, rel.get(k, rel.get("")))
                if how != "symmetric":
                    self.arm_ranges = so100_ranges(source, stats, sorted(norms), self.opts.calib, turn)
                print(f"{source} ({split}): SO-100 arm targets relative to the state, "
                      + (f"-m ... m, {sum(k in rel for k in norms)} of {len(norms)} sets with their own m" if how == "symmetric" else
                         f"one scale on all {len(norms)} sets: {how} degrees ({sum(so100_percent(self.opts.calib, source, k, stats) for k in norms)} of them "
                         "turned into degrees from -100 ... 100)"), flush=True)
            self.action_stats = fast_record.stats_hash(stats, self.rel_scale)
            self.norm_of = {e: norms[k] for e, k in stats_key.items()}
            if SOURCES[source].turn:
                print(f"{source} ({split}): slots {list(SOURCES[source].turn)} turned over (shoulder_lift counts the other way "
                      "on this set)", flush=True)
        self.turns_mended = self._mend_turns(split)
        # Half-weight sets (_set_rules): samples start at every other row of theirs, so they get half the
        # draws per row; the skipped rows still serve as past frames and targets, and the TD partner (4 rows
        # on) is a sampled row too.
        full = None
        if self.sets_half:
            half = [e for e, st in col("set").items() if st in self.sets_half]
            full = ~np.isin(self.ep, np.asarray(half, self.ep.dtype)) | (self.frame % 2 == 0)
            self.sample_rows = np.flatnonzero(full)
        cut = self._skipped_chunks(et)
        if cut is not None:
            full = ~cut if full is None else full & ~cut
            self.sample_rows = np.flatnonzero(full)
            print(f"{source} ({split}): {100 * cut.mean():.1f}% of rows start a chunk that touches a segment marked as not "
                  "to be trained on and are not sampled", flush=True)
        less = self._unlabelled(et)
        if less is not None:
            full = less if full is None else full & less
            self.sample_rows = np.flatnonzero(full)
            print(f"{source} ({split}): {100 * (1 - less.mean()):.1f}% of rows not sampled: episodes without subtask labels "
                  f"count {self.opts.unlabelled:g}", flush=True)
        # The same rule on wins and failures: thinned only where the episode is a success, V would meet the still
        # rows of failures alone and could tell the outcome by stillness. Human video has no arm to be still.
        if self.human_pose:                           # a hand to follow, a whole chunk, video targets inside the clip
            ahead = np.array([self.future_rows[int(e)].max() for e in self.ep[starts]])
            use = self.hands.any(1) & (self.frame + np.repeat(ahead, lengths) < self.row_len)
            still = self.still_hands(self.opts.idle) if self.opts.idle > 0 else np.zeros(len(use), bool)
            self.sample_rows = np.flatnonzero(use & ~still)
            print(f"{source} ({split}): {100 * use.mean():.1f}% of rows have a hand tracked over the whole chunk "
                  f"({100 * self.hands.all(1).mean():.1f}% both), {100 * (use & still).mean():.1f}% are near still and not sampled", flush=True)
            if not len(self.sample_rows):
                raise EmptySplit(f"{self.dir}: no {split} row to train on")
        elif self.opts.idle > 0 and self.role != "video_only":
            still = self.still_chunks(self.opts.idle)
            self.sample_rows = np.flatnonzero(~still if full is None else ~still & full)
            print(f"{source} ({split}): {100 * still.mean():.1f}% of rows start a near-still chunk with no gripper "
                  f"change and are not sampled", flush=True)
        if self.video_only:                           # only rows whose video targets all lie inside the clip
            ahead = np.array([self.future_rows[int(e)].max() for e in self.ep[starts]])
            self.sample_rows = np.flatnonzero(self.frame + np.repeat(ahead, lengths) < self.row_len)
            if not len(self.sample_rows):
                raise EmptySplit(f"{self.dir}: every {split} clip is shorter than {self.future_seconds.max()} s")

    def _relative_scale(self, split, labels, norms, slots=(0, 1, 2, 3, 4), min_rows=500, seed=0) -> dict:
        """{stats key: [5]} (and "" for the rest: held-out people, small sets): the scale of target - state, the larger of
        |p01| and |p99|, so 0 is hold still and a turned joint keeps its scale. From the train episodes alone, after the
        filters, the calibration check and the trims, each joint turned as the model sees it before the sets are pooled.
        Every split, the FAST refit and the run get the same numbers: the episodes the reasoning labels leave out
        (mismatched), which the refit does not know, still count here. A failure source takes the scales of the set
        whose statistics it borrows (stats_from), or V could tell a failure by its scaling."""
        parent = SOURCES[self.source].stats_from
        if parent and not (self.dir.parent / parent / "meta" / "stats.json").exists():
            raise RuntimeError(f"{self.source} borrows the statistics of {parent}, which is not under {self.dir.parent}: with its "
                               "own relative scale the value expert could tell its episodes by their scaling")
        if parent:
            with contextlib.redirect_stdout(io.StringIO()):
                rel = V2Frames(parent, "train", root=self.dir.parent, chunk_len=self.chunk_len, labels=labels, options=self.opts).rel_scale
            return {"": rel.get(parent, rel[""])}
        key = (str(self.dir), repr(self.opts), label_mode(labels), self.chunk_len)
        if key not in _REL_SCALE and (split != "train" or self.mismatched_drops):
            with contextlib.redirect_stdout(io.StringIO()):
                V2Frames(self.source, "train", root=self.dir.parent, chunk_len=self.chunk_len, labels=labels, options=self.opts)
        if key in _REL_SCALE:
            return _REL_SCALE[key]
        rng, slots = np.random.default_rng(seed), list(slots)
        last, steps = self.row_start + self.row_len - 1, min(self.chunk_len, self.horizon)
        names = sorted(norms)
        num = {k: j for j, k in enumerate(names)}
        eps, inv = np.unique(self.ep, return_inverse=True)
        of = np.array([num[self.stats_key[int(e)]] for e in eps])[inv]
        order = np.argsort(of, kind="stable")
        out, pooled = {}, []
        for k, rows in zip(names, np.split(order, np.searchsorted(of[order], np.arange(1, len(names))))):
            if len(rows) > REL_ROWS:
                rows = rng.choice(rows, REL_ROWS, replace=False)
            valid = [(rows[rows + j <= last[rows]], j) for j in range(steps)]
            v = np.concatenate([(self.action[r + j] - self.state[r])[:, slots] for r, j in valid]).astype(np.float64)
            for t in norms[k].turn:
                v[:, slots.index(t)] *= -1
            pooled.append(v)
            if len(v) >= min_rows * steps:
                out[k] = v
        out[""] = np.concatenate(pooled)
        # rounded: the hash in the FAST record must not depend on the last bit of a percentile
        _REL_SCALE[key] = {k: [float(f"{x:.6g}") for x in np.abs(np.percentile(v, [1, 99], 0)).max(0)] for k, v in out.items()}
        return _REL_SCALE[key]

    def _drop_mismatched(self, et, mismatched, split):
        """The episode table (every split) without the mismatched episodes. One whose instruction here is not the label's
        stays: the labels were made for another packing of the store, and the number names another episode."""
        self.mismatched_drops = 0
        if not mismatched:
            return et
        here = zip(et["episode"].to_pylist(), et["instructions"].to_pylist())
        same = {e for e, ts in here if e in mismatched and _task(mismatched[e]) in {_task(t) for t in ts or []}}
        gone = pc.is_in(et["episode"], pa.array(sorted(same), et.schema.field("episode").type))
        cut = et.filter(pc.and_(gone, pc.equal(et["split"], split)))
        self.mismatched_drops = len(cut)
        print(mismatched_line(self.source, split, len(cut), sum(cut["n_rows"].to_pylist())), flush=True)
        if len(same) < len(mismatched):
            print(f"{self.source} ({split}): WARNING {len(mismatched) - len(same)} episodes labelled as not matching their "
                  "instruction have another one in this store, or are not in it: not left out", flush=True)
        return et.filter(pc.invert(gone))

    def _episode_fixes(self, et, split):
        """The episode table (every split) with the faults of single episodes put right (episode_fixes.py): some leave, some get
        their text back, some rows are marked as not to be trained on, and FineART's swapped wrist views are noted for wrist_images."""
        import episode_fixes as EF
        self.wrists_swapped = EF.swapped_wrists(self.source, et)
        here = set(et.filter(pc.equal(et["split"], split))["episode"].to_pylist())
        fixes = EF.listed().get(self.source, {})
        if fixes and "src_episode" in et.column_names:      # listed episodes whose number is here, whatever their instruction
            tasks = et["source_task"].to_pylist() if "source_task" in et.column_names else [""] * len(et)
            present = sum((str(t or ""), s) in fixes for t, s in zip(tasks, et["src_episode"].to_pylist()))
        else:
            present = 0
        et, done, lost = EF.apply(self.source, et)
        if self.wrists_swapped & here:
            done["left and right wrist view swapped back"] = self.wrists_swapped
        self.episode_fixes = {k: len(v & here) for k, v in sorted(done.items()) if v & here}
        if self.episode_fixes:
            print(f"{self.source} ({split}): episodes put right or left out (episode_fixes.py): "
                  + ", ".join(f"{k} {v:,}" for k, v in self.episode_fixes.items()), flush=True)
        if lost and (done or present):              # a store without any listed number (a part, a test store) says nothing
            print(f"{self.source} ({split}): WARNING {lost:,} episodes of {EF.FILE.name} are not in this store with the "
                  "instruction they were checked with (or left out before): nothing done to them", flush=True)
        if present and not done:                      # the numbers are here but no instruction fits: numbered another way
            self.quality_problems.append(f"{self.source}: {present:,} episodes listed in {EF.FILE.name} are in this store by number "
                                         "but none with the instruction it was checked with (numbered another way?): no fault would be put right")
            print(f"{self.source} ({split}): WARNING {self.quality_problems[-1]}", flush=True)
        if self.source == "fineart" and 0 < len(self.wrists_swapped) < len(EF.FINEART_SWAPPED_WRISTS):   # some but not all
            print(f"{self.source} ({split}): WARNING {len(self.wrists_swapped)} of the {len(EF.FINEART_SWAPPED_WRISTS)} episodes with "
                  "swapped wrist views are in this store", flush=True)
        return et

    def _load_steps(self, et, split):
        """The steps of a robot store that declares them (step_texts): subtask_rows and subtasks of episodes.parquet, a text from
        its packed row to the next one's. A step that only repeats the task says nothing and is taken for none."""
        if not {"subtask_rows", "subtasks"} <= set(et.column_names):
            raise ValueError(f"{self.dir}: info.json says step_texts, but episodes.parquet has no subtask_rows and subtasks")
        self.step_rows, self.step_texts = {}, {}
        for e, rows, texts in zip(*(et[c].to_pylist() for c in ("episode", "subtask_rows", "subtasks"))):
            rows, texts = rows or [], texts or []
            if len(rows) != len(texts) or any(b <= a for a, b in zip([-1, *rows], rows)):
                raise ValueError(f"{self.dir}: episode {e} has {len(texts)} step texts for the rows {rows[:6]}")
            own = {_task(t) for t in self.instructions[e]}
            self.step_rows[e], self.step_texts[e] = rows, ["" if _task(t or "") in own else t or "" for t in texts]
        have = sum(any(t.strip() for t in ts) for ts in self.step_texts.values())
        print(f"{self.source} ({split}): {have:,} of {len(self.step_texts):,} episodes have steps that people wrote; a draw writes the one of "
              "its row as its subtask", flush=True)

    def _drop_off_steps(self, split):
        """Human-1M's step texts that are about another thing than the episode's task (episode_fixes.steps_off_task) go: the
        episode is served with its task alone."""
        import episode_fixes as EF
        off = [e for e, ts in self.step_texts.items() if EF.steps_off_task(self.instructions[e][0] if self.instructions[e] else "", ts)
               ] if self.source.startswith("human1m") else []
        for e in off:
            self.step_rows[e], self.step_texts[e] = [], []
        self.off_steps = len(off)
        if off:
            print(f"{self.source} ({split}): {len(off):,} episodes keep their task but lose their step texts, which name nothing of it", flush=True)

    def has_by_hand(self, all_eps, split) -> bool:
        """Whether the store says which wins a person drove (policy_type), for a paired domain and BY_HAND_SOURCES. A BY_HAND_SOURCES store that does not,
        or that names nobody, is a problem train.py stops on: all its wins would count, and a person's motion would mean "win"."""
        if not self.domain.endswith("_paired") and self.source not in BY_HAND_SOURCES:
            return False
        there = "policy_type" in all_eps.column_names
        if self.source in BY_HAND_SOURCES and not (there and BY_HAND in set(all_eps["policy_type"].to_pylist())):
            self.quality_problems.append(f"{self.source}: " + (f"no episode has policy_type \"{BY_HAND}\"" if there else "its episodes.parquet has no policy_type")
                                         + ", so its demonstrations by a person count as wins against policies' failures (pack it again)")
            print(f"{self.source} ({split}): WARNING {self.quality_problems[-1]}", flush=True)
        return there

    def _drop_junk(self, et, split):
        """The episode table (every split) without the instructions that are not a task (junk_text.py: "no action", a keyboard mash);
        an episode leaves when it has no other one."""
        import junk_text
        self.junk_drops = 0
        if self.source not in junk_text.SOURCES or not len(et):
            return et
        texts = et["instructions"].to_pylist()
        some = {t for ts in texts for t in ts or [] if junk_text.junk(t)}
        if not some:
            return et
        left = [[t for t in ts or [] if t not in some] for ts in texts]
        keep = [bool(g) or not ts for g, ts in zip(left, texts)]
        here = [s == split for s in et["split"].to_pylist()]
        self.junk_drops = sum(h and not k for h, k in zip(here, keep))
        print(f"{self.source} ({split}): {self.junk_drops:,} episodes left out, their only instruction is not a task; one is taken off "
              f"{sum(h and k and len(g) < len(ts or []) for h, k, g, ts in zip(here, keep, left, texts)):,} more (junk_text.csv)", flush=True)
        first = [g[0] if g else t for g, t in zip(left, et["instruction"].to_pylist())]
        for c, v in (("instructions", left), ("instruction", first)):
            et = et.set_column(et.column_names.index(c), et.schema.field(c), pa.array(v, et.schema.field(c).type))
        return et.filter(pa.array(keep, pa.bool_()))

    def _listed_faults(self, et, packed, split, sets=None):
        """The episode table (every split) after episode_faults.py's lists, always on: listed episodes leave, listed phrases are taken
        off (the episode leaves with its last one), and bridge_ivy's unsure or unfinished texts leave. self.no_wrist and
        self.stale_start hold what __init__ does with the rows; self.fault_drops counts this split by fault. packed: {episode: n_rows} of
        the whole store, for the check that the lists' numbers mean this packing. sets: {episode: set} of the whole store too (community sets
        alone): a listed episode that _drop_mismatched or _drop_junk has already left out is still in the store, and is no unknown one."""
        eps = et["episode"].to_pylist()
        f = Faults(self.source, packed, sets)
        self.no_wrist, self.stale_start, self.fault_drops = f.no_wrist, {}, {}
        if f.unknown:
            self.quality_problems.append(f"{self.source}: {f.unknown:,} of the {f.listed:,} episodes in episode_faults.py's lists are not in this "
                                         "store, or have another length (another packing?): their faults stay in")
            print(f"{self.source} ({split}): WARNING {self.quality_problems[-1]}", flush=True)
        why = [f.drop.get(e) for e in eps]
        if "ivy_confidence" in et.column_names:
            why = [w or ("weak_label" if weak_label(c, x) else None)
                   for w, c, x in zip(why, et["ivy_completed"].to_pylist(), et["ivy_confidence"].to_pylist())]
        texts = et["instructions"].to_pylist()
        left = [[t for t in ts or [] if t not in f.phrases.get(e, ())] for e, ts in zip(eps, texts)]
        why = [w or ("bad_phrase" if ts and not g else None) for w, g, ts in zip(why, left, texts)]
        here = [s == split for s in et["split"].to_pylist()]
        for w, h in zip(why, here):
            if w and h:
                self.fault_drops[w] = self.fault_drops.get(w, 0) + 1
        self.phrase_drops = sum(h and not w and len(g) < len(ts or []) for h, w, g, ts in zip(here, why, left, texts))
        self.stale_start = {e: k for e, w in zip(eps, why) if not w and (k := f.stale.get(e))}
        if self.fault_drops or self.phrase_drops or self.stale_start or self.no_wrist:
            print(f"{self.source} ({split}): listed faults leave out {sum(self.fault_drops.values()):,} episodes"
                  + (f" ({', '.join(f'{k} {v:,}' for k, v in sorted(self.fault_drops.items()))})" if self.fault_drops else "")
                  + (f"; a phrase taken off {self.phrase_drops:,} more" if self.phrase_drops else "")
                  + f"; in every split {len(self.no_wrist):,} without their wrist view, {len(self.stale_start):,} without their first rows "
                    "(episode_faults.py)", flush=True)
        if self.phrase_drops or any(len(g) < len(ts or []) for g, ts in zip(left, texts)):
            first = [g[0] if g else t for g, t in zip(left, et["instruction"].to_pylist())]
            for c, v in (("instructions", left), ("instruction", first)):
                et = et.set_column(et.column_names.index(c), et.schema.field(c), pa.array(v, et.schema.field(c).type))
        return et.filter(pa.array([w is None for w in why], pa.bool_())) if any(why) else et

    @staticmethod
    def _later_pictures(t, late: int):
        """The rows (sorted, whole episodes) with the main picture of `late` rows later in the episode, its last row's at the end. State,
        action and wrist picture stay."""
        ep = t["episode"].to_numpy()
        last = np.r_[np.flatnonzero(ep[1:] != ep[:-1]), len(ep) - 1]
        at = np.minimum(np.arange(len(ep)) + late, last[np.searchsorted(last, np.arange(len(ep)))])
        for c in ("jpeg_offset", "jpeg_size"):
            t = t.set_column(t.column_names.index(c), t.schema.field(c), t[c].take(pa.array(at)))
        return t

    def _mend_turns(self, split) -> int:
        """Arm deltas whose roll, pitch and yaw are far larger than the turn they stand for: written small (convert.short_turns) on the
        embodiments whose action is a measured pose change; on WidowX the plain 2 pi jumps. A row stays as it is when the small numbers lose more
        to the Normaliser's clip, by over MEND_LOSS. Wins and failures alike. Returns the rows."""
        emb = self.info["embodiment"]
        if emb not in (*MEASURED_TURNS, "widowx_bridge") or self.video_only or not len(self.action):
            return 0
        was = self.action[:, 3:6]
        if emb == "widowx_bridge":
            new = np.where(np.abs(was) > np.pi, wrap(was), was)
        else:
            new = short_turns(self.state[:, 3:6], was)
            rows = np.flatnonzero((new != was).any(1))
            worse = rows[self._turn_left(rows, was, new) - self._turn_left(rows, was, was) > MEND_LOSS]
            new[worse] = was[worse]
        n = int((new != was).any(1).sum())
        if n:
            self.action[:, 3:6] = new
            print(f"{self.source} ({split}): {n:,} rows with a false turn in their arm action mended (convert.short_turns)", flush=True)
        return n

    def _turn_left(self, rows, true, turns) -> np.ndarray:
        """Per row, the angle between its turn in `true` and what `turns` comes to once scaled, clipped and scaled back (both roll, pitch and
        yaw changes of every row; 0 without statistics)."""
        left = np.zeros(len(rows))
        for n in {id(n): n for n in self.norm_of.values()}.values():
            at = np.flatnonzero([self.norm_of.get(e) is n for e in self.ep[rows].tolist()])
            r = rows[at]
            a = np.c_[self.action[r, :3], turns[r], self.action[r, 6:]]
            got = n.action_inverse(n.action(a, self.state[r]), self.state[r])[:, 3:6]
            left[at] = turn_angle(self.state[r, 3:6] + got, true[r] - got)
        return left

    def _deny_done(self, et, all_eps, split):
        """RoboArena rollouts scored as failures whose video shows the task done (ROBOARENA_DONE: Ivy's check,
        docs/pilots/2026-12-24-ivy-labels.md): they would teach V that a finished task is a failure, so they
        leave, always. The list names a rollout by its session and policy label, so it holds after a
        repack."""
        if self.source not in ("roboarena_fail", "roboarena_paired"):
            return et
        with open(ROBOARENA_DONE, newline="") as f:
            done = {(r["session"], r["policy_label"]) for r in csv.DictReader(f)}
        key = lambda t: (list(zip(t["session"].to_pylist(), t["policy_label"].to_pylist()))
                         if {"session", "policy_label"} <= set(t.column_names) else [None] * len(t))
        # roboarena_paired never packed them (paired.py), so there is nothing to miss
        lost = len(done - set(key(all_eps))) if self.source == "roboarena_fail" else 0
        if lost:
            self.quality_problems.append(f"{self.source}: {lost} of the {len(done)} rollouts in {ROBOARENA_DONE.name} are "
                                         "not in the store (they could not be left out)")
            print(f"{self.source} ({split}): WARNING {self.quality_problems[-1]}", flush=True)
        keep = [k not in done for k in key(et)]
        print(f"{self.source} ({split}): {len(keep) - sum(keep)} episodes left out, their task was done "
              f"({ROBOARENA_DONE.name})", flush=True)
        return et.filter(pa.array(keep, pa.bool_()))

    def _calibration(self, et, split):
        """so100_calib.py's verdicts ($OPI_V2_SO100_CALIB) on a community store: the sets marked flip
        get their slots (shoulder_lift, on a few elbow_flex too) turned over (self.calib_turn, used by the Normaliser).
        Every episode of a set marked bad (its targets do not lead to its states) leaves, and with
        $OPI_V2_SO100_UNSURE=drop (the default) of one marked unsure. self.calib counts what happened in this split."""
        self.calib_turn: dict[str, list[int]] = {}
        self.calib: dict[str, int] = {}
        if not self.opts.calib or SOURCES[self.source].kind != "community":
            return et
        if not Path(self.opts.calib).exists():
            self.quality_problems.append(f"{self.source}: no calibration check at {self.opts.calib} (run so100_calib.py)")
            print(f"{self.source} ({split}): WARNING {self.quality_problems[-1]}; every set kept as it is", flush=True)
            return et
        from so100_calib import outdated
        if outdated(self.opts.calib):
            self.quality_problems.append(f"{self.source}: {self.opts.calib} is from before 26 December, which turns 19 sets the wrong "
                                         "way and leaves out 10.9 good hours (run so100_calib.py again)")
            print(f"{self.source} ({split}): WARNING {self.quality_problems[-1]}", flush=True)
        self.calib_turn, verdict = community_turns(self.source, self.opts.calib)
        keys = et["stats_key"].to_pylist()
        sets = set(keys)
        unsure = {k for k in sets if verdict.get(k) == "unsure"}
        bad = {k for k in sets if verdict.get(k) == "bad"}
        drop = self.opts.so100_unsure == "drop"
        keep = [not (k in bad or drop and k in unsure) for k in keys]
        self.calib = dict(sets=len(sets), flip=sum(1 for k in sets if k in self.calib_turn), unsure_sets=len(unsure),
                          unsure_episodes=sum(k in unsure for k in keys) if drop else 0,
                          bad_sets=len(bad), bad_episodes=sum(k in bad for k in keys),
                          unknown=sum(1 for k in sets if k not in verdict))
        c = self.calib
        print(f"{self.source} ({split}): shoulder_lift turned over on {c['flip']} of {c['sets']} sets "
              f"({sum(2 in self.calib_turn.get(k, ()) for k in sets)} of them with elbow_flex); {c['bad_sets']} sets whose targets do not lead "
              f"to their states left out ({c['bad_episodes']:,} episodes); "
              + (f"{c['unsure_sets']} unsure sets left out ({c['unsure_episodes']:,} episodes)" if drop
                 else f"{c['unsure_sets']} unsure sets kept (OPI_V2_SO100_UNSURE=keep)")
              + f" ({self.opts.calib})", flush=True)
        if c["unknown"]:
            self.quality_problems.append(f"{self.source}: {c['unknown']} sets are not in {self.opts.calib}")
            print(f"{self.source} ({split}): WARNING {c['unknown']} sets are not in {self.opts.calib} (packed after "
                  "it was made?); they are kept as they are. Run so100_calib.py again.", flush=True)
        return et if all(keep) else et.filter(pa.array(keep, pa.bool_()))

    def _skipped_chunks(self, et):
        """bool per row, or None: the row's chunk (its horizon steps) touches a segment the store marks as not
        to be trained on (episodes.parquet skip_rows: packed rows a0, b0, a1, b1, ..., each [a, b); yam_abc's
        "mistake" segments, and what episode_fixes.py and a filter list add). Those rows are never drawn; they stay as past frames and in the episode's
        length, so the value expert's time to go is the true one."""
        if "skip_rows" not in et.column_names:
            return None
        cut = np.zeros(len(self.ep), bool)
        for e, r in zip(et["episode"].to_pylist(), et["skip_rows"].to_pylist()):
            if r:
                s = self.ep_start[e]
                row = self.stored_row[s: s + self.ep_len[e]]
                for a, b in zip(r[::2], r[1::2]):
                    cut[s: s + len(row)] |= (row > a - self.horizon) & (row < b)
        return cut if cut.any() else None

    def _unlabelled(self, et):
        """bool per row, or None (OPI_V2_UNLABELLED=1, or a store without has_subtasks): the rows to keep when
        episodes without subtask labels count less. Of each such episode every fourth row, from each of the
        four starts, stays or leaves together, so a kept row keeps its TD partner (VALUE_N = 4 rows on)."""
        x = self.opts.unlabelled
        if x >= 1 or "has_subtasks" not in et.column_names:
            return None
        keep = np.ones(len(self.ep), bool)
        for e, src, has in zip(*(et[c].to_pylist() for c in ("episode", "src_episode", "has_subtasks"))):
            if has is False:
                s = self.ep_start[e]
                row = self.stored_row[s: s + self.ep_len[e]]
                keep[s: s + len(row)] = (np.random.default_rng((20261224, int(src))).random(VALUE_N) < x)[row % VALUE_N]
        return keep

    def _filter_lists(self, et, split):
        """filter_v2.py's lists ($OPI_V2_FILTER): the episodes it marks keep=no leave (unless every
        reason is in $OPI_V2_FILTER_IGNORE), and with $OPI_V2_TRIM the idle ends of the rest are
        returned as {episode: (trim_start, trim_end)}."""
        self.filter_drops: dict[str, int] = {}
        if self.video_only or self.human_pose:        # the rules read robot motion; only EgoDex's known wrong texts leave
            keep = [self.source != "egodex" or not HUMAN_BAD_TEXT.search(t or "") for t in et["instruction"].to_pylist()]
            if not all(keep):
                self.filter_drops["wrong_text"] = len(keep) - sum(keep)
                print(f"{self.source}: {len(keep) - sum(keep):,} of {len(keep):,} clips left out for their instruction "
                      "(sources.HUMAN_BAD_TEXT)", flush=True)
            return et.filter(pa.array(keep, pa.bool_())), {}
        if not self.opts.filter_dir:
            return et, {}
        from filter_v2 import old_spike_rule, read_lists
        lists = read_lists(self.opts.filter_dir, self.source)
        if lists is None:
            self.quality_problems.append(f"{self.source}: no filter list in {self.opts.filter_dir} (run filter_v2.py)")
            print(f"{self.source}: WARNING no filter list in {self.opts.filter_dir}; every episode kept", flush=True)
            return et, {}
        turns, community = self.info["embodiment"] in MEASURED_TURNS and not self.value_only, SOURCES[self.source].kind == "community"
        if (turns or community) and old_spike_rule(self.opts.filter_dir, self.source, turns):
            self.quality_problems.append(f"{self.source}: its filter list is from before 26 December, " + (
                "when a small turn near pitch +-90 counted as a spike (1,369 good DROID episodes lost)" if turns else
                "when a validation episode could leave as the copy of a training one (so100_v2 keeps 150 of 163, so100_v3 467 of 509)")
                + ": run filter_v2.py again")
            print(f"{self.source} ({split}): WARNING {self.quality_problems[-1]}", flush=True)
        ign = self.opts.filter_ignore
        keep = []
        self.template_recovered = 0
        for e, st in zip(et["episode"].to_pylist(), et["set"].to_pylist() if self.sets_text_ok else [""] * len(et)):
            r = lists.get(int(e))
            why = [x for x in (r["reasons"] if r else []) if x not in ign and x.split("_", 1)[0] + "_*" not in ign]
            if why and st in self.sets_text_ok:       # the default text, checked against the video: it stays
                why = [x for x in why if x != "label_template"]
                self.template_recovered += not why
            for w in why:
                self.filter_drops[w] = self.filter_drops.get(w, 0) + 1
            keep.append(not why)
        n0 = len(et)
        new = sum(int(e) not in lists for e in et["episode"].to_pylist())
        if new:
            self.quality_problems.append(f"{self.source}: {new:,} of {n0:,} {split} episodes are not in the filter list (packed "
                                         "after it was made?)")
            print(f"{self.source}: WARNING {self.quality_problems[-1]}; they are kept. Run filter_v2.py again.", flush=True)
        et = et.filter(pa.array(keep, pa.bool_()))
        et = self._listed_skips(et, lists, split)
        trims = {}
        if self.opts.trim:
            trims = {e: (r["trim_start"], r["trim_end"]) for e, r in lists.items()
                     if r["trim_start"] or r["trim_end"]}
        print(f"{self.source} ({split}): filter lists keep {len(et):,} of {n0:,} episodes"
              + (f" ({', '.join(f'{k} {v}' for k, v in sorted(self.filter_drops.items()))})" if self.filter_drops else "")
              + (f"; {self.template_recovered:,} with the default text kept, their sets fit it" if self.template_recovered else "")
              + (f"; idle ends trimmed on {sum(1 for e in et['episode'].to_pylist() if e in trims):,}" if trims else ""),
              flush=True)
        return et, trims

    def _listed_skips(self, et, lists, split):
        """The episode table with the filter list's skip_rows (steps that the person did, human_steps.py) joined to its own, unless human_done is in
        $OPI_V2_FILTER_IGNORE. A list without any changes nothing."""
        eps = et["episode"].to_pylist()
        more = [lists.get(e, {}).get("skip_rows") or [] for e in eps] if "human_done" not in self.opts.filter_ignore else []
        if not any(more):
            return et
        has = "skip_rows" in et.column_names
        old = et["skip_rows"].to_pylist() if has else [None] * len(et)
        v = pa.array([[*(a or ()), *b] for a, b in zip(old, more)], et.schema.field("skip_rows").type if has else pa.list_(pa.int64()))
        print(f"{self.source} ({split}): {sum(map(bool, more)):,} episodes with steps that the person did; their rows are not drawn", flush=True)
        return et.set_column(et.column_names.index("skip_rows"), "skip_rows", v) if has else et.append_column("skip_rows", v)

    def _set_rules(self, et, split):
        """A community store without the sets and episodes whose packed camera has a fault (sources.camera_faulty; always), then
        so100_sets.py's per-set rules ($OPI_V2_SO100_SETS): every episode of a set marked drop leaves, the sets
        marked half go to self.sets_half (half the draws per row), and self.sets_text_ok holds the sets whose text was checked against the video, so that the recording
        tool's default text (label_template) no longer drops them."""
        self.sets_half, self.sets_text_ok, self.set_drops, self.camera_drops = frozenset(), frozenset(), 0, 0
        if SOURCES[self.source].kind != "community":
            return et
        from sources import camera_faulty
        sets = et["set"].to_pylist()
        bad = camera_faulty(self.source, sets, et["src_episode"].to_pylist())
        self.camera_drops = sum(bad)
        if self.camera_drops:
            print(f"{self.source} ({split}): {self.camera_drops:,} episodes left out, their packed camera is no good "
                  f"({', '.join(sorted({s for s, b in zip(sets, bad) if b}))}: so100_cameras.csv, sources.SWAPPED_EPISODES)", flush=True)
            et = et.filter(pa.array([not b for b in bad], pa.bool_()))
        from so100_sets import load_rules
        if not self.opts.so100_sets:
            if load_rules("ivy", self.source):
                print(f"{self.source} ({split}): WARNING no per-set text check (set OPI_V2_SO100_SETS=ivy)", flush=True)
            return et
        rules = load_rules(self.opts.so100_sets, self.source)
        names = et["set"].to_pylist()
        here = set(names)
        drop = {s for s in here if rules.get(s) == "drop"}
        self.sets_half = frozenset(s for s in here if rules.get(s) == "half")
        self.sets_text_ok = frozenset(s for s in here if rules.get(s) == "keep")
        keep = [s not in drop for s in names]
        self.set_drops = len(keep) - sum(keep)
        print(f"{self.source} ({split}): per-set text check leaves out {len(drop)} of {len(here)} sets ({self.set_drops:,} "
              f"episodes), half weight on {len(self.sets_half)}, not judged {sum(s not in rules for s in here)} "
              f"({self.opts.so100_sets})", flush=True)
        return et.filter(pa.array(keep, pa.bool_()))

    def _reference_times(self, all_eps) -> dict:
        """{episode: t_ref}, the typical length in seconds of a successful episode of the same task in
        this source's family (from every split, so train and val agree); a value-only store takes its
        family's successful episodes when that store is here (droid_fail from droid). With trims, the
        trimmed lengths (the family's from its own filter list). A person's wins in a paired domain are not among them."""
        by_hand = self.domain.endswith("_paired")

        def lengths(t, trims):
            sec = {}
            for r in t.select([c for c in ("episode", "n_rows", "fps", "step", "instruction", "success", "policy_type")
                               if c in t.column_names]).to_pylist():
                n = r["n_rows"] - sum(trims.get(r["episode"], (0, 0)))
                sec[r["episode"]] = ((n - 1) / (float(r["fps"]) / int(r["step"])), _task(r["instruction"]),
                                     bool(r.get("success", True)) and not (by_hand and r.get("policy_type") == BY_HAND))
            return sec
        own = lengths(all_eps, self.trims)
        ref = {}
        fam = self.dir.parent / self.family / "meta" / "episodes.parquet"
        if self.family != self.source and fam.exists():
            fam_trims = {}
            if self.opts.trim and self.opts.filter_dir:      # also when no episode of this store has an idle end
                from filter_v2 import read_lists
                fl = read_lists(self.opts.filter_dir, self.family) or {}
                fam_trims = {e: (r["trim_start"], r["trim_end"]) for e, r in fl.items()}
            ref = {("ref", e): v for e, v in lengths(pq.read_table(fam), fam_trims).items()}
        both = {**{("own", e): v for e, v in own.items()}, **ref}
        t = reference_times({k: v[0] for k, v in both.items()}, {k: v[1] for k, v in both.items()},
                            {k: v[2] for k, v in both.items()}, T_REF_MIN_EPISODES)
        return {e: t[("own", e)] for e in own}

    def still_chunks(self, scale: float = 1.0) -> np.ndarray:
        """bool per row: the chunk starting there is near still (the arm moves less than the IDLE_*
        thresholds times scale over its valid steps) and the gripper, commanded or measured, changes
        by less than IDLE_GRIP of its range. Those rows are left out of sampling with OPI_V2_IDLE."""
        N = len(self.ep)
        base = np.arange(N)
        end = self.row_start + self.row_len - 1
        S, A = self.state.astype(np.float64), self.action.astype(np.float64)
        joint = self.info.get("action") == "joint_abs"
        A[:, :3] *= getattr(SOURCES.get(getattr(self, "source", "")), "action_metres", 1.0)      # Taco Play commands units of 2 cm
        # each row's gripper range in raw units (1 where the source already gives 0 ... 1)
        eps, at = np.unique(self.ep, return_inverse=True)
        span_s, span_a = [], []
        for r in ROTATIONS.get(self.info.get("embodiment"), ()):      # positions in cm: 0.5 cm counts as 2 degrees (IDLE_POS)
            S[:, r - 3: r] *= IDLE_JOINT / (100 * IDLE_POS)
            A[:, r - 3: r] *= IDLE_JOINT / (100 * IDLE_POS)
        arm, G = arm_slots(self.dim_mask), gripper_slots(S.shape[1])      # both arms and both grippers of a two-arm robot
        for e in eps.tolist():
            n = self.norm_of.get(e)
            gs = [float(n.s_hi[g] - n.s_lo[g]) if n is not None and n.grip_s == "minmax" else 1.0 for g in G]
            ga = [float(n.a_hi[g] - n.a_lo[g]) if n is not None and n.grip_a == "minmax" else 1.0 for g in G]
            span_s.append(np.maximum(gs, 1e-6))
            span_a.append(np.maximum(ga, 1e-6))
        gs, ga = np.array(span_s)[at], np.array(span_a)[at]
        move, rot, grip, cmd = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
        for k in range(min(self.horizon, self.chunk_len)):
            j = np.minimum(base + k, end)
            grip = np.maximum(grip, np.maximum(np.abs(S[j][:, G] - S[:, G]) / gs, np.abs(A[j][:, G] - A[:, G]) / ga).max(1))
            if joint:
                # changes of the state and of the target (a servo's steady offset from its target is not motion)
                move = np.maximum(move, np.maximum(np.abs(S[j][:, arm] - S[:, arm]).max(1), np.abs(A[j][:, arm] - A[:, arm]).max(1)))
            else:
                move = np.maximum(move, np.linalg.norm(S[j, :3] - S[:, :3], axis=1))
                rot = np.maximum(rot, np.abs(wrap(S[j, 3:6] - S[:, 3:6])).max(1))
                cmd = cmd + np.where(base + k <= end, np.linalg.norm(A[j, :3], axis=1), 0.0)
        if joint:
            still = move < IDLE_JOINT * scale
        else:
            still = (move < IDLE_POS * scale) & (rot < IDLE_ROT * scale) & (cmd < IDLE_POS * scale)
        return still & (grip < IDLE_GRIP)

    def arm_parts(self) -> np.ndarray:
        """float [episodes, 2, 5], in the order of ep_start, for a two-arm robot with hand poses (convert.ROTATIONS; the jaw 0 = closed ...
        100 = open): what the left and the right arm do in the episode. Each of the first three is 1 or more when it makes the arm a used one:
          0  reach: the box around the hand's places, corner to corner, against ARM_CM, or its largest turn away from the
             first pose (the middle one of the first three) against ARM_DEG. However slow; a single bad reading does not count
          1  jaw: the longest time without a break that the jaw is over ARM_GRIP away from where it mostly is, against ARM_HELD
          2  hold: twice the share of the episode with the jaw not open (number 4), so at least half of it, whether the hand moves or
             not. The grasp is often in the episode before, since AgiBot's are single steps of a longer one: one hand holds the jar still
             while the other fills it. AgiBot parks its idle hands open (45 of 45 still hands with such a jaw held something)
        The last two are for the log: 3, where the jaw mostly is, and 4, the reading under which it is not open: ARM_LESS under the open one
        of this robot's arm, the middle of its episodes' largest readings (of those above 50; 100 without any).
        Measured poses only, from the tables in memory."""
        first = np.fromiter(self.ep_start.values(), np.int64)
        n = np.asarray(self.row_len)[first].astype(np.int64)
        at = np.repeat(np.arange(len(first)), n)      # the rows of an episode follow each other, in this order
        here, end = np.arange(len(at)), (first + n - 1)[at]
        k = max(1, int(round(ARM_HELD * float(np.median([self.fps[e] for e in self.ep_start])))))
        mid = np.minimum(np.maximum(here, first[at] + 1), end - 1)
        rows = [np.clip(mid + d, first[at], end) for d in (-1, 0, 1)]

        def calm(x):                                  # the middle one of three rows: a single bad reading does not count
            a, b, c = (x[r].astype(np.float64) for r in rows)
            return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))

        def angle(A, B):
            return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", A, B) - 1) / 2, -1, 1)))
        out = np.zeros((len(first), 2, 5))
        start = [np.minimum(first + d, first + n - 1) for d in (0, 1, 2)]
        for a, r in enumerate(ROTATIONS[self.info["embodiment"]]):
            box = [np.maximum.reduceat(x, first) - np.minimum.reduceat(x, first) for x in map(calm, self.state[:, r - 3: r].T)]
            pose = lambda x: rpy_to_matrix(np.radians(self.state[x, r: r + 3].astype(np.float64)))
            A, B, C = map(pose, start)
            ab, ac, bc = angle(A, B), angle(A, C), angle(B, C)
            zero = np.stack(start)[np.argmin([ab + ac, ab + bc, ac + bc], 0), np.arange(len(first))]       # one bad pose at the start is not it
            turn = np.empty(len(at))
            for b in range(0, len(at), 1 << 18):
                c = slice(b, b + (1 << 18))
                turn[c] = angle(pose(here[c]), pose(zero[at[c]]))
            out[:, a, 0] = np.maximum(np.linalg.norm(box, axis=0) / ARM_CM, np.maximum.reduceat(calm(turn), first) / ARM_DEG)
            g = self.state[:, r + 3].astype(np.float64)
            mostly = g[np.lexsort((g, at))][first + n // 2]
            stop = np.maximum.accumulate(np.where(np.abs(g - mostly[at]) > ARM_GRIP, -1, here))
            out[:, a, 1] = np.maximum.reduceat(here - np.maximum(stop, first[at] - 1), first) / k
            top = np.maximum.reduceat(calm(g), first)
            line = (np.median(top[top > 50]) if (top > 50).any() else 100.0) - ARM_LESS
            out[:, a, 2] = 2 * np.add.reduceat(g < line, first, dtype=np.int64) / n
            out[:, a, 3], out[:, a, 4] = mostly, line
        return out

    def arm_use(self) -> np.ndarray:
        """float [episodes, 2]: how much the left and the right arm do in the episode; 1 or more = the arm is used (arm_parts: it goes
        somewhere, moves its jaw or holds something)."""
        return self.arm_parts()[:, :, :3].max(2)

    def static_arm(self) -> dict[int, bool]:
        """{episode: one of the two arms (or both) is not used in it, by arm_use()}, for OPI_V2_AGIBOT_STATIC_WEIGHT."""
        return dict(zip(self.ep_start, (self.arm_use().min(1) < 1 - 1e-9).tolist()))

    def still_hands(self, scale: float = 1.0) -> np.ndarray:
        """still_chunks for tracked hands: bool per row, no hand of the chunk that starts there leaves IDLE_HAND_CM
        and IDLE_HAND_DEG times scale (in the world, so a turning head is no motion)."""
        N, moved = len(self.ep), np.zeros((len(self.ep), 2), bool)
        for h in (0, 1):
            rows = np.flatnonzero(self.hands[:, h])
            pos, R = self.wrist_pose[:, 7 * h: 7 * h + 3], H.rpy_to_matrix(np.radians(self.wrist_pose[:, 7 * h + 3: 7 * h + 6])).astype(np.float32)
            for k in range(1, self.chunk_len + 1):
                j = np.minimum(rows + k, N - 1)
                turn = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", R[j], R[rows]) - 1) / 2, -1, 1)))
                moved[rows, h] |= (np.linalg.norm(pos[j] - pos[rows], axis=1) > IDLE_HAND_CM * scale) | (turn > IDLE_HAND_DEG * scale)
        return ~moved.any(1)

    def sample_tag(self, i: int) -> str:
        """Row i's robot tag: its episode's, or for tracked hands the one that names the hands of its chunk."""
        t = HAND_TAGS.get(tuple(bool(x) for x in self.hands[i])) if self.human_pose else None
        return t or self.tag[int(self.ep[i])]

    def sample_dim_mask(self, i: int) -> np.ndarray:
        return self.dim_mask & np.repeat(self.hands[i], 7) if self.human_pose else self.dim_mask

    def tags_of(self, episodes) -> list[str]:
        """The robot tags of the samples of these episodes."""
        if self.human_pose:
            return sorted({HAND_TAGS[tuple(x)] for x in np.unique(self.hands[self.sample_rows], axis=0).tolist()})
        return sorted({self.tag[int(e)] for e in episodes})

    def shown_texts(self) -> list[str]:
        """Every instruction a draw of these episodes can show (the module's shown_texts)."""
        return shown_texts(self.instructions.values(), self.paraphrases, self.step_texts.values() if self.human_pose else ())

    def step_at(self, i: int) -> str:
        """The step text in force at row i ("" without one)."""
        ep = int(self.ep[i])
        rows = self.step_rows.get(ep) if self.human_pose or self.robot_steps else None
        k = int(np.searchsorted(rows, self.stored_row[i], side="right")) - 1 if rows else -1
        return (self.step_texts[ep][k] or "") if k >= 0 else ""

    def human_text(self, i: int, draw) -> tuple[str, dict | None]:
        """(instruction, reason) of a tracked-hands sample. With a step text at row i, half of the draws give the step
        itself as the instruction; the other half give the task and the step as the text to write, the
        "<subtask>" alone (subtask_only: there is no thinking or memory text to train). Without one, the task."""
        task, step = self.instructions[int(self.ep[i])][0], self.step_at(i)
        if not step:
            return task, None
        if draw is not None and np.random.default_rng((int(draw), STEP_STREAM)).random() < STEP_AS_TASK:
            return step, None
        return task, dict(role="task", subtask=step, subtask_only=True)

    def robot_step(self, i: int) -> dict | None:
        """The reason of a robot's sample in a store that declares its steps: the "<subtask>" alone, as for tracked hands. The step is
        never the instruction here: a robot's sample also has a value entry, whose return and TD partner are the whole task's."""
        step = self.step_at(i).strip()
        return dict(role="task", subtask=step, subtask_only=True) if step else None

    def importance_keep(self, ratio: float):
        """FrameSkip (frame_importance.py): (bool per row, kept at ratio r within each episode as loaded, its
        last chunk's worth of rows never (importance_tail), number of episodes without scores, which keep
        every row), or (None, 0) without meta/frame_importance.parquet."""
        import frame_importance as FI
        sc = FI.read_scores(self.dir / "meta" / FI.FILE)
        if sc is None:
            return None, 0
        return FI.keep_rows(sc, self.ep, self.stored_row, ratio, tail=self.importance_tail())

    def importance_tail(self) -> np.ndarray:
        """bool per row: the end of its episode, where the chunk (horizon rows) runs out. FrameSkip leaves
        these draws alone and never moves another one here."""
        import frame_importance as FI
        return FI.tail_rows(self.ep, self.horizon)

    def other_instruction(self, i: int, draw: int = 0, pick=None):
        """Another instruction of this source, for a wrong-instruction negative of row i (v2.V2Samples), or None. pick(g) gives
        a random row that training draws, by the generator g (None: any row)."""
        if self._several is None:
            self._several = len({t for t in self.task.values() if t}) > 1
        if not self._several:
            return None
        pick = pick or (lambda g: int(g.integers(len(self))))
        texts = self.instructions[int(self.ep[i])]
        own = {_task(x) for t in texts for x in (t, *self.paraphrases.get(t, ()))}
        return wrong_text.other_text(lambda g: int(self.ep[pick(g)]), self.unrated, self.shown, own, draw)

    def __len__(self):
        return len(self.ep)

    def image(self, i: int) -> np.ndarray:
        return self.store.image(int(self.shard[i]), int(self.offset[i]), int(self.size[i]))

    def has_wrist(self, i: int) -> bool:
        return bool(self.wrist_ok[i].any())

    def n_wrist(self, i: int) -> int:
        """How many wrist views row i has, from the tables alone; of a stitched picture without the cameras that
        probe_stitched() found dead."""
        ok = self.wrist_ok[i]
        if self.stitched_dead is not None and self.stitched[i] and ok.any():
            ok = ok & ~self.stitched_dead[int(np.searchsorted(self.stitched_eps, self.ep[i]))]
        return int(ok.sum())

    def probe_stitched(self):
        """Which halves of the old stitched pictures are dead, by episode, for n_wrist: the sidecar's table knows the whole
        picture's spread only. A camera that shows nothing a quarter and three quarters into the episode counts as dead.
        One picture an episode is read, a second one only if a half of the first is blank."""
        if self.stitched is None or self.stitched_dead is not None:
            return
        rows = np.flatnonzero(self.stitched & self.wrist_ok.any(1))
        self.stitched_eps, first, n = np.unique(self.ep[rows], return_index=True, return_counts=True)

        def dead(j):
            out = np.ones(2, bool)
            for q in (0.25, 0.75):
                i = int(rows[first[j] + int(q * (n[j] - 1))])
                im = self.wrist_store.image(int(self.shard[i]), int(self.wrist_offset[i, 0]), int(self.wrist_size[i, 0]))
                half = im.shape[1] // 2
                out &= [im[:, :half].std() < WRIST_BLANK_STD, im[:, half:].std() < WRIST_BLANK_STD]
                if not out.any():
                    break
            return out
        with ThreadPoolExecutor(8) as pool:
            self.stitched_dead = np.array(list(pool.map(dead, range(len(first)))), bool).reshape(-1, 2)

    def wrist_images(self, i: int) -> dict[str, np.ndarray]:
        """Row i's usable wrist views by sample key, in the model's order (_stored_wrists), left and right the other way round
        where the source had the two cameras swapped (episode_fixes.py)."""
        views = self._stored_wrists(i)
        if int(self.ep[i]) in self.wrists_swapped:
            views = {k: views[was] for k, was in zip(self.wrist_keys, self.wrist_keys[::-1]) if was in views}
        return views

    def _stored_wrists(self, i: int) -> dict[str, np.ndarray]:
        """Row i's usable wrist views as stored, by sample key (wrist_views), in the model's order; empty without any. A row
        of a stitched shard: the picture cut in two, each half stretched back, a near-blank half left out."""
        ok, shard = self.wrist_ok[i], int(self.shard[i])
        at = lambda c: (shard, int(self.wrist_offset[i, c]), int(self.wrist_size[i, c]))
        if not ok.any():
            return {}
        if self.stitched is not None and self.stitched[i]:
            halves = WP.split_stitched(self.wrist_store.image(*at(0)))
            return {k: im for k, im in zip(self.wrist_keys, halves) if im.std() >= WRIST_BLANK_STD}
        stores = self.wrist_pair_store or [self.wrist_store]
        return {k: stores[c].image(*at(c)) for c, k in enumerate(self.wrist_keys) if ok[c]}

    def wrist_share(self, rows=None, both: bool = False) -> float:
        """The share of rows (default every row) with a usable wrist view; both: with two of them."""
        ok = self.wrist_ok if rows is None else self.wrist_ok[rows]
        return float((ok.sum(1) >= (2 if both else 1)).mean()) if len(ok) else 0.0

    def stitched_share(self, rows=None) -> float:
        """The share of rows whose wrist views come out of an old stitched picture: 128 columns each, stretched."""
        if self.stitched is None:
            return 0.0
        at = self.stitched & self.wrist_ok.any(1)
        at = at if rows is None else at[rows]
        return float(at.mean()) if len(at) else 0.0

    def past(self, i: int):
        """The rows of the 5 past frames of sample i, oldest first, and whether each is valid."""
        ep, r = int(self.ep[i]), int(self.frame[i])
        k = self.past_rows[ep]
        back = r - k
        ok = back >= 0
        rows = self.row_start[i] + np.maximum(back, 0)
        p = self.prev.get(ep)
        if p is not None and p in self.ep_start:
            for j in np.flatnonzero(~ok):
                b = back[j] + self.ep_len[p]          # the same time, counted from the predecessor's end
                if b >= 0:
                    rows[j], ok[j] = self.ep_start[p] + b, True
        return rows, ok

    def norm_action(self, i: int, a):
        """Normalised actions of sample i (relative targets count from row i's state)."""
        n = self.norm_of.get(int(self.ep[i]))
        return n.action(a, self.state[i]) if n is not None else np.asarray(a, np.float32)

    def chunk(self, i: int):
        """The action chunk of sample i (normalised if the frames are) and its step mask."""
        s, L, r = int(self.row_start[i]), int(self.row_len[i]), int(self.frame[i])
        if self.human_pose:                           # the wrists' poses at the next 8 rows, in row i's head frame
            j = i + np.minimum(np.arange(1, self.chunk_len + 1), L - 1 - r)
            state, a, hands = H.serve(self.wrist_pose, self.head, self.hand_ok, i, j)
            n = self.norm_of.get(int(self.ep[i]))
            a = n.action(a, state) if n is not None else a
            ok = r + self.chunk_len < L and bool(hands.any())
            return np.where(self.sample_dim_mask(i), a, 0).astype(np.float32), np.full(self.chunk_len, ok)
        idx = np.arange(r, r + self.chunk_len)
        mask = (idx < L) & (np.arange(self.chunk_len) < self.horizon) & (not self.video_only)
        actions = self.action[s + np.minimum(idx, min(L - 1, r + self.horizon - 1))]          # a copy
        if self.info.get("action") != "joint_abs":      # past the end the arm stands still; an absolute target is held
            actions[np.ix_(idx >= L, arm_slots(np.ones(actions.shape[1], bool)))] = 0
        return np.asarray(self.norm_action(i, actions), np.float32), mask

    def __getitem__(self, key) -> dict:
        i, draw = (int(key[0]), int(key[1])) if isinstance(key, tuple) else (int(key), None)
        L, r, ep = int(self.row_len[i]), int(self.frame[i]), int(self.ep[i])
        actions, mask = self.chunk(i)
        state = self.state[i]
        norm = self.norm_of.get(ep)
        if norm is not None:
            state = norm.state(state)
        state_mask = self.sample_dim_mask(i).copy()
        if self.human_pose:
            state = np.where(state_mask, state, 0)
        p_drop = self.opts.dropout_for(self.source)
        if p_drop > 0 and draw is not None and np.random.default_rng((draw, 8181)).random() < p_drop:
            # state dropout (its own random stream): no state at all, and a mask that says so
            state, state_mask = np.zeros_like(self.state[i]), np.zeros_like(state_mask)
        rows, ok = self.past(i)
        reason = None
        if self.human_pose:
            text, reason = self.human_text(i, draw)
        else:
            text = self.shown(ep, draw)
            reason = self.robot_step(i)
        return dict(
            image=self.image(i),
            past_images=np.stack([self.image(int(j)) for j in rows]),
            past_valid=ok,
            past_seconds=self.past_seconds.copy(),
            state=np.asarray(state, np.float32),
            state_dim_mask=state_mask,
            actions=np.asarray(actions, np.float32),
            action_mask=mask,
            action_dim_mask=self.sample_dim_mask(i).copy(),
            instruction=text,
            reason=reason,
            embodiment=self.sample_tag(i),
            embodiment_id=self.embodiment_id,
            source=self.source,
            fps=self.fps[ep],
            time=r / self.fps[ep],
            episode=ep,
            frame=r,
            future_frames=np.minimum(r + self.future_rows[ep], L - 1),
            future_valid=r + self.future_rows[ep] <= L - 1,          # False: past the end, a clamped copy
            future_seconds=self.future_seconds.copy(),
            **({"future_images": self.future_images(i)} if self.opts.future_images else {}),
        )

    def shown(self, ep: int, draw: int | None = None) -> str:
        """The instruction a draw of episode ep shows, its own or, for a wrong-instruction negative, another episode's: one of
        its phrasings, by the draw number, or that one's paraphrase. Without a draw (validation) the first phrasing."""
        texts = self.instructions[ep]
        return texts[0] if draw is None else self.reworded(texts[draw % len(texts)], draw)

    def reworded(self, text: str, draw: int) -> str:
        """The instruction a training draw shows: with probability PARAPHRASE_P one of its paraphrases, if it
        has any. Only the shown text changes: the value task and its typical time (t_ref) go by the original."""
        other = self.paraphrases.get(text)
        if not other:
            return text
        g = np.random.default_rng((int(draw), PARAPHRASE_STREAM))
        return other[int(g.integers(len(other)))] if g.random() < PARAPHRASE_P else text

    def future_images(self, i: int) -> np.ndarray:
        """The video target frames of sample i, future_seconds later (clamped to the last row):
        uint8 [F, H, W, 3], as stored (not augmented)."""
        L, r, ep = int(self.row_len[i]), int(self.frame[i]), int(self.ep[i])
        return np.stack([self.image(int(self.row_start[i]) + int(f)) for f in np.minimum(r + self.future_rows[ep], L - 1)])


def bridge_still(f, scale: float = 1.0) -> np.ndarray:
    """V2Frames.still_chunks for v1's BridgeFrames: bool per row."""
    return V2Frames.still_chunks(SimpleNamespace(
        ep=f.ep, row_start=f.row_start, row_len=f.row_len, state=f.state[:, [0, 1, 2, 3, 4, 5, 7]], action=f.action,
        info={"action": "delta_eef"}, norm_of={}, horizon=f.chunk_len, chunk_len=f.chunk_len, dim_mask=np.ones(7, bool)), scale)


# The joints that roll the wrist, by embodiment, for sources with joint states (degrees; an SO-100 set may be in
# -100 ... 100 of the joint's range instead).
WRIST_ROLL = {"so100": (4,), "yam_bimanual": (5, 12), "aloha_bimanual": (5, 12), "r1lite_bimanual": (5, 12)}


def large_turns(f, rows, deg: float = 45.0, block: int = 1 << 18) -> np.ndarray:
    """bool per frame row in `rows`: within the chunk that starts there the wrist turns more than `deg` degrees away from
    where it was, by the measured state: the angle between the two hand orientations, or for a robot with joint states the
    change of its wrist-roll joint (either arm). f: a V2Frames or v1's BridgeFrames. Human video has none."""
    rows = np.asarray(rows, np.int64)
    out = np.zeros(len(rows), bool)
    if getattr(f, "video_only", False) or getattr(f, "human_pose", False):
        return out
    info = getattr(f, "info", {})
    kind = info.get("embodiment")
    roll = WRIST_ROLL.get(kind, ()) if info.get("action") == "joint_abs" and kind not in ROTATIONS else None
    slots, unit = (ROTATIONS[kind], np.pi / 180) if kind in ROTATIONS else ((3,), 1.0)
    steps = min(int(getattr(f, "horizon", f.chunk_len)), int(f.chunk_len))
    for a in range(0, len(rows), block):
        r = rows[a: a + block]
        end = np.asarray(f.row_start[r]) + np.asarray(f.row_len[r]) - 1
        big = np.zeros(len(r), bool)
        if roll is not None:
            here = np.asarray(f.state[r], np.float64)
            for k in range(1, steps + 1):
                there = np.asarray(f.state[np.minimum(r + k, end)], np.float64)
                for s in roll:
                    big |= np.abs(there[:, s] - here[:, s]) > deg
        else:
            for s in slots:
                R0 = rpy_to_matrix(np.asarray(f.state[r, s: s + 3], np.float64) * unit)
                for k in range(1, steps + 1):
                    R = rpy_to_matrix(np.asarray(f.state[np.minimum(r + k, end), s: s + 3], np.float64) * unit)
                    big |= (np.einsum("nij,nij->n", R0, R) - 1) / 2 < np.cos(np.radians(deg))
        out[a: a + block] = big
    return out


def wrist_turn(f, i: int, a) -> np.ndarray | None:
    """[steps, arms, axes] in degrees: how far the wrist has turned from frame row i after each step of the action chunk a, given
    in the store's own units; the length over the axes is the angle. For a hand pose the rotation vector of the turn (a
    delta's roll, pitch and yaw add up from the measured pose, as they were made), for joint targets the wrist-roll joint's change
    (large_turns measures the same from the states). None for human video and for a robot without a known wrist."""
    if getattr(f, "video_only", False) or getattr(f, "human_pose", False):
        return None
    info, a, here = getattr(f, "info", {}), np.asarray(a, np.float64), np.asarray(f.state[i], np.float64)
    kind = info.get("embodiment")
    if kind not in ROTATIONS and info.get("action") == "joint_abs":
        roll = list(WRIST_ROLL.get(kind, ()))
        return (a[:, roll] - here[roll])[:, :, None] if roll else None
    out = []
    for s in ROTATIONS.get(kind, (3,)):
        k = slice(s, s + 3)
        was, now = (np.radians(here[k]), np.radians(a[:, k])) if kind in ROTATIONS else (here[k], here[k] + np.cumsum(a[:, k], 0))
        out.append(np.degrees(_rotvec(rpy_to_matrix(now) @ rpy_to_matrix(was).T)))
    return np.stack(out, 1)


def chunk_turns(f, i: int, x) -> tuple[float, float, float] | None:
    """(the largest wrist turn of the recorded chunk at frame row i, that of the model's chunk x [steps, numbers] in its own units,
    both in degrees; the signed share of the recorded turn that x makes: their dot product over the recorded turn squared, for the
    arm and at the step where the recorded one is largest). None as in wrist_turn. f: a V2Frames or v1's BridgeFrames."""
    recorded = np.asarray(f.action[i: i + len(x)])
    x = np.asarray(x, np.float32)[:, : recorded.shape[1]]
    if hasattr(f, "norm_of"):
        n = f.norm_of.get(int(f.ep[i]))
        made = n.action_inverse(x, f.state[i]) if n is not None else x
    else:
        made = f.norm.action_inverse(x) if getattr(f, "norm", None) is not None else x
    t, p = wrist_turn(f, i, recorded), wrist_turn(f, i, made)
    if t is None:
        return None
    far = np.linalg.norm(t, axis=-1)
    at = np.unravel_index(int(far.argmax()), far.shape)
    return float(far[at]), float(np.linalg.norm(p, axis=-1).max()), float((p[at] * t[at]).sum() / max(far[at] ** 2, 1e-9))


def frame_rows_of(src, k) -> np.ndarray:
    """The frame rows of a source's samples k (a ReasonView's `rows` are its base's sample numbers)."""
    rows = getattr(src, "frame_rows", None)
    rows = getattr(src, "rows", None) if rows is None else rows
    return np.asarray(k, np.int64) if rows is None else np.asarray(rows)[k]


class TurnDraws:
    """train.py --turn-boost: chunks with a large wrist turn (large_turns) are drawn `boost` times as often as the others
    of their source. A draw (index, draw number) of a source in which a share s of the samples turns is replaced, with
    probability s (boost - 1) / (1 + s (boost - 1)), by a random turning sample of the same source, so every source keeps
    its share of the draws, and wins and failures follow one rule. The choice depends on the seed and the draw number
    only, so a resumed run draws the same. The new index names its row directly (V2Mix), so the TD partner is its own."""

    def __init__(self, mix, boost: float, deg: float, seed: int):
        self.mix, self.seed = mix, int(seed)
        self.turning = [np.zeros(0, np.int64) if getattr(s, "even", False) else        # MistakeView: its tasks would lose their balance
                        np.flatnonzero(large_turns(s.f, frame_rows_of(s, np.arange(len(s))), deg)) for s in mix.sets]
        w = [mix.row_weights.get(n) for n in mix.names]              # draw weights: the turning samples keep theirs
        self.cum = [None if v is None else np.cumsum(v[t], dtype=np.float64) for v, t in zip(w, self.turning)]
        x = np.array([len(t) / max(len(s), 1) if v is None else v[t].sum(dtype=np.float64) / v.sum(dtype=np.float64)
                      for t, s, v in zip(self.turning, mix.sets, w)]) * (float(boost) - 1)
        self.p = x / (1 + x)

    def __call__(self, i: int, draw: int) -> int:
        k, _ = self.mix.locate(int(i))
        g = np.random.default_rng((self.seed, 83, int(draw)))
        if g.random() >= self.p[k]:
            return int(i)
        t, c = self.turning[k], self.cum[k]
        at = g.integers(len(t)) if c is None else min(int(np.searchsorted(c, g.random() * c[-1], side="right")), len(t) - 1)
        return len(self.mix) + int(self.mix.raw[k]) + int(t[at])


class ThinnedBridge:
    """The model side's BridgeV2Source without its near-still chunks: OPI_V2_IDLE on Bridge, by the rule of
    every other source (V2Frames.still_chunks). Bridge's demonstrations share the WidowX with SOAR's
    failures; left whole, a still WidowX would nearly always be a success. Sample k is Bridge's row rows[k],
    as in a V2Source: the rows left out still serve as past frames, action steps and video targets, and a
    partner that falls on one is -1. Everything else is the base's."""

    def __init__(self, base, scale: float = 1.0):
        self.base = base
        still = bridge_still(base.f, scale)
        self.still_share = float(still.mean())
        self.rows = np.flatnonzero(~still)
        self.pos_of = np.full(len(still), -1, np.int64)
        self.pos_of[self.rows] = np.arange(len(self.rows))

    def __getattr__(self, name):                      # f, fast, latents, augment, ...
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def __len__(self):
        return len(self.rows)

    def partner(self, k: int) -> int:
        p = self.base.partner(int(self.rows[k]))
        return int(self.pos_of[p]) if p >= 0 else -1

    def outline(self, k: int, draw=None) -> dict:
        return self.base.outline(int(self.rows[k]), draw)

    def other_instruction(self, k: int, draw: int = 0, pick=None):
        pick = pick or (lambda g: int(g.integers(len(self))))
        return self.base.other_instruction(int(self.rows[k]), draw, lambda g: int(self.rows[pick(g)]))

    def importance_map(self, ratio: float = 0.2, mode: str = "snap"):
        return self.base.importance_map(ratio, mode, rows=self.rows)

    def get(self, k: int, draw=None) -> dict:
        s = self.base.get(int(self.rows[k]), draw)
        s["index"] = int(k)
        return s


def is_multi(fast) -> bool:
    """True for the refit tokenizer of stages/02-base-vla/fast_refit.py (MultiFast: encode(chunk,
    robot)); False for v1's Bridge tokenizer (encode(chunk)) and None."""
    return fast is not None and hasattr(fast, "manifest")


def fast_codes(fast, chunk: np.ndarray, robot: str, dim_mask: np.ndarray):
    """FAST codes of one chunk from the refit tokenizer, at the robot's own width (its used slots)
    and the steps given (8, or the source's horizon with OPI_V2_FAST_STEPS=valid), as fast_refit.py
    fits them; None if there is no refit tokenizer or it does not know the robot."""
    if not is_multi(fast) or robot not in fast.manifest.get("robots", {}):
        return None
    return fast.encode(np.asarray(chunk)[:, dim_mask], robot)


class RobotFast:
    """The refit tokenizer seen as v1's one-robot interface (encode(chunk)), for Bridge's
    BridgeV2Source. Module-level, so DataLoader workers can pickle it."""

    def __init__(self, fast, robot: str):
        self.fast, self.robot = fast, robot

    def encode(self, chunk):
        return self.fast.encode(np.asarray(chunk), self.robot)


def coverage(f, episodes, codes_at, size: int, n: int = 64, seed: int = 0) -> dict:
    """fast_coverage of a V2Source or a ReasonView: the tags of `episodes`, and over n of the `size` samples
    the share whose codes (codes_at) the model trains on, with their mean number."""
    rows = np.random.default_rng((seed, 77)).integers(0, size, min(n, size))
    got = [codes_at(int(i)) for i in rows]
    ok = [c for c in got if c is not None and len(c) <= FAST_MAX]
    return dict(tags=f.tags_of(episodes), bc=f.role in ("bc", HUMAN_POSE), share=len(ok) / max(len(got), 1),
                n=len(got), codes_mean=float(np.mean([len(c) for c in ok])) if ok else 0.0)


class V2Source:
    """A V2Frames in the sample format of V2.md, section 2. augment: a batches.ImageAug or None (one
    draw for the current and the past frames; draw=None means no augmentation). latents: pass the
    run's latent cache when the run has video, so that every sample carries its video targets:
    with video="frames" (train.py --video-all 1) as video_frames, the current frame and the target
    frames for the model side's encoder (V2.md, section 5c), with the crop and jitter of the picture the
    model sees (video_augment, train.py --video-augment 1) or as stored (0, before 25 December); with
    video="zeros" (the earlier behaviour) as zero latents with has_video False. past_end="drop"
    ($OPI_V2_VIDEO_PAST_END) gives a sample whose target falls past the episode's end no video, as
    BridgeV2Source does; "keep" trains it with the clamped frame weighted 0 (video_valid False).
    fast: the refit tokenizer (fast_refit.MultiFast) once it exists; codes are None without it.
    latent_stats (train.py --latent-stats per_source): read the store's meta/latent_stats.json (the
    source's own Wan latent statistics, stages/02-base-vla/source_latent_stats.py) and give every
    sample with video frames video_stats, float32 [2, 16] (mean, std), so the model side normalises
    its latents with them (v2.encode_video); latent_info is the file (None if there is none).
    Sample k is frame row k, or with OPI_V2_IDLE row frames.sample_rows[k] (near-still chunks left out;
    their rows still serve as past frames, and a partner that falls on one is -1).
    wrist (train.py --wrist 1): every sample says has_wrist, and a row with a wrist view gives
    wrist_image, or of a two-arm store wrist_left_image and wrist_right_image: the current wrist
    frames only, each with colour jitter of its own draw and no crop (wrist_aug); without it the samples are as before and no wrist frame is read.
    text (train.py --vit-head-text): require_text_rows(frames); every sample then carries text_emb and
    has_text, with the per-draw dropout of BridgeV2Source (text_dropout, text_seed)."""

    def __init__(self, frames: V2Frames, augment=None, latents=None, fast=None, video: str = "zeros",
                 past_end: str = "keep", latent_stats: bool = False, wrist: bool = False, text=None,
                 text_dropout: float = 0.0, text_seed: int = 0, video_augment: bool = True):
        if video not in ("zeros", "frames"):
            raise ValueError(f"video={video!r}: use zeros or frames")
        self.video_augment = bool(video_augment)
        self.f, self.augment, self.latents = frames, augment, latents
        self.video, self.past_end = video, past_end
        self.text, self.text_row = text if text is not None else (None, {})
        self.text_dropout, self.text_seed = float(text_dropout), int(text_seed)
        self.wrist = bool(wrist)
        self.wrist_augment = {k: wrist_aug(augment, c) for c, k in enumerate(frames.wrist_keys)} if self.wrist and augment is not None else None
        if self.wrist and frames.wrist_ok.any():
            k = int(np.flatnonzero(frames.wrist_ok.any(1))[0])   # the model takes the main frame's size
            for name, w in frames.wrist_images(k).items():
                if w.shape != frames.image(k).shape:
                    raise ValueError(f"{frames.dir}: {name} is {w.shape}, the main frames {frames.image(k).shape}: "
                                     "pack the wrist sidecar at the main frame's size")
        if self.wrist and frames.wristless_shards:
            bar, at = "!" * 100, np.isin(frames.shard, frames.wristless_shards)
            print(f"{bar}\n{frames.source}: WARNING {int(at.sum()):,} of {len(frames):,} rows ({len(frames.wristless_shards)} shards, e.g. "
                  f"{frames.wristless_shards[:5]}) have NO WRIST VIEW: neither a whole pair (wrist_left/ and wrist_right/, table and tar) nor "
                  f"an old stitched picture. This robot has two wrist cameras; pack or copy those shards\n{bar}", flush=True)
        if self.wrist and frames.stitched_rows:                  # never silently: and train.py stops there (check_stitched)
            print(f"{frames.source}: WARNING {frames.stitched_rows:,} of {len(frames):,} rows "
                  f"({len(frames.stitched_shards)} shards) take their two wrist views from the old stitched picture, 128 columns "
                  "per camera stretched to 256: no wrist_left/ and wrist_right/ yet", flush=True)
            frames.probe_stitched()
        if self.wrist and frames.stitched_hidden:
            print(f"{frames.source}: {frames.stitched_hidden:,} of {len(frames):,} rows ({len(frames.stitched_shards)} shards) have their two "
                  "wrist views in an old stitched picture only and train without a wrist view (OPI_V2_HIDE_STITCHED_WRISTS)", flush=True)
        self.fast = fast if is_multi(fast) else None
        self.rows = frames.sample_rows
        self.latent_info, self.latent_src = None, None
        if latent_stats and video == "frames":
            p = frames.dir / "meta" / LATENT_STATS_FILE
            if p.exists():
                self.latent_info = json.loads(p.read_text())
                self.latent_src = np.stack([np.asarray(self.latent_info["mean"], np.float32),
                                            np.asarray(self.latent_info["std"], np.float32)])
                if self.latent_src.shape != (2, LATENT_SHAPE[1]) or not (self.latent_src[1] > 0).all():
                    raise ValueError(f"{p}: not {LATENT_SHAPE[1]} channel means and positive standard deviations")
        if self.rows is not None:
            self.pos_of = np.full(len(frames), -1, np.int64)
            self.pos_of[self.rows] = np.arange(len(self.rows))

    def row(self, k: int) -> int:
        return int(self.rows[k]) if self.rows is not None else int(k)

    def __len__(self):
        return len(self.rows) if self.rows is not None else len(self.f)

    def other_instruction(self, k: int, draw: int = 0, pick=None):
        """V2Frames.other_instruction of sample k; pick(g) gives a random sample number (None: any of this source's)."""
        pick = pick or (lambda g: int(g.integers(len(self))))
        return self.f.other_instruction(self.row(k), draw, lambda g: self.row(pick(g)))

    def leave_out(self, episodes):
        """No sample starts in these episodes any more (their rows are left out as the near-still ones are)."""
        rows = np.arange(len(self.f)) if self.rows is None else self.rows
        self.f.sample_rows = self.rows = rows[~np.isin(self.f.ep[rows], np.asarray(sorted(episodes), self.f.ep.dtype))]
        self.pos_of = np.full(len(self.f), -1, np.int64)
        self.pos_of[self.rows] = np.arange(len(self.rows))

    def partner(self, k: int) -> int:
        f, i = self.f, self.row(k)
        if f.video_only or f.human_pose:              # no value, so no TD pair: another random draw instead
            return -1
        n = td_frames(f.fps[int(f.ep[i])])
        p = i + n if int(f.frame[i]) + n < int(f.row_len[i]) else -1
        return int(self.pos_of[p]) if p >= 0 and self.rows is not None else p

    def importance_map(self, ratio: float = 0.2, mode: str = "snap"):
        """FrameSkip (train.py --frame-importance): (int64 [len(self)], sample -> the sample to draw
        instead, info), or (None, info) to draw every sample as it is: a store without scores, or a value-only
        source outside PRUNED_FAILURES. mode "snap": the next kept sample of the episode, or the sample itself
        after the last one (frame_importance.snap_forward); "uniform": every kept sample equally often.
        The last horizon rows of an episode always stay themselves."""
        import frame_importance as FI
        f = self.f
        if f.role != "bc" and f.source not in PRUNED_FAILURES:
            return None, dict(pruned=False, why="video only" if f.video_only else "human hands" if f.human_pose else "value only")
        keep, missing = f.importance_keep(ratio)
        if keep is None:
            return None, dict(pruned=False, why=f"no {FI.FILE}")
        rows = self.rows if self.rows is not None else np.arange(len(f))
        k, tail = keep[rows], f.importance_tail()[rows]
        m = FI.snap_forward(f.ep[rows], k) if mode == "snap" else FI.uniform_map(k, tail & ~k)
        last = f.frame[rows] == f.row_len[rows] - 1
        return m, dict(pruned=True, kept=round(float(k.mean()), 4), last_row_draws=round(float(last[m].mean()), 4),
                       episodes_without_scores=int(missing))

    def _codes(self, actions, robot, dim_mask):
        return fast_codes(self.fast, np.asarray(actions)[: self.f.fast_steps], robot, dim_mask) if self.fast else None

    def codes_at(self, k: int):
        """FAST codes of sample k's chunk without reading any picture (the start-up coverage check)."""
        f, i = self.f, self.row(k)
        return self._codes(f.chunk(i)[0], f.sample_tag(i), f.sample_dim_mask(i))

    def fast_coverage(self, n: int = 64, seed: int = 0) -> dict:
        """Tags of this source and, over n rows drawn at random, the share whose chunk gets FAST codes
        the model trains on (codes not None and at most FAST_MAX), and the mean number of codes."""
        return coverage(self.f, self.f.ep_start, self.codes_at, len(self), n, seed)

    def outline(self, k: int, draw=None) -> dict:
        """What sample k holds, from the tables in memory and without reading a picture (v2.DrawCosts): which past frames
        are valid, how many wrist views it has, whether its video targets are encoded and how many frames that takes, the
        text it writes (reason, of tracked hands and declared steps; ReasonView sets the others') and what decides who it trains (value)."""
        f, i = self.f, self.row(k)
        ep = int(f.ep[i])
        frames = 1 + len(f.future_rows[ep]) if self.latents is not None and self.video == "frames" else 0
        inside = int(f.frame[i]) + f.future_rows[ep] <= int(f.row_len[i]) - 1
        rated = not (f.video_only or f.human_pose or ep in f.unrated)
        value = dict(success=bool(f.success[ep]), bc=f.role == "bc", value_only=bool(f.value_only), domain=f.domain) if rated else None
        return dict(past_valid=f.past(i)[1], n_wrist=f.n_wrist(i) if self.wrist else 0, frames=frames,
                    video=bool(frames) and not f.no_video and (bool(np.all(inside)) or self.past_end != "drop"),
                    reason=f.human_text(i, draw)[1] if f.human_pose else f.robot_step(i), value=value)

    def get(self, k: int, draw=None) -> dict:
        f, i = self.f, self.row(k)
        s = f[(i, draw) if draw is not None else i]
        current = s["image"]                  # the stored frame
        if self.augment is not None and draw is not None:
            stack = self.augment(np.concatenate([s["past_images"], s["image"][None]]), draw)
            s["past_images"], s["image"] = stack[:-1], stack[-1]
        if self.wrist:
            views = f.wrist_images(i)
            s["has_wrist"] = bool(views)
            for name, w in views.items():         # not k: that is the sample's number (index below)
                s[name] = self.wrist_augment[name](w, draw) if self.wrist_augment is not None and draw is not None else w
        r, L = s["frame"], int(f.row_len[i])
        prev = f.action[i - 1] if r > 0 and not f.human_pose else f.action[i]      # hands: the pose just reached, row i's
        codes = self._codes(s["actions"], s["embodiment"], s["action_dim_mask"])
        ep = int(s["episode"])
        past = f.norm_action(i, prev[None])[0]
        if f.human_pose:
            past = np.where(s["action_dim_mask"], past, 0)          # a hidden hand stays hidden
        s.update(codes=codes, prev_action=past.astype(np.float32), index=k,
                 value=dict(episode=f"{f.source}/{ep}", frame=r, ep_len=L, success=bool(f.success[ep]),
                            bc=f.role == "bc", key=f"{s['embodiment']}/{f.family}", domain=f.domain,
                            task=f.task[ep], t_ref=f.t_ref[ep], fps=s["fps"], time=s["time"]))
        if f.video_only:                              # no FAST codes, no value entry (action_mask is all False)
            s.update(codes=None, value=None)
        if f.human_pose:                              # hands: the policy and video losses, never the value expert
            s["value"] = None
        if ep in f.unrated:                           # it trains the policy; its outcome is not evidence
            s["value"] = None
        if f.match_group and s["value"] is not None:
            s["value"]["match_group"] = f.match_group[ep]
        if f.value_only and s["value"] is not None:
            s["value"]["value_only"] = True
        if self.latents is not None and self.video == "frames":
            fut = s.pop("future_images", None)
            fut = f.future_images(i) if fut is None else fut
            if self.video_augment and self.augment is not None and draw is not None and not f.no_video:
                current, fut = s["image"], self.augment(fut, draw)          # the draw's one crop and jitter, on every frame
            s["video_frames"] = np.concatenate([current[None], fut])
            s["video_valid"] = s["future_valid"].copy()
            s["has_video"] = bool(s["video_valid"].all()) or self.past_end != "drop"
            if self.latent_src is not None:
                s["video_stats"] = self.latent_src
        elif self.latents is not None:        # the earlier behaviour: zeros, has_video False
            s["latents"] = np.zeros((1 + len(s["future_frames"]),) + LATENT_SHAPE[1:], np.float16)
            s["has_video"] = False
            s["video_valid"] = s["future_valid"].copy()
        if f.no_video and "has_video" in s:
            s["has_video"] = False
        if self.text is not None:
            t = self.text_row.get(s["instruction"], -1)
            has = t >= 0
            if has and self.text_dropout > 0 and draw is not None:
                has = bool(np.random.default_rng((self.text_seed, 5151, draw)).random() >= self.text_dropout)
            s.update(text_emb=self.text[t] if has else np.zeros(self.text.shape[1], np.float32), has_text=has)
        return s


class MistakeView(V2Source):
    """The source yam_abc_mistake: the "mistake" segments of yam_abc as failures, matched with as many clean rows of the same task and the
    same tenth of an episode as wins (yam_mistakes.py). It is made from yam_abc's V2Source and shares its tables, pictures and settings; that
    source, its samples and its draws stay as they are. Value expert only: no action, FAST, video or reasoning loss (sources.value_only).

    One episode holds both outcomes, and everything about value goes by episode. So the view numbers its episodes anew: 2 e are the clean rows of
    yam_abc's episode e and 2 e + 1 its mistakes, with one `pair` number. That keeps a mistake and a clean row from ever being a TD pair (v2.collate
    links samples of one episode). frame, ep_len and t_ref are those of the whole episode, so a mistake's return is the true time to go
    less the penalty of a failure, as for every other failure (v2.keyed_return); within a segment the target comes from the TD
    partner. A sample whose chain ends there has none (partner -1) and trains on its return itself."""
    even = True                                       # its outcomes are even within each task: --turn-boost leaves it alone (TurnDraws)

    def __init__(self, base: V2Source, name: str = "yam_abc_mistake", least: int = 5):
        import yam_mistakes as M
        b, src, step = base.f, SOURCES[name], VALUE_N
        if b.source != src.view_of:
            raise ValueError(f"{name} is a view of {src.view_of}, not of {b.source}")
        if any(td_frames(v) != step for v in b.fps.values()):
            raise ValueError(f"{b.source}: rows that are not {step} to a TD step")
        marked = M.marks(pq.read_table(b.dir / "meta" / "episodes.parquet"))
        tasks = M.both_kinds(marked, least)
        here = {e: marked[e] for e in b.ep_start if e in marked and marked[e]["task"] in tasks}
        bad, good, bad_ep, good_ep, segment = [], [], [], [], 0
        past = int(max(max(v) for v in b.past_rows.values()))                    # how far back a sample's pictures go
        usable = np.ones(len(b), bool) if base.rows is None else np.zeros(len(b), bool)
        if base.rows is not None:
            usable[base.rows] = True                  # what yam_abc draws: no chunk that touches a mistake, no near-still one
        still = self._still(b, [e for e, m in here.items() if m["mistakes"]])
        for e, m in here.items():
            s = b.ep_start[e]
            row = b.stored_row[s: s + b.ep_len[e]]
            # a mistake row's own chunk may run on into the retry; it may not touch rows that episode_fixes.py marks
            off = still.get(e, np.zeros(len(row), bool)).copy()
            wrong, after = np.zeros(len(row), bool), np.zeros(len(row), bool)
            tenth = M.tenths(len(row))                # of the episode as the loader serves it
            for x, y in m["avoid"]:
                off |= (row > x - b.horizon) & (row < y)
            for x, y in m["mistakes"]:
                inside = (row >= x) & (row < y)
                wrong |= inside
                after |= (row >= y) & (row < y + past)
                segment += 1
                k = np.flatnonzero(inside & ~off)
                c = M.chains(s + k, segment * M.TENTHS + tenth[k], step)
                bad.append(c)
                bad_ep += [e] * len(c)
            k = np.flatnonzero(usable[s: s + len(row)] & ~wrong & ~after)
            c = M.chains(s + k, tenth[k], step)
            good.append(c)
            good_ep += [e] * len(c)
        join = lambda x: np.concatenate(x) if x else np.zeros((0, 2), np.int64)
        task = {e: m["task"] for e, m in here.items()}
        got, info = M.match(join(bad), bad_ep, join(good), good_ep, b.ep_start, b.ep_len, task, step)
        if not len(got):
            raise EmptySplit(f"{b.dir}: no task with labelled mistakes and clean episodes to set against them (at least {least} of each)")
        rows, wrong, self_on = M.samples(got, step)
        number = {t: k for k, t in enumerate(sorted(tasks))}
        job = np.array([number[task[e]] for e in b.ep_start if e in here], np.int64)[np.searchsorted([e for e in b.ep_start if e in here], b.ep[rows])]
        check_even(name, job * M.TENTHS + b.frame[rows].astype(np.int64) * M.TENTHS // b.row_len[rows], wrong,
                   lambda c: f"{sorted(tasks)[c // M.TENTHS]}, tenth {c % M.TENTHS}")
        self.__dict__.update(base.__dict__)
        self.f, self.rows, self.goes_on, self.pos_of = self._frames(b, src, rows, wrong), rows, self_on, None
        self.matched = dict(info, tasks=len({task[e] for e in np.unique(b.ep[rows]).tolist()}), least=least,
                         episodes=len(np.unique(b.ep[rows[wrong]])))
        i = self.matched
        print(f"{name}: {i['rows']:,} mistake rows of {i['episodes']:,} episodes and as many clean ones, in {i['tasks']} tasks with at least {least} "
              f"labelled episodes of each kind; matched by task and tenth of the episode, "
              f"{i['lost']:,} mistake rows left out for want of a clean stretch there", flush=True)

    @staticmethod
    def _still(b, episodes) -> dict:
        """{episode: bool per row, near still}, by the rule every source's wins and failures follow (OPI_V2_IDLE)."""
        if b.opts.idle <= 0 or not episodes:
            return {}
        n = np.array([b.ep_len[e] for e in episodes], np.int64)
        first = np.r_[0, np.cumsum(n)[:-1]]
        at = np.repeat(np.array([b.ep_start[e] for e in episodes], np.int64) - first, n) + np.arange(int(n.sum()))
        still = V2Frames.still_chunks(SimpleNamespace(
            source=b.source, ep=b.ep[at], row_start=np.repeat(first, n), row_len=b.row_len[at], state=b.state[at], action=b.action[at], info=b.info,
            norm_of=b.norm_of, horizon=b.horizon, chunk_len=b.chunk_len, dim_mask=b.dim_mask), b.opts.idle)
        return dict(zip(episodes, np.split(still, first[1:])))

    @staticmethod
    def _frames(b, src, rows, wrong) -> V2Frames:
        """yam_abc's frames with the view's episode numbers and roles. The big tables are the same arrays."""
        f = copy.copy(b)
        ep = b.ep.astype(np.int32) * 2
        ep[rows[wrong]] += 1
        f.ep, f.sample_rows = ep, rows
        used = np.unique(ep[rows]).tolist()
        for name in ("instructions", "stats_key", "tag", "fps", "past_rows", "future_rows", "task", "t_ref", "norm_of", "ep_start", "ep_len"):
            was = getattr(b, name)
            setattr(f, name, {e: was[e // 2] for e in used if e // 2 in was})
        f.success, f.pair = {e: e % 2 == 0 for e in used}, {e: e // 2 for e in used}
        f.unrated, f.match_group, f.prev, f._several = set(), {}, {}, None
        f.matched = ("place",)
        f.source, f.family, f.role, f.domain, f.value_only, f.no_video = src.name, src.key_family, src.role, src.domain, True, True
        f.quality_problems = list(b.quality_problems)
        if b.stitched_dead is not None:
            f.stitched_eps, f.stitched_dead = np.repeat(b.stitched_eps * 2, 2) + np.tile([0, 1], len(b.stitched_eps)), np.repeat(b.stitched_dead, 2, 0)
        return f

    def partner(self, k: int) -> int:
        """The sample one TD step on in the same chain, or -1."""
        return int(np.searchsorted(self.rows, int(self.rows[k]) + VALUE_N)) if self.goes_on[k] else -1

    def leave_out(self, episodes):
        raise NotImplementedError("the outcomes of this view are matched: it cannot lose episodes afterwards")


def _share(weights: dict[str, float], names) -> dict[str, float]:
    w = {n: float(weights.get(n, 0.0)) for n in names}
    tot = sum(w.values())
    if tot <= 0:
        raise ValueError(f"no weight on any of {list(names)}")
    return {n: v / tot for n, v in w.items()}


def levelled(raw, cap, n) -> np.ndarray:
    """raw (> 0, one weight per group of n rows) times one factor and cut at cap (>= 1, per group), so that the rows' mean is
    exactly 1: what the cut groups give up goes to the others."""
    raw, cap, n = (np.asarray(x, np.float64) for x in (raw, cap, n))
    order = np.argsort(cap / raw, kind="stable")
    r, c, m = raw[order], cap[order], n[order]
    cut = np.r_[0.0, np.cumsum(m * c)[:-1]]                       # the rows' weight in the groups before this one, all cut
    free = np.cumsum((m * r)[::-1])[::-1]
    factor = (m.sum() - cut) / free
    ok = np.flatnonzero(factor * r <= c * (1 + 1e-12))
    return np.minimum(raw * factor[ok[0]], cap) if len(ok) else cap


def spread(share) -> float:
    """How many equally common tasks give the same entropy as these shares."""
    p = np.asarray(share, np.float64)
    p = p[p > 0] / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def draw_weights(name: str, src, passes: float, labelled=()) -> tuple[np.ndarray | None, str]:
    """(one weight per sample of src, their mean 1, or None when every sample counts alike; the log line, "" with both options
    off): OPI_V2_AGIBOT_STATIC_WEIGHT and OPI_V2_TASK_TEMP (load_options.py). All rows of an episode have one weight, so its
    TD pairs stay whole. passes: how often the source's average sample is drawn over the launch run, its reasoning view's draws not
    counted. labelled: the episodes of that view; none of them is drawn more often than the average, since the view repeats
    them already (REASON_PASSES then holds as it did)."""
    f, o = src.f, src.f.opts
    temp = o.task_temp.get(name, o.task_temp.get("*", 1.0) if name in TASK_SOURCES else 1.0)
    static = o.agibot_static_weight if name == "agibot" else 1.0
    if temp >= 1 and static >= 1:
        return None, ""
    ep = f.ep if src.rows is None else f.ep[src.rows]
    eps, at, n = np.unique(ep, return_inverse=True, return_counts=True)
    raw = np.ones(len(eps))
    cap = np.full(len(eps), max(1.0, o.row_passes / passes) if o.row_passes > 0 else np.inf)
    tasks, still = None, None
    if temp < 1:
        tasks = np.unique([f.task[e] for e in eps.tolist()], return_inverse=True)[1]
        raw *= np.bincount(tasks, n)[tasks] ** (temp - 1)
        cap = np.minimum(cap, o.task_max_ratio)
    if static < 1:
        order = {e: k for k, e in enumerate(f.ep_start)}
        parts = f.arm_parts()[[order[e] for e in eps.tolist()]]
        use = parts[:, :, :3].max(2)
        arm = use.argmin(1)                           # the arm that does less decides
        use = use.min(1)
        still = use < 1 - 1e-9
        raw *= np.where(still, static, 1.0)
    cap[np.isin(eps, np.asarray(sorted(labelled), eps.dtype))] = 1.0
    w = levelled(raw, cap, n)
    if np.ptp(w) < 1e-9:
        return None, f"{name}: every row alike" + (f", its average row is already at {passes:.1f} passes" if o.row_passes and passes >= o.row_passes else "")
    line = (f"{name}: a row counts {w.min():.2f} to {w.max():.2f} times the average, {passes * w.min():.1f} to {passes * w.max():.1f} plain passes"
            + (" (its reasoning view comes on top, for labelled rows, which count 1 at most)" if len(labelled) else ""))
    if tasks is not None:
        was, now = (np.bincount(tasks, x) / n.sum() for x in (n, n * w))
        top = lambda p: 100 * np.sort(p)[::-1][:10].sum()
        line += (f"; tasks to the power {temp:g}: the largest {100 * was.max():.1f}% -> {100 * now.max():.1f}% of its draws, the top 10 "
                 f"{top(was):.1f}% -> {top(now):.1f}%, as varied as {spread(was):.0f} -> {spread(now):.0f} equal tasks (of {len(was)})")
    if still is not None:
        both = ~still
        line += (f"; episodes that use both arms are {100 * both.mean():.1f}% of the episodes, {100 * n[both].sum() / n.sum():.1f}% -> "
                 f"{100 * (n * w)[both].sum() / n.sum():.1f}% of its draws")
        # the rule must not follow the length: the same share in every third, unless the tasks differ
        thirds = [x for x in np.array_split(np.argsort(n, kind="stable"), 3) if len(x)]
        line += "; by length, " + ", ".join(f"{n[x].min()} to {n[x].max()} rows {100 * both[x].mean():.1f}%" for x in thirds)
        # held: both arms, one of them for a jaw that is not open alone: right if it holds a thing, wrong for a robot that parks its jaw closed
        every, jaw = np.arange(len(eps)), parts[:, :, 3]
        idle = parts[:, :, :2].max(2) < 1 - 1e-9
        held = both & idle.any(1)
        grip = np.where(idle[every, arm], arm, 1 - arm)               # of the held ones, the arm to look at: the one with the held jaw
        line += (f"; both only by a jaw that is not open: {100 * held.mean():.1f}% of the episodes "
                 f"({100 * (held & (jaw[every, grip] < ARM_SHUT)).mean():.1f}% closed all the way)")
        line += (f"; a jaw is open from {parts[0, 0, 4]:.0f} up (left) and {parts[0, 1, 4]:.0f} up (right); the jaws of the arms that neither go anywhere nor "
                 "move their jaw, counted in tens from 0 (closed) to 100: " + ", ".join(
                     f"{side} {' '.join(map(str, np.bincount(np.clip(jaw[idle[:, a], a] // 10, 0, 9).astype(int), minlength=10)))}" for a, side in enumerate(("left", "right"))))
        some = np.random.default_rng(0).permutation(len(eps))         # equal ones in no order, the same in every start
        near = some[np.argsort(np.abs(np.log(np.maximum(use[some], 1e-9))), kind="stable")]
        rule = parts[every, arm, :3].argmax(1)

        def pick(x, scores=False):                    # ten: one per task first (with scores also one per rule and score), then the next ones
            seen, new, again = set(), [], []
            for e in x.tolist():
                keys = {f.task[int(eps[e])]} | ({(int(rule[e]), round(float(use[e]), 2))} if scores else set())
                if keys & seen:
                    again.append(e)
                    continue
                new.append(e)
                seen |= keys
                if len(new) == 10:
                    break
            return (new + again)[:10]

        def show(e, a):
            p = parts[e, a]
            return f"{eps[e]} ({'LR'[a]} {('reach', 'jaw', 'hold')[p[:3].argmax()]} {np.floor(100 * p[:3].max() + 1e-6) / 100:.2f}, {p[3]:.0f})"
        lists = {"one arm, nearest the line": (pick(near[still[near]], True), arm), "both, nearest the line": (pick(near[both[near]], True), arm),
                 "one arm, any": (pick(some[still[some]]), arm), "both only by a jaw that is not open": (pick(some[held[some]]), grip)}
        line += "; to look at, with the arm that decides, its best rule and score (used from 1) and its jaw" + "".join(
            f"; {what}: " + ", ".join(show(e, side[e]) for e in x) for what, (x, side) in lists.items() if x)
    return w[at].astype(np.float32), line


def agibot_warning(weight: float) -> str:
    """What to know before an OPI_V2_AGIBOT_STATIC_WEIGHT under AGIBOT_LOW."""
    bar, was = "!" * 100, AGIBOT_BOTH[1.0]
    return (f"{bar}\nWARNING OPI_V2_AGIBOT_STATIC_WEIGHT={weight:g} is low. In the real AgiBot store {AGIBOT_EPISODES}% of the episodes use both arms, and "
            f"without a weight (1.0) they are {was}% of its draws already.\n  By weight: "
            + ", ".join(f"{x:g} gives {p}%" for x, p in AGIBOT_BOTH.items()) + " of the draws to them, so one-arm work becomes rare.\n"
            f"  No weight has been tested in training. The launch leaves it unset; to try one, use {AGIBOT_LOW:g}.\n{bar}")


def weight_problem(opts) -> str:
    """What is wrong with the sources OPI_V2_TASK_TEMP names, or ""."""
    for n in opts.task_temp:
        if n != "*" and (n not in SOURCES or SOURCES[n].kind == "bridge"):
            return f"OPI_V2_TASK_TEMP names {n}, which is no packed source"
        if n != "*" and (SOURCES[n].role != "bc" or SOURCES[n].domain.endswith("_paired")):
            return (f"OPI_V2_TASK_TEMP names {n}: only demonstrations are balanced by task (one outcome of a pair drawn more often than "
                    "the other would tell the value expert the outcome)")
        if fails := [m for m, x in SOURCES.items() if x.role == "value" and x.family == n]:
            return (f"OPI_V2_TASK_TEMP names {n}, whose failures are sources of their own ({', '.join(fails)}): with its successes alone "
                    "drawn by task, the instruction would tell the value expert the outcome")
    return ""


class V2Mix:
    """Several sources as one pool of indices for v2.PairedNumbered, which permutes range(len(mix))
    and pairs each draw with partner(). Source k gets n_k = share_k * N slots, and slot j of it is
    row j * L_k // n_k: when n_k >= L_k every row has at least one slot (a source with a larger share
    than its size repeats rows), so the partner of a slot is the first slot of its row's partner. N is the
    smallest pool that gives every source at least one slot per row, up to MAX_POOL; a source that
    would still need more is subsampled at a fixed stride (describe() says so). The rows its stride skips are drawn only as
    TD partners, in no epoch as a draw of their own, so MAX_POOL is far above what the launch mix needs. They have no slot, so an
    index past the pool names a row directly (len(self) + raw[k] + row, up to span): the TD partner and
    FrameSkip's kept row of a subsampled source are given that way, and are always the true ones.
    row_weights: {source: one weight per sample, their mean 1} (draw_weights): that source's slots go to its rows in
    proportion, row j holding the slots first[k][j] ... first[k][j + 1] - 1; the pool grows until its lightest row has one.
    build_mix keeps the options they come from in draw_options, so that a checkpoint names them."""

    def __init__(self, sources: dict, weights: dict[str, float], max_pool: int = MAX_POOL, row_weights: dict | None = None):
        self.names = [n for n in sources if weights.get(n, 0) > 0]
        self.sets = [sources[n] for n in self.names]
        share = _share(weights, self.names)
        self.L = np.array([len(s) for s in self.sets], np.int64)
        p = np.array([share[n] for n in self.names])
        self.row_weights = {n: w for n, w in (row_weights or {}).items() if w is not None and n in self.names}
        need = self.L / p
        for n, w in self.row_weights.items():         # a little more than enough: the slots are rounded
            k = self.names.index(n)
            if len(w) != self.L[k] or not w.min() > 0:
                raise ValueError(f"{n}: {len(w)} draw weights for {self.L[k]} samples, the smallest {w.min()}")
            need[k] *= 1.001 * w.mean(dtype=np.float64) / w.min()
        N = int(min(max_pool, np.ceil(need.max())))
        self.n = np.maximum(1, np.round(p * N)).astype(np.int64)
        self.offsets = np.r_[0, np.cumsum(self.n)]
        self.share = dict(zip(self.names, (self.n / self.n.sum()).tolist()))
        self.draw_options: dict[str, str] = {}         # build_mix: the loader options behind row_weights
        self.row_passes = 0.0                          # and their limit on a row's passes; 0 = none
        self.first: dict[int, np.ndarray] = {}         # int64: locate() searches it, and another type is converted whole
        for n, w in self.row_weights.items():
            k = self.names.index(n)
            c = np.r_[0.0, np.cumsum(w, dtype=np.float64)]
            self.first[k] = np.minimum(np.ceil(c / c[-1] * self.n[k]), self.n[k]).astype(np.int64)
        self.subsampled = [n for k, (n, a, b) in enumerate(zip(self.names, self.n, self.L))
                           if (a < b if k not in self.first else (np.diff(self.first[k]) == 0).any())]
        self.quality_problems: list[str] = []          # build_mix: quality filters off or missing (check_quality)
        self.raw = np.r_[0, np.cumsum(self.L)]
        self.span = int(self.offsets[-1] + self.raw[-1])             # one past the last index get() takes
        self.sources, self.table = dict(sources), dict(weights)      # for cooldown(); build_mix sets the table
        self.target = dict(weights)                    # the shares drift() compares with; build_mix: DEFAULT_MIX
        self.no_labels: list[str] = []                 # build_mix with --reasoning: sources of REASON_MIX without labels
        self.label_files: dict[str, str] = {}          # build_mix: {source: hash of its label file}, for a resume
        self.load_record: dict = {}                    # build_mix: the loader's options and the paraphrases' hash, for a resume
        self.reason_keep: dict[str, float] = {}        # build_mix: the views scaled down for REASON_PASSES, and by how much

    def __len__(self):
        return int(self.offsets[-1])

    def cooldown(self) -> "V2Mix":
        """The mix of the run's last phase, over the same sources: cooldown_weights of this mix's table (the
        robots' shares of the demonstrations unchanged, the value pool at 4% and human video at 4.5%), with REASON_SHARE_COOLDOWN of the draws on reasoning."""
        w = cooldown_weights(self.table)
        if not any(k.endswith(REASON_SUFFIX) for k in self.table):
            w = scale_reasoning(with_reasoning(w, labelled_in(self.sources), reason_share(cooldown=True)), self.reason_keep)
        m = V2Mix(self.sources, w, row_weights=self.row_weights)
        m.reason_keep = dict(self.reason_keep)
        m.table, m.quality_problems = dict(self.table), list(self.quality_problems)
        m.target = cooldown_weights(self.target)
        m.no_labels = list(self.no_labels)
        return m

    def substitute(self, i: int, g) -> int:
        """Another sample of i's source (its reasoning view for a reasoning draw), by the generator g, as an index
        that names the row directly: for a sample whose pictures cannot be read (v2.read_sample)."""
        k, _ = self.locate(int(i))
        return len(self) + int(self.raw[k]) + self.pick(k, g)

    def pick(self, k: int, g) -> int:
        """A random sample number of source k, as often as training draws it."""
        if k in self.first:
            return self.locate(int(self.offsets[k]) + int(g.integers(int(self.n[k]))))[1]
        return int(g.integers(int(self.L[k])))

    def turn_shares(self, deg: float = 45.0, n: int = 20_000) -> dict[str, float]:
        """source -> the share of its samples whose chunk holds a large wrist turn (large_turns), on up to n of them."""
        out = {}
        for name, s in zip(self.names, self.sets):
            k = np.arange(len(s)) if len(s) <= n else np.sort(np.random.default_rng(83).choice(len(s), n, replace=False))
            w = self.row_weights.get(name)
            out[name] = float(np.average(large_turns(s.f, frame_rows_of(s, k), deg), weights=None if w is None else w[k]))
        return out

    def turn_report(self, deg: float = 45.0, boost: float = 1.0) -> str:
        """The start-up line: each source's share of large wrist turns, and what --turn-boost makes of it."""
        got = {n: s for n, s in self.turn_shares(deg).items() if group_of(n) != HUMAN and not getattr(self.sources[n], "even", False)}
        w = {n: self.share[n] for n in got}
        after = lambda s: boost * s / (1 + (boost - 1) * s)
        mean = lambda f: 100 * sum(w[n] * f(s) for n, s in got.items()) / max(sum(w.values()), 1e-9)
        show = lambda s: f"{100 * s:.1f}%" + (f" -> {100 * after(s):.1f}%" if boost > 1 else "")
        return (f"wrist turns over {deg:g} degrees within a chunk (boost {boost:g}{'' if boost > 1 else ', off'}): robot draws "
                f"{mean(lambda s: s):.1f}%" + (f" -> {mean(after):.1f}%" if boost > 1 else "") + "; "
                + ", ".join(f"{n} {show(s)}" for n, s in got.items()))

    def turn_draws(self, boost: float, deg: float, seed: int) -> TurnDraws:
        return TurnDraws(self, boost, deg, seed)

    def contents(self) -> dict:
        """What the draws come from, for a resume (train.settle_mix): a hash of every source's rows, its slots here and in
        the cool-down, and of the scales of the relative SO-100 targets; and each source's row count. No path or file time
        counts, so a copy on another disk is the same mix."""
        h = hashlib.sha256()
        for name, s in zip(self.names, self.sets):
            h.update(f"{name} {len(s)} ".encode())
            f = getattr(s, "f", None)
            for x in (getattr(s, "rows", None), getattr(f, "ep", None), getattr(f, "frame", None), getattr(f, "stored_row", None)):
                h.update(b"-" if x is None else np.ascontiguousarray(np.asarray(x)).astype(np.int64, copy=False).data)
            # which episodes give no value data (one_sided, a person's wins): a change there is another mix
            u = getattr(f, "unrated", None) if getattr(f, "unrated", None) is not None else getattr(s, "unrated", None)
            h.update(b"u-" if u is None else ("u" + ",".join(map(str, sorted(int(e) for e in u)))).encode())
            if getattr(f, "robot_steps", False):      # nothing for a store that declares no steps
                h.update(b"steps" + json.dumps([[int(e), f.step_rows[e], f.step_texts[e]] for e in sorted(f.step_rows)]).encode())
        h.update(np.asarray(self.n, np.int64).tobytes())
        for name, w in self.row_weights.items():      # nothing without draw weights: the hash is then the one from before them
            h.update(f"w {name} ".encode() + np.ascontiguousarray(w).data)
        cool = self.cooldown()
        h.update(json.dumps(cool.names).encode() + np.asarray(cool.n, np.int64).tobytes())
        scales = self.so100_scales()
        if scales:                                    # relative SO-100 targets: the same rows under another scale teach another action
            h.update(json.dumps(scales, sort_keys=True).encode())
        return dict(hash=h.hexdigest()[:16], rows=dict(zip(self.names, self.L.tolist())),
                    share={n: round(v, 6) for n, v in self.share.items()},
                    **(dict(draw_options=dict(self.draw_options)) if self.draw_options else {}))      # to read, not in the hash

    def drift(self) -> tuple[list[str], list[str]]:
        """(table, problems): each source's real share of the draws (its slots in the pool, its reasoning view
        included) and each group's, beside its target share. A problem is a source above DRIFT_SOURCE times its
        target or a group above DRIFT_GROUP times: what missing stores do to the ones that are left; a source with
        a target that gets no draws at all; and a source of REASON_MIX without reasoning labels (--reasoning)."""
        def by(shares, key):
            out: dict[str, float] = {}
            for n, v in shares.items():
                out[key(n)] = out.get(key(n), 0.0) + v
            return out
        tot = sum(self.target.values())
        want = by({n: v / tot for n, v in self.target.items()}, lambda n: n.removesuffix(REASON_SUFFIX))
        real = by(self.share, lambda n: n.removesuffix(REASON_SUFFIX))
        lines, problems = [f"{'':24}{'target':>8}{'real':>8}{'ratio':>8}"], []

        def row(name, t, r, limit, what):
            ratio = r / t if t > 0 else float("inf") if r > 0 else 1.0
            over = ratio > limit + 1e-3                # the pool's slots round the shares a little
            shown = "missing" if r == 0 and t > 0 else "-" if t == r == 0 else f"{ratio:.2f}x"
            lines.append(f"{name:24}{100 * t:7.2f}%{100 * r:7.2f}%{shown:>8}" + ("  <- too high" if over else ""))
            if over:
                problems.append(f"{what} gets {100 * r:.2f}% of the draws, "
                                + (f"{ratio:.2f}x its target {100 * t:.2f}% (limit {limit:g}x)" if t > 0 else "and its target is 0"))
        names = list(want) + [n for n in real if n not in want]
        gw, gr = by(want, group_of), by(real, group_of)
        for g in dict.fromkeys(group_of(n) for n in names):
            row(g, gw.get(g, 0.0), gr.get(g, 0.0), DRIFT_GROUP, f"group {g}")
            for n in names:
                if group_of(n) == g:
                    row("  " + n, want.get(n, 0.0), real.get(n, 0.0), DRIFT_SOURCE, n)
        if want.get("so100_v4", 0) > 0:                # a share typed too low as well; the runs before so100_v4 are judged as they were
            problems += [f"{n} gets {100 * real[n]:.2f}% of the draws, under 1/{DRIFT_SOURCE:g} of its target {100 * v:.2f}%" for n, v in want.items()
                         if 0 < real.get(n, 0.0) * DRIFT_SOURCE < v - 1e-3 * v]
        problems += [f"{n} is missing: its target is {100 * v:.2f}% of the draws" for n, v in want.items()
                     if v > 0 and real.get(n, 0.0) == 0]
        problems += [f"{n} has no reasoning labels, and {100 * reason_tables()[0][n]:.1f}% of the reasoning draws are to come from it"
                     for n in self.no_labels]
        return lines, problems

    def pass_report(self, steps: int, batch: int, cooldown: float, boost: float = 1.0, deg: float = 45.0) -> list[str]:
        """Log lines for train.py, for the sources with draw weights: how often an average row and the most drawn one come round in a
        run of this length, --turn-boost included. Above OPI_V2_ROW_PASSES a warning (the weights are made for REASON_RUN);
        SystemExit when only --turn-boost takes a source there, since it multiplies rows after the limit was applied."""
        if not self.row_weights:
            return []
        cool = self.cooldown().share if cooldown > 0 else self.share
        lines, over = [], []
        for n, w in self.row_weights.items():
            s, top = self.sources[n], float(w.max())
            plain = top
            x = view_passes(self.share[n], cool.get(n, 0.0), len(s), steps, batch, cooldown)
            if boost > 1:
                big = w[large_turns(s.f, frame_rows_of(s, np.arange(len(s))), deg)]
                if len(big):
                    top = max(top, boost * float(big.max())) / (1 + (boost - 1) * big.sum(dtype=np.float64) / w.sum(dtype=np.float64))
            high, before = (self.row_passes > 0 and x * t > 1.05 * self.row_passes for t in (top, plain))
            lines.append(f"v2 draw weights over {steps:,} steps of {batch}: {n}: an average row {x:.1f} plain passes, the most drawn {x * top:.1f}"
                         + (f" (limit {self.row_passes:g})" if self.row_passes else " (no limit)") + (
                             "" if not high else "  <- WARNING above the limit" + (", without --turn-boost too" if boost > 1 and before else "")))
            over += [n] if high and not before else []
        if over:
            raise SystemExit("\n".join(lines) + f"\nv2: --turn-boost {boost:g} takes rows of {', '.join(over)} above OPI_V2_ROW_PASSES={self.row_passes:g}. "
                             "Lower --turn-boost or the draw weights, or set OPI_V2_ROW_PASSES higher (0: no limit) on purpose.")
        return lines

    def reason_table(self, steps: int, batch: int, cooldown: float) -> list[str]:
        """Log lines for train.py: how often each labelled row is drawn in a run of this length (both phases), by its view
        and as one of its source's plain samples."""
        cool = self.cooldown().share if cooldown > 0 else self.share
        views = [n for n in self.names if n.endswith(REASON_SUFFIX)]
        if not views:
            return []
        limit = reason_limit()
        lines = [f"v2 reasoning passes over {steps:,} steps of {batch}, the last {cooldown:.0%} as the cool-down "
                 f"(limit {f'{limit:g}' if limit > 0 else 'off'}):",
                 f"  {'':22}{'rows':>10}{'main':>8}{'cool':>8}{'view':>8}{'plain':>8}{'passes':>8}"]
        for n in views:
            rows = len(self.sources[n])
            v, s = view_passes(self.share[n], cool.get(n, 0.0), rows, steps, batch, cooldown), n.removesuffix(REASON_SUFFIX)
            p = view_passes(self.share.get(s, 0.0), cool.get(s, 0.0), len(self.sources[s]), steps, batch, cooldown) if s in self.sources else 0.0
            x = v + p
            lines.append(f"  {n.removesuffix(REASON_SUFFIX):22}{rows:>10,}{100 * self.share[n]:7.2f}%{100 * cool.get(n, 0.0):7.2f}% {v:7.1f} {p:7.1f} {x:7.1f}"
                         + ("  <- WARNING above the limit" if x > 1.05 * (limit or REASON_PASSES) else ""))
        lines.append(f"  {'all':22}{'':10}{100 * sum(self.share[n] for n in views):7.2f}%{100 * sum(cool.get(n, 0.0) for n in views):7.2f}%")
        return lines

    def describe(self) -> list[str]:
        """Log lines: every source's share of the draws and rows, and the shares by group."""
        by: dict[str, float] = {}
        for n in self.names:
            by[group_of(n)] = by.get(group_of(n), 0.0) + self.share[n]
        reason = sum(self.share[n] for n in self.names if n.endswith(REASON_SUFFIX))
        return [", ".join(f"{n} {100 * self.share[n]:.1f}% of draws, {len(s):,} rows" for n, s in zip(self.names, self.sets))
                + f"; pool {len(self):,}" + (f" (at a stride: {', '.join(self.subsampled)})" if self.subsampled else ""),
                "by group: " + ", ".join(f"{r} {100 * v:.1f}%" for r, v in sorted(by.items(), key=lambda x: -x[1]))
                + f"; {100 * reason:.1f}% of draws on reasoning samples"]

    def locate(self, i: int) -> tuple[int, int]:
        if i >= len(self):                            # a row by its own number (the class text)
            r = i - len(self)
            k = int(np.searchsorted(self.raw, r, side="right") - 1)
            return k, int(r - self.raw[k])
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        j = i - int(self.offsets[k])
        if k in self.first:
            return k, int(np.searchsorted(self.first[k], j, side="right") - 1)
        return k, int(j * int(self.L[k]) // int(self.n[k]))

    def get(self, i: int, draw=None) -> dict:
        k, row = self.locate(int(i))
        s = self.sets[k].get(row, draw)
        if "fps" not in s:                            # Bridge through the model side's BridgeV2Source
            s["fps"] = 5.0
            s["time"] = s["value"]["frame"] / 5.0 if s.get("value") else None
            if s.get("value") is not None:
                s["value"].update(fps=5.0, time=s["time"])
        s["source"], s["index"] = self.names[k], int(i)
        return s

    def outline(self, i: int, draw=None) -> dict:
        k, row = self.locate(int(i))
        return self.sets[k].outline(row, draw)

    def chunk_turns(self, i: int, x) -> tuple[float, float, float] | None:
        """chunk_turns() of sample i for the model's chunk x: train.py's validation (v2.turn_rows)."""
        k, row = self.locate(int(i))
        return chunk_turns(self.sets[k].f, int(frame_rows_of(self.sets[k], [row])[0]), x)

    def other_instruction(self, i: int, draw: int = 0):
        k, row = self.locate(int(i))
        fn = getattr(self.sets[k], "other_instruction", None)
        if fn is not None and k in self.first:        # as often as the true draws show it (wrong_text.py)
            return fn(row, draw, lambda g: self.pick(k, g))
        return fn(row, draw) if fn is not None else None

    def fast_settings(self) -> dict:
        """What this run's FAST codes depend on, to compare with what the tokenizer was fitted on (fast_record.problems):
        the settings, and the action statistics of every source that gets codes."""
        out, stats = {}, {}
        for name, s in zip(self.names, self.sets):
            f = getattr(s, "f", None)
            if name.endswith(REASON_SUFFIX) or f is None:            # a view reads its base's frames
                continue
            if isinstance(f, V2Frames):
                if f.role not in ("bc", HUMAN_POSE) or f.video_only:
                    continue
                now = fast_options(f.opts, f.action_clip)
                stats[name] = f.action_stats
            else:
                now = dict(action_clip=float(f.norm.action_clip), action_scale=f.norm.action_scale)
                stats[name] = fast_record.bridge_hash(f.norm)
            for k, v in now.items():
                if out.setdefault(k, v) != v:
                    raise RuntimeError(f"{name}: {k} {v}, another source of the mix has {out[k]}")
        return dict(out, stats=stats)

    def so100_scales(self) -> dict:
        """{source: {stats key: [5]}}: the scales of the relative SO-100 targets ("" for a set without its own); {} without any."""
        return {n: f.rel_scale for n, s in zip(self.names, self.sets)
                if not n.endswith(REASON_SUFFIX) and (f := getattr(s, "f", None)) is not None and getattr(f, "rel_scale", None)}

    def so100_settings(self) -> dict:
        """What the run's SO-100 family trains on, for its checkpoints: so100_relative (None: no SO-100 source here), so100_scale (the
        five degrees that count as 1, or "symmetric": each set's own, in so100_scales; None: absolute targets), so100_degrees (with five
        degrees: what a unit of a set in -100 ... 100 is, SO100_DEGREES) and so100_arm (the function of that name: the typical
        arm, for a server with a new one)."""
        fs = [f for n, s in zip(self.names, self.sets) if not n.endswith(REASON_SUFFIX) and isinstance(f := getattr(s, "f", None), V2Frames)
              and f.info["embodiment"] == "so100"]
        if not fs:
            return dict(so100_relative=None, so100_scale=None, so100_degrees=None, so100_arm={})
        kinds = {(bool(f.opts.so100_relative), f.opts.so100_scale if f.opts.so100_relative else None) for f in fs}
        if len(kinds) > 1:
            raise RuntimeError(f"the SO-100 sources of the mix are scaled in {len(kinds)} ways: {sorted(kinds, key=str)}")
        relative, how = kinds.pop()
        own = how in (None, "symmetric")
        return dict(so100_relative=relative, so100_scale=how if own else [float(x) for x in how.split(",")],
                    so100_degrees=None if own else SO100_DEGREES.tolist(), so100_arm=so100_arm([f.arm_ranges for f in fs]))

    def so100_record(self) -> dict:
        """Which way this run takes the community SO-100 sets, for its checkpoints (train.settle_so100; sim_server.py compares it):
        their sources, the verdict file's digest (None: none used), the slots turned over per set, and the uploaders whose
        gripper is turned over (sources.GRIPPER_LOW_OPEN_OWNERS)."""
        from so100_calib import digest
        from sources import GRIPPER_LOW_OPEN_OWNERS
        fs = {f.source: f for s in self.sets if isinstance(f := getattr(s, "f", None), V2Frames) and SOURCES[f.source].kind == "community"}
        files = {digest(f.opts.calib) if f.calib else None for f in fs.values()}
        if len(files) > 1:
            raise RuntimeError(f"the community sources of the mix use {len(files)} different verdict files of so100_calib.py")
        turned = {k: list(v) for f in fs.values() for k, v in f.calib_turn.items() if k.split("/")[0] in fs}
        return dict(sources=sorted(fs), calib=next(iter(files), None), turned=dict(sorted(turned.items())), gripper_low_open=list(GRIPPER_LOW_OPEN_OWNERS))

    def key_stats(self) -> dict:
        """{source: {statistics entry: hash}} of the packed policy sources, for the policy server (fast_record.key_hashes)."""
        f = {n: s.f for n, s in zip(self.names, self.sets) if not n.endswith(REASON_SUFFIX) and isinstance(getattr(s, "f", None), V2Frames)}
        return {n: dict(x.key_stats) for n, x in f.items() if x.role in ("bc", HUMAN_POSE) and not x.video_only}

    def fast_report(self, fast, n: int = 64) -> tuple[list[str], list[str]]:
        """(log lines, problems) for train.py at start: which tokenizer each source's codes come from
        and what share of sampled chunks get codes. A problem (train.py stops on any) is a
        behaviour-cloning source without codes, a robot tag the tokenizer does not know, or a
        tokenizer folder whose tokenizers.json says all_pass false. Without codes the LM gets no
        action signal on that source: the action expert reads it behind a stop-gradient."""
        lines, problems = [], []
        multi = is_multi(fast)
        if fast is None:
            problems.append("no FAST tokenizer")
        elif multi:
            man = fast.manifest
            bad = sorted(k for k, v in man.get("robots", {}).items() if not v.get("passes", False))
            lines.append(f"FAST: refit tokenizers ({len(man.get('robots', {}))} robots: "
                         f"{', '.join(sorted(man.get('robots', {})))}); all_pass {man.get('all_pass')}")
            if not man.get("all_pass", False):
                problems.append(f"tokenizers.json says all_pass false (failing: {', '.join(bad) or '?'})")
        else:
            lines.append("FAST: v1's Bridge tokenizer (not a fast_refit.py folder): only Bridge gets codes")
        for name, src in zip(self.names, self.sets):
            share = f"{100 * self.share[name]:.1f}% of draws"
            if hasattr(getattr(src, "base", src), "fast_coverage"):       # a ReasonView: as its base
                c = src.fast_coverage(n) if src.fast is not None else dict(tags=src.f.tags_of(src.f.ep_start),
                                                                         bc=src.f.role in ("bc", HUMAN_POSE), share=0.0, n=0, codes_mean=0.0)
                if src.f.role == VIDEO_ONLY:
                    lines.append(f"FAST coverage {name} ({share}, video only): no actions, no codes")
                    continue
                unknown = [t for t in c["tags"] if not multi or t not in fast.manifest.get("robots", {})]
                lines.append(f"FAST coverage {name} ({share}, {'bc' if c['bc'] else 'value only'}): tags "
                             f"{', '.join(c['tags'])}; {100 * c['share']:.1f}% of {c['n']} sampled chunks get codes"
                             + (f" (mean {c['codes_mean']:.1f})" if c["share"] else "")
                             + (f"; tokenizer does not know {', '.join(unknown)}" if unknown else ""))
                if c["bc"] and (unknown or c["share"] == 0):
                    problems.append(f"{name} has no FAST codes" + (f" (unknown tags {', '.join(unknown)})" if unknown else ""))
            else:                                     # Bridge through the model side's BridgeV2Source
                has = getattr(src, "fast", None) is not None
                lines.append(f"FAST coverage {name} ({share}, bc): " + ("codes on every sample" if has else "NO codes"))
                if not has:
                    problems.append(f"{name} has no FAST codes")
        return lines, problems

    def frame_importance(self, ratio: float = 0.2, mode: str = "snap"):
        """FrameSkip over the pool (v2.Pruned): (int [len(self)], pool slot -> the slot to draw instead,
        {source: info}). Each source keeps its slots, so the mix's shares are unchanged; a slot of a
        source with an importance_map moves to the first slot of the row that map gives (a subsampled
        source: to that row itself, an index past the pool). mode "uniform" is refused with draw weights: it pairs a
        source's rows with its kept rows by rank, across episodes, so an episode would lose its weight."""
        if mode != "snap" and self.row_weights:
            raise ValueError(f"--fi-draw {mode} would undo the draw weights of {', '.join(self.row_weights)} (OPI_V2_AGIBOT_STATIC_WEIGHT, "
                             "OPI_V2_TASK_TEMP): use --fi-draw snap, or leave those options out")
        out = np.arange(len(self), dtype=np.int64 if self.span >= 2 ** 31 else np.int32)
        info = {}
        for k, (name, src) in enumerate(zip(self.names, self.sets)):
            fn = getattr(src, "importance_map", None)
            m, inf = fn(ratio, mode) if fn is not None else (None, dict(pruned=False, why="no importance_map"))
            info[name] = inf
            if m is None:
                continue
            a, n, L = int(self.offsets[k]), int(self.n[k]), int(self.L[k])
            f = self.first.get(k)
            rows = (np.arange(n, dtype=np.int64) * L) // n if f is None else np.repeat(np.arange(L), np.diff(f))
            to = np.asarray(m, np.int64)[rows]
            stay = to == rows
            if f is None:
                to = a + np.minimum(-(-to * n // L), n - 1) if n >= L else len(self) + self.raw[k] + to
            else:
                to = np.where(f[to + 1] > f[to], a + f[to], len(self) + self.raw[k] + to)
            out[a:a + n] = np.where(stay, out[a:a + n], to)       # else the first slot of the new row
        return out, info

    def partner(self, i: int) -> int:
        k, row = self.locate(int(i))
        p = self.sets[k].partner(row)
        if p < 0:
            return -1
        f = self.first.get(k)
        if f is not None and f[p + 1] > f[p]:
            return int(self.offsets[k]) + int(f[p])
        if f is not None or self.n[k] < self.L[k]:               # subsampled: the row itself
            return len(self) + int(self.raw[k]) + int(p)
        slot = -(-p * int(self.n[k]) // int(self.L[k]))          # the first slot of row p
        return int(self.offsets[k]) + slot


def mix_weights(samples: dict[str, float], alpha: float = 0.43, floor: dict[str, float] | None = None,
                cap: dict[str, float] | None = None) -> dict[str, float]:
    """π0's rule: weight each source by n^alpha (n = its samples); then guaranteed shares (floor)
    and ceilings (cap), as fractions of 1, with the rest shared out in proportion to n^alpha."""
    floor, cap = dict(floor or {}), dict(cap or {})
    w = {k: float(n) ** alpha for k, n in samples.items() if n > 0}
    fixed: dict[str, float] = {}
    share: dict[str, float] = {}
    for _ in range(len(w) + 1):
        free = {k: v for k, v in w.items() if k not in fixed}
        room = 1.0 - sum(fixed.values())
        tot = sum(free.values())
        share = {k: room * v / tot for k, v in free.items()} if tot else {}
        changed = False
        for k, s in share.items():
            if k in floor and s < floor[k]:
                fixed[k], changed = floor[k], True
            elif k in cap and s > cap[k]:
                fixed[k], changed = cap[k], True
        if not changed:
            break
    return {**fixed, **share}


def group_of(name: str) -> str:
    """The group of MIX_GROUPS a source (or its reasoning view) counts towards; a source outside the table by its
    role and robot; "?" for a name nothing knows."""
    name = name.removesuffix(REASON_SUFFIX)
    if name in GROUP_OF:
        return GROUP_OF[name]
    if name not in SOURCES:
        return "?"
    role = SOURCES[name].role
    if role != "bc":
        return HUMAN if role in (VIDEO_ONLY, HUMAN_POSE) else VALUE_POOL
    return {"widowx": "WidowX", "franka": "Franka", "google_robot": "Google", "so100": "SO-100/101",
            "so101": "SO-100/101"}.get(tag_of(name), "Bimanual")


def is_failure(name: str) -> bool:
    """A source of the value pool: real or simulated failures, and the wins paired with them."""
    return group_of(name) == VALUE_POOL


def regroup(weights: dict[str, float], present) -> dict[str, float]:
    """The mix over the sources that are here (`present`): a missing source's share goes to the others of its
    group in proportion; the share of a group with none here goes to the other groups in proportion. The
    total stays that of `weights`."""
    present = set(present)
    whole: dict[str, float] = {}
    here: dict[str, float] = {}
    for n, v in weights.items():
        g = group_of(n)
        whole[g] = whole.get(g, 0.0) + v
        here[g] = here.get(g, 0.0) + (v if n in present else 0.0)
    live = sum(whole[g] for g in whole if here[g] > 0)
    tot = sum(weights.values())
    return {n: v * whole[group_of(n)] / here[group_of(n)] * tot / live if here[group_of(n)] > 0 else 0.0
            for n, v in weights.items() if n in present}


def without_failures(weights: dict[str, float]) -> dict[str, float]:
    """The mix, or with $OPI_V2_FAILURES=off the mix without its value-only sources."""
    off = os.environ.get("OPI_V2_FAILURES", "on").strip().lower() in ("off", "0", "no")
    return {k: v for k, v in weights.items() if not (off and is_failure(k))}


def cooldown_weights(weights: dict[str, float], failures: float = COOLDOWN_FAILURES,
                     human: float = COOLDOWN_HUMAN) -> dict[str, float]:
    """A mix for the cool-down phase: the value pool scaled down to `failures` of all draws together and human
    video to `human` (each left alone if it holds less), every demonstration source up by one factor, so the
    robots keep their shares of the demonstrations. Sums to 1."""
    tot = sum(weights.values())
    kind = {k: group_of(k) if group_of(k) in (VALUE_POOL, HUMAN) else "" for k in weights}
    was = {g: sum(v for k, v in weights.items() if kind[k] == g) / tot for g in (VALUE_POOL, HUMAN, "")}
    if was[""] <= 0:                                  # no demonstrations to give the share to
        return {k: v / tot for k, v in weights.items()}
    new = {VALUE_POOL: min(was[VALUE_POOL], failures), HUMAN: min(was[HUMAN], human)}
    new[""] = 1 - sum(new.values())
    return {k: v / tot * (new[kind[k]] / was[kind[k]] if was[kind[k]] else 0.0) for k, v in weights.items()}


COOLDOWN_MIX = cooldown_weights(DEFAULT_MIX)


def reason_weights(available, mix: dict[str, float] | None = None, robot: dict[str, str] | None = None) -> dict[str, float]:
    """Shares of the reasoning draws for the sources in `available` that have labels: REASON_MIX, with
    a missing source's share given to the present sources of the same robot (in proportion to their
    own shares), and a robot with no labelled source dropped and the rest scaled up. Sums to 1 (empty
    when no source in REASON_MIX is available)."""
    if mix is None or robot is None:
        every, robots = reason_tables()
        mix, robot = every if mix is None else mix, robots if robot is None else robot
    mix, robot = dict(mix), dict(robot)
    have = [s for s in mix if s in set(available) and mix[s] > 0]
    by_robot: dict[str, float] = {}
    for s, w in mix.items():
        by_robot[robot.get(s, s)] = by_robot.get(robot.get(s, s), 0.0) + w
    live = {r for r in (robot.get(s, s) for s in have)}
    total = sum(by_robot[r] for r in live)
    out = {}
    for s in have:
        r = robot.get(s, s)
        inside = sum(mix[x] for x in have if robot.get(x, x) == r)
        out[s] = by_robot[r] / total * mix[s] / inside
    return out


def reason_share(cooldown: bool = False) -> float:
    v = os.environ.get("OPI_V2_REASON_SHARE_COOLDOWN" if cooldown else "OPI_V2_REASON_SHARE")
    return float(v) if v else REASON_SHARE_COOLDOWN if cooldown else REASON_SHARE


def labelled_in(sources) -> list[str]:
    """The sources of a mix that have a reasoning view."""
    return [n.removesuffix(REASON_SUFFIX) for n in sources if n.endswith(REASON_SUFFIX)]


def with_reasoning(weights: dict[str, float], labelled, share: float | None = None,
                   mix: dict[str, float] | None = None) -> dict[str, float]:
    """The mix with "<source>+reason" views at `share` of all draws, split by reason_weights, each taken out
    of its own source's share: source and view together keep the source's share, so no robot's changes. At
    most REASON_CAP of a source goes to its view; the excess goes to the labelled sources with room, the same
    robot's first (when none has room, fewer than `share` of the draws carry reasoning). Sums to 1."""
    share = reason_share() if share is None else share
    tot = sum(weights.values())
    w = {k: v / tot for k, v in weights.items()}
    rw = reason_weights([s for s in labelled if w.get(s, 0) > 0], mix)
    if not rw or share <= 0:
        return dict(weights)
    cap = {s: REASON_CAP * w[s] for s in rw}
    got = {s: min(share * v, cap[s]) for s, v in rw.items()}

    def spill(extra: float, names) -> float:
        """Give `extra` to the names with room, by their shares of the reasoning; what is left over."""
        while extra > 1e-12:
            room = [s for s in names if cap[s] - got[s] > 1e-12]
            if not room:
                break
            part, extra0, extra = sum(rw[s] for s in room), extra, 0.0
            for s in room:
                give = extra0 * rw[s] / part
                take = min(give, cap[s] - got[s])
                got[s] += take
                extra += give - take
        return extra

    left = 0.0
    robot = reason_tables()[1]
    for r in dict.fromkeys(robot.get(s, s) for s in rw):
        mine = [s for s in rw if robot.get(s, s) == r]
        left += spill(sum(share * rw[s] - got[s] for s in mine), mine)
    spill(left, list(rw))
    return {**{k: v - got.get(k, 0.0) for k, v in w.items()}, **{s + REASON_SUFFIX: v for s, v in got.items()}}


def reason_limit() -> float:
    v = os.environ.get("OPI_V2_REASON_PASSES")
    return float(v) if v else REASON_PASSES


def view_passes(main: float, cool: float, rows: int, steps: int, batch: int, cooldown: float) -> float:
    """How often each of a view's rows is drawn: its share of the draws in the main phase and in the cool-down."""
    return steps * batch * ((1 - cooldown) * main + cooldown * cool) / rows


def reason_keep(weights: dict[str, float], rows: dict[str, int], limit: float | None = None, sizes: dict[str, int] | None = None) -> dict[str, float]:
    """{source: factor below 1} for the views (rows: labelled samples of each source) whose rows would be drawn more than
    `limit` times over REASON_RUN, both phases counted. weights: the mix before with_reasoning. sizes: all samples of each
    source; a labelled row is one of them and is drawn there too, so those passes count towards the limit (0 for a view
    whose source alone reaches it). Without sizes only the view's own draws count."""
    limit = reason_limit() if limit is None else limit
    if limit <= 0 or not rows:
        return {}
    main = with_reasoning(weights, list(rows), reason_share())
    cool = with_reasoning(cooldown_weights(weights), list(rows), reason_share(cooldown=True))
    tot = sum(main.values()), sum(cool.values())
    later, tot_w = cooldown_weights(weights), sum(weights.values())
    out = {}
    for s, n in rows.items():
        x = view_passes(main.get(s + REASON_SUFFIX, 0.0) / tot[0], cool.get(s + REASON_SUFFIX, 0.0) / tot[1], n, **REASON_RUN)
        room = limit
        if sizes is not None:
            # every sample of s is drawn `whole` times without a view; a view of x passes adds x to its rows and takes x n / size
            # from every row of s, so a labelled row comes round whole + x (1 - n / size) times
            room -= view_passes(weights.get(s, 0.0) / tot_w, later.get(s, 0.0), sizes[s], **REASON_RUN)
            x *= 1 - n / sizes[s]
        if x > max(room, 0.0) + 1e-12:
            out[s] = max(room, 0.0) / x
    return out


def scale_reasoning(weights: dict[str, float], keep: dict[str, float]) -> dict[str, float]:
    """The mix with the views in `keep` scaled by their factor; each source's plain samples take what its view gives up."""
    w = dict(weights)
    for s, f in keep.items():
        v = w.get(s + REASON_SUFFIX, 0.0)
        if v > 0:
            w[s + REASON_SUFFIX] = f * v
            w[s] += (1 - f) * v
    return w


def reason_index(rows) -> dict[int, list]:
    """Reasoning rows (reasoning.parquet as dicts) -> {episode: [(frame, row)] sorted by frame}."""
    by: dict[int, list] = {}
    for r in rows:
        by.setdefault(int(r["episode_index"]), []).append((int(r["frame"]), r))
    return {e: sorted(v, key=lambda x: x[0]) for e, v in by.items()}


def reason_at(rows, j):
    """The reasoning dict of frame (grid row) j, as stages/02-base-vla/v2.reason_at builds it: the
    keyframe's own text at a keyframe (role "task" or "motion"), else the latest keyframe's as
    context; the input memory at a motion or context frame is the latest task step's output."""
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


REASON_COLUMNS = ["episode_index", "frame", "is_task", "memory_in", "effort", "think", "subtask", "memory_out", "motion",
                  "latest_subtask"]


def load_reasoning(path) -> list[dict]:
    """The rows of a reasoning.parquet, with every claim that the task is over taken out except on the last task step of a
    successful episode, without the steps that the sensors contradict (dropped_steps.json beside it) and, for Bridge, without the
    gripper points that lie on something else (all in stages/00-set-the-table/data/reason_ends.py)."""
    return _reason_ends().load_clean(path, REASON_COLUMNS, ("instruction",), drops=True, grip=True)


# The words of a motion text that say which way a joint goes, each with the word for the other way. After the joint's name, any joint:
_SIGNS = {"plus": "minus", "+": "-", "up": "down", "positive": "negative"}
_ELBOW_SIGNS = {"out": "in", "right": "left", "forward": "back"}      # the shoulder's left and right are its pan
_UPS = {"lift": "lower", "lifts": "lowers", "lifting": "lowering", "raise": "lower", "raises": "lowers", "raising": "lowering"}
_BENDS = {"extend": "retract", "extends": "retracts", "extending": "retracting", "bend": "extend", "bends": "extends", "bending": "extending",
          "reduce": "extend", "reduces": "extends", "reducing": "extending"}


def _both_ways(pairs: dict) -> dict:
    return {**{v: k for k, v in reversed(pairs.items())}, **pairs}


_ELBOW_SIGNS = _both_ways({**_SIGNS, **_ELBOW_SIGNS})
_SIGNS, _UPS = _both_ways(_SIGNS), _both_ways(_UPS)
_ELBOW_VERBS = {**_UPS, **_both_ways(_BENDS)}
_any = lambda words: "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
_END = r"(?![\w+-])"
_ELBOW = r"elbow(?:\s+flex)?"
_NAMED = rf"(?!\s+(?:pan|lift|flex|{_any(_ELBOW_SIGNS)}){_END})"        # "lift shoulder up": "lift" names the joint there
_VERB = {1: re.compile(rf"\b({_any(_UPS)})(\s+(?:the\s+)?shoulder\b){_NAMED}", re.I), 2: re.compile(rf"\b({_any(_ELBOW_VERBS)})(\s+(?:the\s+)?elbow\b){_NAMED}", re.I)}
# The shoulder's lift is "shoulder lift", "lift shoulder" or a bare "lift" ("lift up the cup" is the task's); "shoulder up" is the lift too, but
# "shoulder plus" is the pan ("pan shoulder plus").
_SIGN = {1: re.compile(rf"\b((?:(?:shoulder\s+lift|lift\s+shoulder|lift)\s+|(?<!pan )shoulder\s+(?=up\b|down\b)))({_any(_SIGNS)}){_END}(?!\s+(?:the|an?|it)\b)", re.I),
         2: re.compile(rf"\b({_ELBOW}\s+)({_any(_ELBOW_SIGNS)}){_END}", re.I)}
_AND = r"(\s*,?\s*and\s+)"
_SHARED_SIGN = re.compile(rf"(?<!lift )(?<!lower )(?<!raise )\b(shoulder(?:\s+lift)?|{_ELBOW}){_AND}(the\s+)?(shoulder(?:\s+lift)?|{_ELBOW})(\s+)({_any(_SIGNS)}){_END}", re.I)
_SHARED_VERB = re.compile(rf"\b({_any(_ELBOW_VERBS)})(\s+(?:the\s+)?)(shoulder|elbow){_AND}(the\s+)?(shoulder|elbow)\b{_NAMED}", re.I)


def _other(word: str, table: dict) -> str:
    new = table[word.lower()]
    return new.capitalize() if word[0].isupper() else new


def _apart(m) -> str:
    """A direction said once of shoulder and elbow, said of each."""
    if m.re is _SHARED_SIGN:
        a, joint, the, b, gap, way = m.groups()
        return m[0] if a[0].lower() == b[0].lower() else f"{a}{gap}{way}{joint}{the or ''}{b}{gap}{way}"
    verb, the, a, joint, the2, b = m.groups()
    return m[0] if a.lower() == b.lower() else f"{verb}{the}{a}{joint}{verb.lower()} {the2 or ''}{b}"


def turn_text(text: str | None, slots=(1,)) -> str | None:
    """A motion text with the directions of the slots the Normaliser turns over turned over too (1 shoulder_lift, 2
    elbow_flex): reason_v2.py wrote it from the raw joint readings ("shoulder lift plus", "lift +", "shoulder
    up", "lower shoulder", "elbow -", "extend elbow", "elbow out"). A direction that shoulder and elbow share ("shoulder and elbow
    down") is said of each when only one of them turns. The other joints' words stay."""
    if not text:
        return text
    if (1 in slots) != (2 in slots):
        text = _SHARED_VERB.sub(_apart, _SHARED_SIGN.sub(_apart, text))
    for slot, verbs, signs in ((1, _UPS, _SIGNS), (2, _ELBOW_VERBS, _ELBOW_SIGNS)):
        if slot in slots:
            text = _VERB[slot].sub(lambda m: _other(m[1], verbs) + m[2], text)
            text = _SIGN[slot].sub(lambda m: m[1] + _other(m[2], signs), text)
    return text


class ReasonView:
    """The samples of a source (V2Source, or the model side's BridgeV2Source) that have reasoning labels,
    as a source of their own for V2Mix: get() is the base sample with `reason` set from the labels,
    partner() maps the base partner into the view (-1 if that sample has no labels). Samples count from
    an episode's first keyframe; those of a step without reasoning (a row's `until`, reason_ends.drop_steps) are not in the view, only
    in the base. Where the base crops the picture at random, the points in the text move with it
    (reason_ends.crop_reason).

    Three row numbers are in play, and mixing them up puts a text on the wrong picture without an error:
    the labels name the row as packed (V2Frames.stored_row, not the row after OPI_V2_TRIM); self.rows
    holds sample numbers of the base (its get, partner and other_instruction take those, not frame rows:
    with OPI_V2_IDLE or half-weight sets sample k is frame row base.row(k)); frame_rows holds the frame
    rows of the view's samples. A keyframe that is trimmed off or not sampled gives no sample of its own;
    the rows after it carry it as context, as always."""

    def __init__(self, base, reasoning):
        self.base = base
        f = base.f
        # Episode by episode: all of ArmnetBench, and the community sets so100_calib.py marks "flip" but not their neighbours.
        turned = {e: t for e, n in getattr(f, "norm_of", {}).items() if (t := getattr(n, "turn", ()))}
        if turned:
            reasoning = [dict(r, motion=turn_text(r["motion"], turned[e])) if (e := int(r["episode_index"])) in turned else r for r in reasoning]
        self.index = reason_index(reasoning)
        # Texts written with open and shut the wrong way round (sources.REASON_GRIPPER_WRONG) teach the opposite of the gripper's numbers.
        lied = [e for e in self.index if reason_gripper_wrong(getattr(f, "stats_key", {}).get(e, ""))]
        for e in lied:
            del self.index[e]
        if lied:
            print(f"v2 reasoning: {len(lied)} labelled episodes left out, their texts take open jaws for shut", flush=True)
        # Labels made for another packing of the store name other episodes: a chain whose own instruction is
        # not one of its episode's is left out.
        texts = getattr(f, "instructions", {})
        wrong = [e for e, rs in self.index.items() if e in texts and rs[0][1].get("instruction") is not None
                 and _task(rs[0][1]["instruction"]) not in {_task(t) for t in texts[e]}]
        for e in wrong:
            del self.index[e]
        sampled = getattr(base, "rows", None)                        # sample number -> frame row (None: the same)
        frame_rows = np.arange(len(f.ep)) if sampled is None else np.asarray(sampled)
        stored = getattr(f, "stored_row", None)
        self.stored = np.asarray(f.frame if stored is None else stored)      # frame row -> the row as packed
        ep, fr = np.asarray(f.ep)[frame_rows], self.stored[frame_rows]
        first = {e: rs[0][0] for e, rs in self.index.items()}
        start = np.array([first.get(int(e), 1 << 30) for e in ep], np.int64)
        inside = fr >= start
        gaps = {e: [(r["until"], rs[k + 1][0] if k + 1 < len(rs) else 1 << 30) for k, (_, r) in enumerate(rs) if "until" in r]
                for e, rs in self.index.items() if any("until" in r for _, r in rs)}
        for i in np.flatnonzero(inside & np.isin(ep, list(gaps))).tolist() if gaps else ():
            inside[i] = not any(a <= fr[i] < z for a, z in gaps[int(ep[i])])
        self.rows = np.flatnonzero(inside).astype(np.int64)
        self.frame_rows = frame_rows[self.rows]
        here = set(np.unique(np.asarray(f.ep)).tolist())
        marks = {(e, j) for e, rs in self.index.items() if e in here for j, _ in rs}
        got = set(zip(ep[self.rows].tolist(), fr[self.rows].tolist()))
        self.info = dict(episodes=len(set(ep[self.rows].tolist())), labelled=len(self.index), wrong_text=len(wrong),
                         keyframes=len(marks),
                         keyframes_sampled=len(marks & got))

    @property
    def f(self):
        return self.base.f

    @property
    def fast(self):
        return getattr(self.base, "fast", None)

    def __len__(self):
        return len(self.rows)

    def fast_coverage(self, n: int = 64, seed: int = 0) -> dict:
        """V2Source.fast_coverage over the view's own samples (fast_report reads a view of Bridge as Bridge)."""
        return coverage(self.f, sorted(set(np.asarray(self.f.ep)[self.frame_rows].tolist())),
                        lambda i: self.base.codes_at(int(self.rows[i])), len(self), n, seed)

    def importance_map(self, ratio: float = 0.2, mode: str = "snap"):
        return None, dict(pruned=False, why="reasoning samples")

    def other_instruction(self, i: int, draw: int = 0, pick=None):
        fn = getattr(self.base, "other_instruction", None)
        if fn is None:
            return None
        pick = pick or (lambda g: int(g.integers(len(self))))
        return fn(int(self.rows[i]), draw, lambda g: int(self.rows[pick(g)]))      # the texts of the labelled rows only

    def partner(self, i: int) -> int:
        p = self.base.partner(int(self.rows[i]))
        if p < 0:
            return -1
        k = int(np.searchsorted(self.rows, p))
        return k if k < len(self.rows) and self.rows[k] == p else -1

    def outline(self, i: int, draw=None) -> dict:
        row = int(self.frame_rows[i])
        return dict(self.base.outline(int(self.rows[i]), draw),
                    reason=reason_at(self.index.get(int(self.f.ep[row])), int(self.stored[row])))

    def get(self, i: int, draw=None) -> dict:
        s = self.base.get(int(self.rows[i]), draw)
        row = int(self.frame_rows[i])
        reason = reason_at(self.index.get(int(self.f.ep[row])), int(self.stored[row]))
        if draw is None and not isinstance(self.base, V2Source):      # BridgeV2Source crops by the row's number then
            draw = row
        aug = getattr(self.base, "augment", None)
        s["reason"] = _reason_ends().crop_reason(reason, aug, draw, *s["image"].shape[:2]) if aug is not None else reason
        return s


def reason_dir(args=None) -> Path:
    """Where reason_v2.py writes the v2 sets' labels: $OPI_V2_REASON_DIR, else
    <data root>/derived/reason-v2 (each source's labels in <source>/label-off/reasoning.parquet)."""
    d = os.environ.get("OPI_V2_REASON_DIR")
    if d:
        return Path(d)
    return store_root(args).parent.parent / "derived" / "reason-v2"


def parse_mix(text: str | None) -> dict[str, float] | None:
    """"bridge=0.3,droid=0.2" -> {"bridge": 0.3, "droid": 0.2}."""
    if not text:
        return None
    out = {}
    for part in text.split(","):
        k, _, v = part.partition("=")
        out[k.strip()] = float(v)
    return out


def build_mix(split, args=None, fast=None, augment=None, latents=None, weights=None, root=None,
              bridge=True) -> V2Mix:
    """Every packed source found under the store (those with meta/stats.json), plus Bridge through
    the model side's BridgeV2Source (its frames, reasoning and latents, as with --v2-data bridge).
    fast: v1's Bridge tokenizer gives codes on Bridge only; the refit tokenizer (fast_refit.MultiFast,
    fitted on chunks() below) gives codes on every robot it knows. $OPI_V2_MIX overrides the weights,
    $OPI_V2_SOURCES limits the sources. In a run with video (latents given) and args.video_all (train.py
    --video-all 1), every source's targets come as frames for the model side's encoder, cropped and jittered as
    the picture the model sees. With args.video_augment 0 (before 25 December) the frames are the stored ones and
    Bridge's targets come from the latent cache, which holds 300 validation episodes; without video_all only
    Bridge has video, from the cache.

    Reasoning (with --reasoning): Bridge's labels from --reasoning-parquet, every other source's from
    reason_dir()/<source>/label-off/reasoning.parquet when it exists. The labelled rows of each source
    become a view "<source>+reason" (ReasonView) and take REASON_SHARE of the draws, split by robot
    as REASON_MIX says, each out of its source's own share (with_reasoning); the plain sources then carry no
    reasoning. In the training split no view's rows are drawn more than REASON_PASSES times over the launch run
    (reason_keep), so fewer draws than REASON_SHARE carry reasoning. An $OPI_V2_MIX that names a "+reason" view is used as given.

    With args.vit_head_text, every source's samples carry the cached embedding of their instruction for the ViT head
    (Bridge: batches.require_text_table; the others: require_text_rows). A source that has instructions and lacks the
    cache, or a row of it, stops the run; one without any instruction gives none (the head's null vector).

    A weighted source that is not here (no store, or no loader for it in this checkout) is left out with a loud
    warning, and its share goes to its own group first (regroup)."""
    root = Path(root) if root is not None else store_root(args)
    video_on = latents is not None and bool(getattr(args, "video_all", 0))
    if video_on and getattr(args, "pad_mask", 1) == 0:
        video_on = False                              # without it the video tokens would read the empty chunk's noise
        print(f"v2 robot mix ({split}): WARNING --pad-mask 0: human video needs --pad-mask 1 and is left out", flush=True)
    only = os.environ.get("OPI_V2_SOURCES")
    only = set(only.split(",")) if only else None
    use_reason = bool(getattr(args, "reasoning", 0))
    same_view = bool(getattr(args, "video_augment", 1))
    sources, labels, label_files = {}, {}, {}
    opts = LoadOptions.from_env().resolved(root)
    if getattr(args, "hide_stitched_wrists", False):     # train.py's flag: the same as the variable
        opts = replace(opts, hide_stitched_wrists=True)
    state_clip = float(getattr(args, "state_clip", None) or STATE_CLIP)
    action_clip = float(getattr(args, "action_clip", None) or ACTION_CLIP)
    if getattr(args, "action_scale", None) not in (None, opts.action_scale):
        raise RuntimeError(f"the run has action_scale={args.action_scale}, the v2 loader OPI_V2_ACTION_SCALE={opts.action_scale}")
    if bridge and (only is None or "bridge" in only):
        import v2 as W                                # stages/02-base-vla, on the path inside train.py
        sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
        import episode_faults
        import junk_text
        from common import Paths
        from loader import BridgeFrames
        # The episodes whose instruction does not match the video leave every kind of draw, also in a run without --reasoning.
        # Bridge's numbers are the dataset's own, so no packing can shift them.
        path = getattr(args, "reasoning_parquet", None)
        bad = _reason_ends().mismatched(path) if path else {}
        open_end = _reason_ends().unfinished(path) if path else set()
        table = Paths(getattr(args, "data_root", None)).store_meta / "episode_table.parquet"
        no_task = junk_text.bridge_junk(table, split)
        faulty, texts = episode_faults.bridge(table, split)      # copies, wrong texts; the scenes' names out of the texts
        # Bridge's video targets at the same times as every source's (5 Hz rows)
        frames = BridgeFrames(split, root=getattr(args, "data_root", None),
                              future=tuple(int(round(5 * x)) for x in opts.video_seconds), state_clip=state_clip, action_clip=action_clip,
                              without={*bad, *no_task, *faulty}, wrap_turns=True, texts=texts, action_scale=opts.action_scale)
        if faulty or texts:
            print(f"bridge ({split}): {len(faulty):,} episodes left out for a listed fault ({', '.join(f'{k} {v:,}' for k, v in sorted(Counter(faulty.values()).items()))}); "
                  f"{len(texts)} texts lose their scene's name; {frames.turns_wrapped:,} rows with a 2 pi jump wrapped (episode_faults.py)", flush=True)
        if bad or no_task:
            print(mismatched_line("bridge", split, *frames.left_out)
                  + (f" or is not a task ({len(no_task):,}, {len(no_task.keys() - bad.keys()):,} of them only for that: junk_text.csv)" if no_task else ""), flush=True)
        text = None
        if getattr(args, "vit_head_text", False):
            from batches import require_text_table
            text = require_text_table(frames, smoke=getattr(args, "smoke", False))
        bfast = RobotFast(fast, "widowx") if is_multi(fast) and "widowx" in fast.manifest.get("robots", {}) else (
            None if is_multi(fast) else fast)
        sources["bridge"] = W.BridgeV2Source(frames, bfast, augment=augment if split == "train" else None,
                                             reasoning=None, latents=latents, video_past_end=opts.video_past_end,
                                             video="frames" if getattr(args, "video_all", 0) and same_view else "cache",
                                             text=text, text_seed=getattr(args, "seed", 0),
                                             text_dropout=getattr(args, "vit_text_dropout", 0.0) if split == "train" else 0.0,
                                             unrated=open_end)
        n = len(open_end & set(np.unique(frames.ep).tolist()))
        if n:
            print(f"bridge ({split}): {n:,} episodes end before their task is done (the reasoning labeller): no value data from them", flush=True)
        if opts.idle > 0:
            sources["bridge"] = ThinnedBridge(sources["bridge"], opts.idle)
            print(f"bridge ({split}): {100 * sources['bridge'].still_share:.1f}% of rows start a near-still chunk with no "
                  "gripper change and are not sampled", flush=True)
        if use_reason and getattr(args, "reasoning_parquet", None):
            labels["bridge"], fenced = episode_faults.scene_reasoning(load_reasoning(args.reasoning_parquet))
            if fenced:
                print(f"v2 reasoning ({split}): bridge: {len(fenced):,} labelled episodes give no reasoning, their texts work towards the scene's name "
                      "(episode_faults.scene_reasoning)", flush=True)
            label_files["bridge"] = _reason_ends().file_hash(args.reasoning_parquet)
            import reason_motion_bridge
            if not reason_motion_bridge.marked(args.reasoning_parquet):
                print(f"v2 reasoning ({split}): WARNING {args.reasoning_parquet} still says \"Stop.\" where the arm moves (64% of the \"Stop.\" "
                      "texts it trains on): run reason_motion_bridge.py on it", flush=True)
        elif use_reason:
            print(f"v2 reasoning ({split}): WARNING no labels for bridge (--reasoning-parquet)", flush=True)
    table = parse_mix(os.environ.get("OPI_V2_MIX")) or without_failures(weights or DEFAULT_MIX)
    # sources without a store (sources.Source.view_of): only those the mix or $OPI_V2_SOURCES asks for, whose store is then read as well
    views = [n for n, s in SOURCES.items() if s.view_of and (n in only if only is not None else table.get(n, 0) > 0)]
    seen_by = {SOURCES[n].view_of for n in views}
    rdir = reason_dir(args)
    known = args is not None or "OPI_V2_REASON_DIR" in os.environ      # else rdir is not this root's
    for name, src in SOURCES.items():
        if src.kind == "bridge" or src.view_of or (only is not None and name not in only and name not in seen_by):
            continue
        if name in ON_REQUEST and only is None and not any(v > 0 and n.removesuffix(REASON_SUFFIX) == name for n, v in table.items()):
            continue                                  # its store lies here, and this run did not ask for it
        if src.disabled:
            if (root / name).exists():
                print(f"v2 robot mix ({split}): WARNING {name} is packed here but disabled, so it is not loaded: {src.disabled}", flush=True)
            continue
        if src.role == VIDEO_ONLY and not video_on:   # it would train nothing in a run without video targets
            continue
        # a store that is not whole, or whose matched outcomes are uneven, is never left out of a run that asks for it (itself or a view of it, in
        # the mix or in $OPI_V2_SOURCES), and is no bar to one that does not
        asked = only is not None or name in seen_by or any(v > 0 and n.removesuffix(REASON_SUFFIX) == name for n, v in table.items())
        if name in MANIFEST_LAST and (root / name).is_dir():
            try:
                store_manifest.check(root / name)
            except RuntimeError as e:
                if asked:
                    raise
                print(f"v2 robot mix ({split}): WARNING {name}, which this mix does not name, is left out: {e}", flush=True)
                continue
        if (root / name / "meta" / "stats.json").exists():
            lab = rdir / name / "label-off" / "reasoning.parquet"
            try:
                fr = V2Frames(name, split, root=root, options=opts, state_clip=state_clip, action_clip=action_clip,
                              mismatched=_reason_ends().mismatched(lab) if known and lab.exists() else None)
            except EmptySplit as e:                   # drift() refuses it in the training mix
                print(f"v2 robot mix ({split}): WARNING {name} is left out: {e}", flush=True)
                continue
            except UnevenMatch as e:
                if asked:
                    raise
                print(f"v2 robot mix ({split}): WARNING {name}, which this mix does not name, is left out: {e}", flush=True)
                continue
            text = require_text_rows(fr, getattr(args, "smoke", False)) if getattr(args, "vit_head_text", False) else None
            sources[name] = V2Source(fr, augment=augment if split == "train" else None, latents=latents, fast=fast,
                                     text=text, text_seed=getattr(args, "seed", 0),
                                     text_dropout=getattr(args, "vit_text_dropout", 0.0) if split == "train" else 0.0,
                                     video="frames" if getattr(args, "video_all", 0) else "zeros", video_augment=same_view,
                                     past_end=opts.video_past_end,
                                     latent_stats=getattr(args, "latent_stats", "bridge") == "per_source",
                                     wrist=bool(getattr(args, "wrist", 0)))
            if not len(sources[name]):                # a store whose every chunk is near still
                del sources[name]
                continue
            if use_reason and lab.exists() and (why := _reason_ends().old_request(name, lab)):
                print(f"v2 reasoning ({split}): WARNING no labels for {name}: {lab} has {why}", flush=True)
            elif use_reason and lab.exists():
                labels[name] = load_reasoning(lab)
                label_files[name] = _reason_ends().file_hash(lab)
                if (drops := lab.with_name(_reason_ends().DROPPED)).exists():
                    label_files[f"{name} {drops.name}"] = _reason_ends().file_hash(drops)
            elif use_reason and name in reason_tables()[0]:
                print(f"v2 reasoning ({split}): WARNING no labels for {name} at {lab}", flush=True)
    for name in views:
        base = sources.get(SOURCES[name].view_of)
        if base is not None:
            from yam_mistakes import min_episodes
            try:
                sources[name] = MistakeView(base, name, min_episodes(bool(getattr(args, "smoke", False))))
            except EmptySplit as e:                   # asked for by name: its share would go to other sources, and no later check would say so
                raise RuntimeError(f"v2 robot mix ({split}): {name} cannot be made: {e}. Take it out of the mix (OPI_V2_MIX, OPI_V2_SOURCES), or "
                                   "for a small store set OPI_V2_MISTAKE_MIN_EPS") from e
    for name in seen_by if only is not None else ():
        if name not in only:                          # read for its view alone
            sources.pop(name, None)
    # before the reasoning views, which number their base's samples
    settle_outcomes(sources, split, {n.removesuffix(REASON_SUFFIX) for n, v in table.items() if v > 0})
    for name, rows in ((n, r) for n, r in labels.items() if n in sources):
        view = ReasonView(sources[name], rows)
        c = view.info
        print(f"v2 reasoning ({split}): {name}: {c['episodes']:,} of {c['labelled']:,} labelled episodes in this split, "
              f"{len(view):,} samples; {c['keyframes_sampled']:,} of {c['keyframes']:,} keyframes sampled (the rest are in "
              "idle rows)", flush=True)
        if c["wrong_text"]:
            print(f"v2 reasoning ({split}): WARNING {name}: {c['wrong_text']:,} chains left out: their instruction is not "
                  "their episode's (labels made for another packing of the store?)", flush=True)
        if len(view):
            sources[name + REASON_SUFFIX] = view
    absent = {}
    for n, v in table.items():
        s = n.removesuffix(REASON_SUFFIX)
        if v > 0 and n not in sources and (only is None or s in only) and (bridge or s != "bridge"):
            absent[n] = ("no loader for it in this checkout" if s not in SOURCES else
                         f"disabled: {SOURCES[s].disabled}" if SOURCES[s].disabled else
                         "no store" if not (root / (SOURCES[s].view_of or s) / "meta" / "stats.json").exists() else
                         "no labels" if s != n else
                         "human video needs --video-all 1 and --pad-mask 1" if group_of(s) == HUMAN and not video_on else
                         f"no {split} samples")
    named, table = table, regroup(table, sources)
    if absent:
        bar, tot = "!" * 100, sum(named.values())
        print(f"{bar}\nv2 robot mix ({split}): WARNING {len(absent)} sources of the mix are missing under {root}:", flush=True)
        for g in dict.fromkeys(group_of(n) for n in absent):
            gone = [n for n in absent if group_of(n) == g]
            alive = [n for n in table if group_of(n) == g and table[n] > 0]
            print(f"  {g}: {', '.join(f'{n} ({absent[n]})' for n in gone)}: {100 * sum(named[n] for n in gone) / tot:.1f}% of the "
                  f"draws go to {', '.join(alive) if alive else 'the other groups, in proportion: nothing of this group is here'}",
                  flush=True)
        print(bar, flush=True)
    w, keep = dict(table), {}
    if not any(k.endswith(REASON_SUFFIX) for k in w):
        w = with_reasoning(w, labelled_in(sources))
        if split == "train":                          # validation draws a fixed set once: nothing repeats there
            named_ = labelled_in(sources)
            keep = reason_keep(table, {s: len(sources[s + REASON_SUFFIX]) for s in named_}, sizes={s: len(sources[s]) for s in named_})
            w = scale_reasoning(w, keep)
            for s in (s for s, f in keep.items() if f == 0):
                print(f"v2 reasoning ({split}): WARNING no reasoning draws for {s}: its plain draws alone come round "
                      f"{reason_limit():g} times or more", flush=True)
    for line in mix_warnings(sources, {**named, **w}):
        print(f"v2 robot mix ({split}): WARNING {line}", flush=True)
    if why := weight_problem(opts):
        raise ValueError(why)

    def ready(draws=None):
        m = V2Mix(sources, w, row_weights=draws)
        # the approved mix, whatever $OPI_V2_MIX says
        m.table, m.target = table, dict(MIX_WITH_V4 if named.get("so100_v4", 0) > 0 else DEFAULT_MIX)
        m.reason_keep, m.label_files = keep, label_files
        return m
    mix, draws, on = ready(), {}, split == "train" and (opts.task_temp or opts.agibot_static_weight < 1)
    cool = mix.cooldown().share if on else {}
    for n in sources if on else ():                   # validation: every row alike, so runs with and without compare
        v = n + REASON_SUFFIX
        if n.endswith(REASON_SUFFIX) or not isinstance(sources[n], V2Source) or w.get(n, 0) <= 0:
            continue
        seen = np.unique(sources[n].f.ep[sources[v].frame_rows]).tolist() if w.get(v, 0) > 0 else ()
        draws[n], line = draw_weights(n, sources[n], view_passes(mix.share[n], cool.get(n, 0.0), len(sources[n]), **REASON_RUN), seen)
        if line:
            print(f"v2 draw weights ({split}): {line}", flush=True)
        if n == "agibot" and opts.agibot_static_weight < AGIBOT_LOW:
            print(agibot_warning(opts.agibot_static_weight), flush=True)
    if on:
        mix = ready(draws)
        mix.draw_options, mix.row_passes = opts.draw_options(), opts.row_passes
    if use_reason:                                    # a source that is not here at all is reported as missing instead
        mix.no_labels = [n for n in reason_tables()[0] if n in sources and n + REASON_SUFFIX not in sources]
    mix.quality_problems = opts.switched_off() + [p for s in mix.sets for p in getattr(s.f, "quality_problems", [])]
    said = any(getattr(s.f, "paraphrases", None) for s in mix.sets)
    mix.load_record = dict(opts.record(), paraphrases=hashlib.sha256(paraphrase_file().read_bytes()).hexdigest()[:16] if said else None)
    if opts.describe():
        print(f"v2 load-time options: {opts.describe()}", flush=True)
    for line in mix.describe():
        print(f"v2 robot mix ({split}): {line}", flush=True)
    if getattr(args, "wrist", 0):
        both = lambda s: wrist_share_of(s, both=True)
        print(f"v2 wrist views ({split}): " + ", ".join(
            f"{n} {100 * wrist_share_of(s):.1f}% of rows" + (f" (left and right: {100 * both(s):.1f}%)" if both(s) else "")
            if hasattr(s.f, "wrist_share") else f"{n} none" for n, s in zip(mix.names, mix.sets))
              + f"; {100 * wrist_draw_share(mix):.1f}% of draws before dropout, {100 * wrist_draw_share(mix, both=True):.1f}% with two views",
              flush=True)
    return mix


def check_drift(phases: dict, allow: bool = False) -> str:
    """For train.py at start: the share table of each phase's mix ({"main mix": V2Mix, "cool-down": V2Mix}) as text;
    SystemExit with the tables when a share is too high, or a source or its reasoning labels are missing (V2Mix.drift),
    unless allow (--allow-mix-drift)."""
    text, bad = [], []
    for name, mix in phases.items():
        lines, problems = mix.drift()
        text += [f"v2 mix check, {name}: real shares of the draws against the approved mix"] + ["  " + x for x in lines]
        bad += [f"  - {name}: {p}" for p in problems]
    text = "\n".join(text)
    if not bad:
        return text + "\nv2 mix check: no share is too high, no source is missing"
    why = "\n".join(bad)
    if not allow:
        raise SystemExit(f"{text}\nv2: the mix has drifted from the approved one:\n{why}\nPack the missing stores (or merge "
                         "their loaders). To train on this mix on purpose: --allow-mix-drift.")
    bar = "!" * 100
    return f"{text}\n{bar}\nWARNING --allow-mix-drift: training on a mix that has drifted from the approved one:\n{why}\n{bar}"


def check_stitched(mixes: dict, allow: bool = False) -> str:
    """For train.py at start with the wrist camera on ({"train": V2Mix, "val": V2Mix}): what to print, or SystemExit when any
    draws would take their two wrist views from an old stitched picture, unless allow (--allow-stitched-wrists)."""
    got = {name: stitched_report(m, name) for name, m in mixes.items()}
    text = "\n".join(x for x in got.values() if x)
    if not text:
        gone = sorted({n for m in mixes.values() for n, s in zip(m.names, m.sets) if getattr(s.f, "stitched_hidden", 0)})
        return ("v2 wrist views: no draw comes from an old stitched picture"
                + (f"; hidden, so without a wrist view there: {', '.join(gone)} (--hide-stitched-wrists)" if gone else ""))
    if not allow:
        raise SystemExit(f"{text}\nv2: two-arm stores without their wrist pairs. To train on half-width wrist views on purpose: "
                         "--allow-stitched-wrists.")
    return f"{text}\nWARNING --allow-stitched-wrists: training on them all the same"


def mix_warnings(sources: dict, weights: dict[str, float]) -> list[str]:
    """What the mix would leave out silently: a packed source it does not name (it gets no draws: name it in
    DEFAULT_MIX or $OPI_V2_MIX, at 0 to leave it out on purpose, as sim_practice is) and a weighted name that
    is no source (a typo)."""
    out = [f"{n} is packed but has no weight in the mix: it gets no draws" for n in sources
           if n not in weights and DEFAULT_MIX.get(n) != 0]
    known = set(SOURCES) | {"bridge"}
    out += [f"{n} in the mix is not a source this checkout knows" for n in weights if n not in known and weights[n] > 0
            and n not in DEFAULT_MIX and n.removesuffix(REASON_SUFFIX) not in known]
    return out


def rows_of(s):
    """The frame rows a source draws from, None for all of them."""
    return s.frame_rows if isinstance(s, ReasonView) else s.rows


def wrist_share_of(s, both: bool = False) -> float:
    """The share of a source's samples (V2Source or ReasonView) with a usable wrist view (both: with two); 0 for Bridge."""
    fn = getattr(s.f, "wrist_share", None)
    return fn(rows_of(s), both) if fn is not None else 0.0


def wrist_draw_share(mix: V2Mix, both: bool = False) -> float:
    """The share of the mix's draws that come with a wrist view (each source's share times its rows'); both: with two."""
    return float(sum(mix.share[n] * wrist_share_of(s, both) for n, s in zip(mix.names, mix.sets)))


def stitched_draws(mix: V2Mix) -> dict[str, tuple[float, float]]:
    """{source: (the share of its samples, the share of all draws) whose two wrist views are cut out of an old stitched
    picture}, for the sources that have any. Empty once every two-arm store has its pairs."""
    out = {}
    for n, s in zip(mix.names, mix.sets):
        fn = getattr(s.f, "stitched_share", None)
        x = fn(rows_of(s)) if fn is not None else 0.0
        if x:
            out[n] = (x, float(mix.share[n] * x))
    return out


def stitched_report(mix: V2Mix, split: str) -> str:
    """The banner for wrist views that are still half-width, "" without any."""
    got = stitched_draws(mix)
    if not got:
        return ""
    bar = "!" * 100
    shards = {n: len(s.f.stitched_shards) for n, s in zip(mix.names, mix.sets) if n in got}
    return (f"{bar}\nv2 wrist views ({split}): WARNING {100 * sum(d for _, d in got.values()):.1f}% of all draws take their two wrist views "
            "from an OLD STITCHED picture (128 columns per camera, cut in two and stretched to 256: half the detail across):\n"
            + "\n".join(f"  {n}: {100 * x:.1f}% of its samples ({shards[n]} shards), {100 * d:.1f}% of all draws" for n, (x, d) in got.items())
            + "\nPack wrist_left/ and wrist_right/ for these stores (stages/06-v2-data/README.md, \"Two wrist cameras\") before "
            f"a long run.\n{bar}")


def source(split, args=None, fast=None, augment=None, latents=None):
    """train.py --v2-data v2_frames:source (with stages/06-v2-data on PYTHONPATH): the main mix. OPI_V2_MIX_CACHE=<folder>
    builds it once and lets every GPU's process and every later start map the same file (mix_cache.py)."""
    import mix_cache
    return mix_cache.cached(split, args, store_root(args), dict(fast=fast, augment=augment, latents=latents),
                            lambda: build_mix(split, args, fast, augment, latents, weights=DEFAULT_MIX))


def source_cooldown(split, args=None, fast=None, augment=None, latents=None):
    """train.py --v2-data v2_frames:source_cooldown: the cool-down's mix from the first step (a short run that
    continues a finished one; within a run train.py moves to it by itself, --cooldown-frac)."""
    mix = build_mix(split, args, fast, augment, latents, weights=DEFAULT_MIX).cooldown()       # and its target
    for line in mix.describe():
        print(f"v2 robot mix ({split}, cool-down): {line}", flush=True)
    return mix


def fast_options(opts, action_clip) -> dict:
    # so100_scale only with the relative targets it scales: a tokenizer fitted without them stays good
    return dict(tags=opts.tags, fast_steps=opts.fast_steps, so100_relative=bool(opts.so100_relative), action_clip=float(action_clip),
                action_scale=opts.action_scale,
                **(dict(so100_scale=opts.so100_scale) if opts.so100_relative else {}))


def fast_fitted_on(root=None, data_root=None, options=None, action_clip=ACTION_CLIP) -> dict:
    """What a tokenizer fitted on chunks() with the same arguments was fitted on (fast_refit.py writes it into
    tokenizers.json; V2Mix.fast_settings is the run's side)."""
    root = Path(root) if root is not None else store_root(None if data_root is None else
                                                          type("A", (), {"data_root": data_root})())
    stats, opts = {}, options if options is not None else LoadOptions.from_env()
    for name, src in SOURCES.items():
        if src.kind != "bridge" and src.role in ("bc", HUMAN_POSE) and (root / name / "meta" / "stats.json").exists():
            if opts.so100_relative and json.load(open(H.meta_file(root / name, "info.json")))["embodiment"] == "so100":
                try:                                  # its scales are made at load time
                    stats[name] = V2Frames(name, "train", root=root, options=opts, action_clip=action_clip).action_stats
                except EmptySplit:                    # nothing to train on, so no codes either
                    pass
                continue
            stats[name] = fast_record.stats_hash(json.load(open(H.meta_file(root / name, "stats.json"))))
    try:
        sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
        import loader as L
        stats["bridge"] = fast_record.bridge_hash(L.Normaliser(L.load_stats(L.Paths(data_root)), action_scale=opts.action_scale))
    except FileNotFoundError:                         # no Bridge store here, as in chunks()
        pass
    return dict(fast_options(opts, action_clip), stats=stats)


def chunks(split="train", n=20_000, seed=0, root=None, data_root=None, weights=None, options=None, by="tag",
           action_clip=ACTION_CLIP):
    """For stages/02-base-vla/fast_refit.py --chunks v2_frames:chunks: {robot tag: float32 [N, T, D]}
    normalised action chunks of split, D the robot's own width (its used slots: 7, or 6 for SO-100
    and SO-101), T = 8, or the source's horizon with OPI_V2_FAST_STEPS=valid (Fractal: 5; its tag
    must then be its own, OPI_V2_TAGS=split). Within a tag the sources are drawn by their mix share;
    Bridge (widowx) comes from v1's BridgeFrames when its store exists. Steps past an episode's end
    hold still, as in training (V2Frames.chunk, loader.delta_chunk). The load-time options (load_options.py) apply as in
    training: filters, calibration, tags, relative targets, idle chunks left out.
    action_clip: the run's (train.py --action-clip).
    by="source": {(source, robot tag): chunks} instead, n of each source and tag, for the per-source check."""
    rng = np.random.default_rng((seed, 31, 0 if split == "train" else 1))
    root = Path(root) if root is not None else store_root(None if data_root is None else
                                                          type("A", (), {"data_root": data_root})())
    w = weights or DEFAULT_MIX
    pools: dict[str, list] = {}                       # tag -> [(weight, chunk function, rows, width mask)]
    for name, src in SOURCES.items():
        if src.kind == "bridge" or src.role not in ("bc", HUMAN_POSE) or not (root / name / "meta" / "stats.json").exists():
            continue                                  # failures do not shape the tokenizer
        try:
            fr = V2Frames(name, split, root=root, options=options, action_clip=action_clip)
        except EmptySplit:
            continue
        if fr.video_only:                             # a store without its hand poses
            continue
        tags = np.array([fr.tag[int(e)] for e in fr.ep] if not fr.human_pose else
                        [HAND_TAGS.get((bool(a), bool(b)), "") for a, b in fr.hands])
        sampled = np.ones(len(fr), bool)
        if fr.sample_rows is not None:                # OPI_V2_IDLE: the tokenizer sees what training sees
            sampled[:] = False
            sampled[fr.sample_rows] = True
        for tag in np.unique(tags):
            rows = np.flatnonzero((tags == tag) & sampled)
            if not len(rows):
                continue
            pools.setdefault((name, str(tag)) if by == "source" else str(tag), []).append((w.get(name, 0.0) or 1e-6, fr.chunk, rows, fr.sample_dim_mask(int(rows[0])), fr.fast_steps))
    try:
        sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
        from common import Paths
        from episode_faults import bridge as bridge_faults
        from loader import BridgeFrames, delta_chunk
        opts = options if options is not None else LoadOptions.from_env()
        bf = BridgeFrames(split, root=data_root, action_clip=action_clip, wrap_turns=True,
                          without=bridge_faults(Paths(data_root).store_meta / "episode_table.parquet", split)[0], action_scale=opts.action_scale)

        def bridge_chunk(i, bf=bf):
            s, L, j = int(bf.row_start[i]), int(bf.row_len[i]), int(bf.frame[i])
            idx = np.arange(j, j + bf.chunk_len)
            a = delta_chunk(bf.action, s, L, j, bf.chunk_len)
            return (bf.norm.action(a) if bf.norm is not None else a).astype(np.float32), idx < L
        rows = np.flatnonzero(~bridge_still(bf, opts.idle)) if opts.idle > 0 else np.arange(len(bf))
        pools[("bridge", "widowx") if by == "source" else "widowx"] = [(1.0, bridge_chunk, rows, np.ones(7, bool), bf.chunk_len)]
    except Exception as e:                            # no Bridge store here (a laptop test)
        print(f"chunks: Bridge left out ({type(e).__name__})", flush=True)
    out = {}
    for tag, parts in pools.items():
        steps = {x[4] for x in parts}
        if len(steps) > 1:
            raise ValueError(f"tag {tag}: sources with {sorted(steps)} FAST steps share it; set OPI_V2_TAGS=split")
        p = np.array([x[0] for x in parts], np.float64)
        which = rng.choice(len(parts), n, p=p / p.sum())
        got = []
        for k, cnt in zip(*np.unique(which, return_counts=True)):
            _, fn, rows, dm, T = parts[k]
            for i in rows[rng.integers(0, len(rows), cnt)]:
                got.append(fn(int(i))[0][:T, dm])
        out[tag] = np.stack(got).astype(np.float32)
    return out
