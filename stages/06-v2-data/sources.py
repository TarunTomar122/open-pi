"""The v2 robot data sources: where each one lives on the Hub, its camera, rate and embodiment.

Only the standard library here, so every script and the fetch helper can import it.

The model runs at about 5 Hz on every robot (Bridge's own rate): one model step is `step` native
frames, a chunk is `horizon` model steps (at most 8, 1.6 s), and the past frames are 1 s apart.
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "so100_manifest.csv"

MODEL_HZ = 5.0
CHUNK = 8                  # model steps in a chunk, as in v1 (vla.CHUNK)
ACT_DIM = 7                # the shared action width: 6 arm numbers and the gripper in slot 6
STATE_DIM = 7              # the shared state width, same slots
GRIPPER = 6                # the gripper slot: 1 = open, 0 = closed, on every robot


def gripper_slots(width: int) -> list[int]:
    """The gripper slots of a robot stored at this width: every arm is 7 slots with its gripper last, so
    [6] at 7 (one arm) and [6, 13] at 14 (two arms, left first)."""
    return list(range(GRIPPER, width, 7))


def arm_slots(dim_mask) -> list[int]:
    """The used slots that are not a gripper: 0-5, 0-4 for SO-100 (slot 5 is padding), 0-5 and 7-12 for
    two arms."""
    grips = gripper_slots(len(dim_mask))
    return [k for k, used in enumerate(dim_mask) if used and k not in grips]


STATE_CLIP = 5.0           # the scaled arm state is clipped here (p01 ... p99 is -1 ... 1): train.py --state-clip under --recipe v2
ACTION_CLIP = 2.0          # the scaled arm actions are clipped here: train.py --action-clip under --recipe v2 (1 cut big wrist turns in half)
N_PAST = 5                 # past frames, 1 s apart (decisions.md, section 13)
PAST_SECONDS = (5, 4, 3, 2, 1)
IMAGE_SIZE = 256

# Embodiment ids: one per robot and action space. Bridge keeps 0, so a v1 sample reads as id 0.
EMBODIMENTS = {
    "widowx_bridge": 0,     # WidowX 250, end-effector deltas, 5 Hz
    "google_fractal": 1,    # Google robot (RT-1 data), end-effector deltas, 3 Hz
    "google_bcz": 2,        # Google robot (BC-Z data), end-effector deltas, 10 Hz
    "franka_taco": 3,       # Franka (Taco Play), end-effector deltas, 15 Hz
    "franka_droid": 4,      # Franka (DROID), end-effector deltas from the measured pose, 15 Hz
    "so100": 5,             # SO-100 and SO-101, absolute joint targets, mostly 30 Hz
    # Tier-1 additions (README, "Tier-1 sets"): Franka arms of other labs, each its own controller and rate
    "franka_molmoact": 6,   # Franka (MolmoAct Household 15 Hz, Tabletop 20 Hz), deltas of the measured pose
    "franka_fmb": 7,        # Franka (FMB), deltas of the measured pose, 10 Hz
    "franka_hydra": 8,      # Franka (Stanford Hydra), deltas of the measured pose, 10 Hz
    "human_hand": 20,       # human hands on video (role video_only): no state, no action
    "human_hands": 21,      # tracked human hands (role human_pose): both wrists' poses, head frame, 5 Hz
}

# The robot tag the model writes into its prompt ("Robot: <tag>", stages/02-base-vla/V2.md). Statistics
# stay per source (per set for the community data), which is finer than per tag.
TAGS = {"bridge": "widowx", "fractal": "google_robot", "bc_z": "google_robot", "taco_play": "franka",
        "droid": "franka", "droid_fail": "franka", "soar_fail": "widowx",
        "molmoact_household": "franka", "molmoact_tabletop": "franka", "fmb": "franka", "hydra": "franka",
        "roboarena_fail": "franka", "armnetbench": "so101", "armnetbench_fail": "so101"}
# One tag per source and rate (the loader's OPI_V2_TAGS=split): the same robot recorded by another lab,
# with another controller or at another step length gets its own tag, so the model and the FAST
# tokenizer can tell Fractal's 3 Hz steps from BC-Z's 5 Hz ones and Taco Play from DROID. A failure
# source keeps its sibling's tag (droid_fail ranks with droid). The prompt text of each tag is in
# stages/02-base-vla/v2.py (EMBODIMENT_TAGS).
SPLIT_TAGS = {"bridge": "widowx", "fractal": "google_robot_fractal", "bc_z": "google_robot_bcz",
              "taco_play": "franka_taco", "droid": "franka_droid", "droid_fail": "franka_droid", "soar_fail": "widowx",
              # MolmoAct's two sets share a lab and controller; their rates differ (15, 20 Hz) but both
              # reach the 5 Hz grid. RoboArena runs on DROID's platform, so it ranks with droid.
              "molmoact_household": "franka_molmoact", "molmoact_tabletop": "franka_molmoact", "fmb": "franka_fmb",
              "hydra": "franka_hydra", "roboarena_fail": "franka_droid", "armnetbench": "so101",
              "armnetbench_fail": "so101"}


def tag_of(source: str, robot: str = "", split: bool = False) -> str:
    table = SPLIT_TAGS if split else TAGS
    if source in table:
        return table[source]
    return "so101" if robot.startswith("so101") else "so100"


@dataclass(frozen=True)
class Source:
    name: str               # folder name under raw/v2/ and datasets/v2/
    kind: str               # bridge | lerobot_v2 | lerobot_v3 | community | soar_rlds | tier1_v2 | tier1_v3 | roboarena | view (view_of)
    repo: str
    revision: str
    licence: str            # as we read it (docs/pilots, licence pilot and the v2 data note)
    embodiment: str
    camera: str             # the main view, a LeRobot feature key (community sets: per set, set_camera)
    fps: float              # native rate (community sets: the usual rate; each set's own is in its info.json)
    step: int               # native frames per model step (community sets: from each set's own rate)
    horizon: int            # model steps per chunk (<= CHUNK)
    action: str             # delta_eef | joint_abs
    gb_download: float      # what fetch_v2.sh downloads (main camera, tables, meta), from the Hub listing
    # Real failures for stage 5 (docs/pilots/2026-12-21-real-failures.md). role "bc": demonstrations,
    # trained as successes; "value": failures that train only V and Q (and the policy at a low q under --fail-policy low_q), never as
    # demonstrations. family: the source key the value expert and the advantage ranks use (droid_fail
    # ranks with droid). raw_from: another source's raw download (droid_fail reads droid's).
    # stats_from: whose normalisation it uses, so V cannot tell a failure by its scaling ("bridge_v1":
    # v1's Bridge statistics). role "video_only": human video, which trains the video loss and nothing
    # else (human_video.py); "human_pose": human video with tracked hands (HUMAN_POSE). redistribute False: never upload the raw or packed data anywhere.
    role: str = "bc"
    family: str = ""
    raw_from: str = ""
    stats_from: str = ""
    redistribute: bool = True
    attribution: str = ""
    # The value-loss domain (v2.OutcomeBalance), written to the store's info.json: "real" (failures weighted
    # up to 40% of the value weight), "sim" (50%), "<x>_paired" (SOAR's, RoboArena's and
    # RoboColosseum's half wins, half failures: 50%, each on its own, since the weight that lifts the rare failures of "real" would turn its wins down).
    domain: str = "real"
    # The video targets' offsets in seconds when they are this source's own (human hands move faster than
    # robots); empty: the run's (OPI_V2_VIDEO_SECONDS). As many targets as the run has.
    future_seconds: tuple = ()
    # Why no run may train on this source, though its code stays for the record ("": it may). build_mix never
    # loads a disabled source, even when its store is there or $OPI_V2_MIX names it.
    disabled: str = ""
    # Slots whose joint counts the other way than on the rest of its embodiment (1: shoulder_lift, the newer
    # SO-100/101 calibration). v2_frames turns them over after scaling, in state and action, always. The
    # community sets differ from set to set, so theirs come from so100_calib.py's verdict file instead.
    turn: tuple = ()
    # Metres per unit of the commanded positions of a delta_eef source (action slots 0-2). Taco Play commands steps of
    # -1 ... 1 of 2 cm (and 0.05 rad); only what compares the actions with a distance needs it (still_chunks).
    action_metres: float = 1.0
    # A source without a store of its own (kind "view"): it draws other rows of this source's packed store. build_mix makes it when the
    # mix gives it a share.
    view_of: str = ""

    @property
    def key_family(self) -> str:
        return self.family or self.name


def step_for(fps: float) -> int:
    """Native frames per model step for a community set. Rates that are not a whole multiple of
    5 Hz are refused (the manifest marks those sets as left out)."""
    s = fps / MODEL_HZ
    if abs(s - round(s)) > 1e-6 or round(s) < 1:
        raise ValueError(f"{fps} fps is not a whole multiple of {MODEL_HZ} Hz")
    return int(round(s))


# ---------- SOAR (docs/pilots/2026-12-21-real-failures.md) ----------
SOAR_URL = "https://rail.eecs.berkeley.edu/datasets/soar_release/1.0.0"
SOAR_LICENCE = "not stated (code MIT; model card license: null)"
SOAR_ATTRIBUTION = ("SOAR: Zhou, Atreya, Lee, Walke, Mees, Levine, 'Autonomous Improvement of Instruction Following "
                    "Skills via Foundation Models', CoRL 2024, arXiv 2407.20635; data from rail-berkeley/soar. Used "
                    "with the authors' terms unstated: attribute, and do not redistribute the raw or packed data.")
SOAR_FAILURE_GB = 99.02    # the 1,024 failure shards on the RAIL server (HTTP sizes, 21 Dec 2026)

# ---------- Tier-1 sets (README, "Tier-1 sets"; per-source rules in tier1.py) ----------
# Licences as read on 23 Dec 2026, for training and redistribution. Every one allows both with
# attribution, so the packed stores are backed up in public repositories.
MOLMOACT_LICENCE = "Apache-2.0 (allenai/MolmoAct2 copy); the MolmoAct dataset itself is CC BY 4.0 (Ai2)"
MOLMOACT_ATTRIBUTION = ("MolmoAct Dataset (Lee, Duan, Fang et al., 'MolmoAct: Action Reasoning Models that can Reason in "
                        "Space', arXiv 2508.07917, Ai2), read from allenai/MolmoAct2-MolmoAct-Dataset-Household and "
                        "-Tabletop (Apache-2.0); per-episode annotations from the same copies.")
FMB_LICENCE = "CC BY 4.0 (FMB, charlesxu0124/functional-manipulation-benchmark; the IPEC copy is tagged Apache-2.0)"
FMB_ATTRIBUTION = ("FMB (Luo, Xu, Liu, Tan, Lin, Wu, Abbeel, Levine, 'FMB: a Functional Manipulation Benchmark for "
                   "Generalizable Robotic Learning', arXiv 2401.08553), CC BY 4.0, read from the Open X-Embodiment "
                   "copy IPEC-COMMUNITY/fmb_dataset_lerobot.")
HYDRA_LICENCE = "MIT (lerobot/stanford_hydra_dataset, from the Open X-Embodiment registry; the IPEC copy is tagged Apache-2.0)"
HYDRA_ATTRIBUTION = ("Stanford HYDRA (Belkhale, Cui, Sadigh, 'HYDRA: Hybrid Robot Actions for Imitation Learning', "
                     "arXiv 2306.17237), MIT, read from IPEC-COMMUNITY/stanford_hydra_dataset_lerobot.")
ARMNET_LICENCE = "Apache-2.0 (armnet/armnetbench_v01_lerobot_so101)"
ARMNET_ATTRIBUTION = ("ArmnetBench v0.1 (armnet.dev; armnet/armnetbench_v01_lerobot_so101), Apache-2.0: human "
                      "teleoperation and rollouts of 7 policies on SO-101 arms, labelled by human evaluators.")
ROBOARENA_LICENCE = "MIT (RoboArena/DataDump_07-17-2026)"
ROBOARENA_ATTRIBUTION = ("RoboArena (Atreya, Pertsch et al., 'RoboArena: Distributed Real-World Evaluation of Generalist "
                         "Robot Policies', arXiv 2506.18123), snapshot of 17 July 2026, MIT. Evaluator names, locations, "
                         "timestamps and free-text feedback are dropped on arrival (README, R1).")
MOLMOACT2_SO100_REPO = "allenai/MolmoAct2-SO100_101-Dataset"
MOLMOACT2_SO100_REVISION = "f6e8e7dec5f69a3d82a6d0ab3052373f69f4a1a1"
MOLMOACT2_SO100_LICENCE = "Apache-2.0 (allenai/MolmoAct2-SO100_101-Dataset, language annotations only)"


SOURCES = {s.name: s for s in [
    Source("bridge", "bridge", "IPEC-COMMUNITY/bridge_orig_lerobot", "0e9d76d07e9df3ea3eba257b2520d4913833fad2",
           "CC BY 4.0", "widowx_bridge", "observation.images.image_0", 5, 1, 8, "delta_eef", 0.0),
    Source("fractal", "lerobot_v2", "IPEC-COMMUNITY/fractal20220817_data_lerobot",
           "91bf7d7f7ce50770a1ba5c6db14b8d1c0815122e", "CC BY 4.0", "google_fractal", "observation.images.image",
           3, 1, 5, "delta_eef", 21.9),
    Source("bc_z", "lerobot_v2", "IPEC-COMMUNITY/bc_z_lerobot", "ddc4da6f3baa0196e42d22a177d038274b0ba8ae",
           "CC BY 4.0", "google_bcz", "observation.images.image", 10, 2, 8, "delta_eef", 15.4),
    Source("taco_play", "lerobot_v2", "IPEC-COMMUNITY/taco_play_lerobot", "f46f2478738d33cbc67317d879aa091567f0db8e",
           "CC BY 4.0", "franka_taco", "observation.images.rgb_static", 15, 3, 8, "delta_eef", 0.84, action_metres=0.02),
    Source("droid", "lerobot_v3", "lerobot/droid_1.0.1", "71da9dcba338f53889907ac5762a2ebc6c2e55ff",
           "CC BY 4.0", "franka_droid", "observation.images.exterior_1_left", 15, 3, 8, "delta_eef", 167.5),
    # DROID's real failures (is_episode_successful False), packed from the same download as droid.
    Source("droid_fail", "lerobot_v3", "lerobot/droid_1.0.1", "71da9dcba338f53889907ac5762a2ebc6c2e55ff",
           "CC BY 4.0", "franka_droid", "observation.images.exterior_1_left", 15, 3, 8, "delta_eef", 0.0,
           role="value", family="droid", raw_from="droid", stats_from="droid"),
    # SOAR's failures (rail-berkeley, the same WidowX setup as Bridge), from its RLDS release.
    Source("soar_fail", "soar_rlds", SOAR_URL, "soar_release/1.0.0", SOAR_LICENCE, "widowx_bridge", "image_0",
           5, 1, 8, "delta_eef", SOAR_FAILURE_GB, role="value", family="soar", stats_from="bridge_v1",
           redistribute=False, attribution=SOAR_ATTRIBUTION),
    Source("so100_v1", "community", "HuggingFaceVLA/community_dataset_v1", "9aec91fdb060ef116fb200abb17e3c0994147c80",
           "per set (manifest)", "so100", "observation.images.image", 30, 6, 8, "joint_abs", 58.5),
    Source("so100_v2", "community", "HuggingFaceVLA/community_dataset_v2", "815dd11af21a488d2c8c6a87e550d6e890fbf558",
           "per set (manifest)", "so100", "observation.images.image", 30, 6, 8, "joint_abs", 60.6),
    Source("so100_v3", "community", "HuggingFaceVLA/community_dataset_v3", "89a1ecc770b1e99112d845e13076db1b481eb13a",
           "per set (manifest)", "so100", "observation.images.image", 30, 6, 8, "joint_abs", 226.5),
    # ---------- Tier-1 sets (tier1.py) ----------
    # MolmoAct (single Franka arm, Ai2's homes and tabletops): the measured pose, its change over a model
    # step as the action (M1: angles wrapped into (-pi, pi]), the operator's task merged by a small
    # synonym map (M2) and Ai2's per-episode annotation as a second phrasing.
    Source("molmoact_household", "tier1_v3", "allenai/MolmoAct2-MolmoAct-Dataset-Household",
           "13ac3afd9bb26b0811f493f5c7c825a6582cda3b", MOLMOACT_LICENCE, "franka_molmoact",
           "observation.images.primary", 15, 3, 8, "delta_eef", 17.5, attribution=MOLMOACT_ATTRIBUTION),
    Source("molmoact_tabletop", "tier1_v3", "allenai/MolmoAct2-MolmoAct-Dataset-Tabletop",
           "fe932b71549b3f01fc5b89ef8be452ca8f51de68", MOLMOACT_LICENCE, "franka_molmoact",
           "observation.images.primary", 20, 4, 8, "delta_eef", 3.6, attribution=MOLMOACT_ATTRIBUTION),
    # FMB: only the multi-stage clips (grasp ... insert), F1 and F2; the measured pose from its quaternion.
    Source("fmb", "tier1_v2", "IPEC-COMMUNITY/fmb_dataset_lerobot", "e2c90a49ee640a23d4f7440c7a5d000e62cf7192",
           FMB_LICENCE, "franka_fmb", "observation.images.image_side_1", 10, 2, 8, "delta_eef", 4.0,
           attribution=FMB_ATTRIBUTION),
    # Stanford Hydra: 570 long kitchen tasks (coffee, dishes, toast); the measured pose.
    Source("hydra", "tier1_v2", "IPEC-COMMUNITY/stanford_hydra_dataset_lerobot", "beaa981ca3d2ee7860b1acb837f29911c7eef725",
           HYDRA_LICENCE, "franka_hydra", "observation.images.image", 10, 2, 8, "delta_eef", 2.0,
           attribution=HYDRA_ATTRIBUTION),
    # turn: so100_calib.py's check on every packed row (24 Dec): shoulder_lift and elbow_flex correlate at -0.91
    # (wins, 62,909 rows) and -0.89 (failures, 214,074); the community sets' reference sign is +.
    # ArmnetBench v0.1 (SO-101): human-judged wins (teleoperation and policy successes) train as
    # demonstrations; failures go to armnetbench_fail for the value expert. "suboptimal" (52) is left out.
    # Both are one value domain at 50/50 (v2.OutcomeBalance): as "real", the wins were turned down with every
    # demonstration and the failures were not, so 94% of this booth's value weight said failure.
    Source("armnetbench", "tier1_v3", "armnet/armnetbench_v01_lerobot_so101", "1db69c82b589c7172ee31a6b8f7ef58d1fc2c663",
           ARMNET_LICENCE, "so100", "observation.images.front", 20, 4, 8, "joint_abs", 17.4,
           attribution=ARMNET_ATTRIBUTION, turn=(1,), domain="armnetbench_paired"),
    Source("armnetbench_fail", "tier1_v3", "armnet/armnetbench_v01_lerobot_so101", "1db69c82b589c7172ee31a6b8f7ef58d1fc2c663",
           ARMNET_LICENCE, "so100", "observation.images.front", 20, 4, 8, "joint_abs", 0.0,
           role="value", family="armnetbench", raw_from="armnetbench", stats_from="armnetbench",
           attribution=ARMNET_ATTRIBUTION, turn=(1,), domain="armnetbench_paired"),
    # RoboArena: policy rollouts on DROID's platform that the evaluator scored binary_success 0. Value
    # only, ranked with droid and scaled with droid's statistics, like droid_fail. Pickled NPZ (R2) and
    # personal metadata (R1): roboarena.py.
    Source("roboarena_fail", "roboarena", "RoboArena/DataDump_07-17-2026", "7931db81f3f6a48a3245427f7213a4c461f92ccc",
           ROBOARENA_LICENCE, "franka_droid", "video_left", 15, 3, 8, "delta_eef", 6.0,
           role="value", family="droid", stats_from="droid", attribution=ROBOARENA_ATTRIBUTION),
]}
# Fractal's 3 Hz is not a multiple of 5 Hz: it keeps its own rate, one native frame per model step
# (0.33 s), and a chunk of 5 steps (1.67 s), the nearest to Bridge's 1.6 s.


# SOAR in pairs (tools/soar on main): its checked successes and as many failures from the same robot and
# scene (match_group). It trains the value expert only: its store's info.json says value_only, so the loader
# marks every sample and v2.policy_role gives it no policy target, not even at a low quality level.
SOURCES["soar"] = Source(
    "soar", "soar_numpy", "https://rail.eecs.berkeley.edu/datasets/soar_release/soar-dataset-numpy.zip",
    "soar-dataset-numpy.zip 2025-10-10", "no public data licence (code MIT); used with approval, 23 Dec 2026; "
    "never redistributed", "widowx_bridge", "image_0", 5, 1, 8, "delta_eef", 27.2, role="value", family="soar",
    stats_from="bridge_v1", redistribute=False, attribution=SOAR_ATTRIBUTION, domain="soar_paired")
TAGS["soar"] = "widowx"
if "SPLIT_TAGS" in globals():
    SPLIT_TAGS["soar"] = "widowx"

# Simulated practice runs, half wins and half failures on 8 tasks (tools/sim_practice on main), at 0 in the
# mix: real paired failure sets now cover the value expert, and simulator pictures are another domain. Value
# expert only, like droid_fail; its store's info.json says domain "sim" and sim_data.
SOURCES["sim_practice"] = Source(
    "sim_practice", "sim", "tarat122/open-pi-sim-practice", "main", "private: ManiSkill assets, treated as "
    "CC BY-NC 4.0", "widowx_bridge", "3rd_view_camera", 5, 1, 8, "delta_eef", 3.0, role="value", family="practice",
    stats_from="bridge_v1", redistribute=False, domain="sim")
TAGS["sim_practice"] = "widowx"
if "SPLIT_TAGS" in globals():
    SPLIT_TAGS["sim_practice"] = "widowx"


# Policy rollouts in pairs (paired.py): a win and a failure of the same scene, first of the same start and task.
# Value expert only (kind "paired": the loader marks every sample value_only), each a balance domain of its own
# at 50/50, ranked within itself (family). They borrow the statistics of the demonstrations on the same robot,
# so V cannot tell them apart by scaling.
ROBOCOLOSSEUM_REPO, ROBOCOLOSSEUM_REVISION = "RoboColosseum/RoboColosseum-25K", "92ce78c1e34068547a8a7759736671081373316b"
ROBOCOLOSSEUM_ATTRIBUTION = (
    "RoboColosseum 25K (Nguyen, Wang et al., 'RoboColosseum: Evaluating Physical Intelligence at Scale In-The-Wild', "
    "arXiv 2611.02497), Apache-2.0, open track. Only trials of open-weight robot policies (model_kind vla); evaluator "
    "ids, notes, sites and times are dropped, scene labels replaced by numbers.")
EMBODIMENTS.setdefault("yam_bimanual", 9)             # defined with the YAM sources; the same number
SOURCES["robocolosseum_franka"] = Source(
    "robocolosseum_franka", "paired", ROBOCOLOSSEUM_REPO, ROBOCOLOSSEUM_REVISION, "Apache-2.0", "franka_droid",
    "observation.images.left_image", 15, 3, 8, "delta_eef", 0.0, role="value", stats_from="droid",
    attribution=ROBOCOLOSSEUM_ATTRIBUTION, domain="robocolosseum_franka_paired")
SOURCES["robocolosseum_yam"] = Source(
    "robocolosseum_yam", "paired", ROBOCOLOSSEUM_REPO, ROBOCOLOSSEUM_REVISION, "Apache-2.0", "yam_bimanual",
    "observation.images.head_image", 30, 6, 8, "joint_abs", 0.0, role="value", stats_from="yam_molmoact",
    attribution=ROBOCOLOSSEUM_ATTRIBUTION, domain="robocolosseum_yam_paired")
SOURCES["roboarena_paired"] = Source(
    "roboarena_paired", "paired", SOURCES["roboarena_fail"].repo, SOURCES["roboarena_fail"].revision, ROBOARENA_LICENCE,
    "franka_droid", "video_left", 15, 3, 8, "delta_eef", 0.0, role="value", stats_from="droid",
    attribution=ROBOARENA_ATTRIBUTION, domain="roboarena_paired")
TAGS.update(robocolosseum_franka="franka", robocolosseum_yam="yam", roboarena_paired="franka")
SPLIT_TAGS.update(robocolosseum_franka="franka_droid", robocolosseum_yam="yam_molmoact", roboarena_paired="franka_droid")


# Bridge's teleoperated train episodes that have no instruction of their own, with one written by a vision
# model (Ivy, GPT 6.1 Sol; docs/pilots/2026-12-24-ivy-labels.md). bridge_ivy.py packs it from v1's Bridge
# frame store, so frames, state and action are Bridge's, and so are its statistics. A source of its own, so
# that a run can leave it out (v2_frames.DEFAULT_MIX). family "demo": Bridge's own value key (widowx/demo).
IVY_LICENCE = "CC BY 4.0 (BridgeData V2); the instructions were written by GPT 6.1 Sol (OpenAI) through Ivy"
IVY_ATTRIBUTION = ("BridgeData V2 (Walke et al., 2023), CC BY 4.0, read from IPEC-COMMUNITY/bridge_orig_lerobot; "
                   "instructions by Ivy (Interlatent) with GPT 6.1 Sol, from open-pi-ivy-labels on the Hub.")
SOURCES["bridge_ivy"] = Source(
    "bridge_ivy", "bridge_ivy", SOURCES["bridge"].repo, SOURCES["bridge"].revision, IVY_LICENCE, "widowx_bridge",
    SOURCES["bridge"].camera, 5, 1, 8, "delta_eef", 0.0, family="demo", stats_from="bridge_v1",
    attribution=IVY_ATTRIBUTION)
TAGS["bridge_ivy"] = SPLIT_TAGS["bridge_ivy"] = "widowx"


# Human video (human_video.py): no robot, no action, no value; its rows train the video loss only, with the
# instruction as text context. Packed at 5 Hz, video targets 0.6 and 1.2 s ahead. Only
# holoassist's licence lets its store go to a public repository: ssv2 and egodex may not be passed on, epic_kitchens is
# non-commercial.
HUMAN_SECONDS = (0.6, 1.2)
# role "human_pose": human video whose hands are tracked (a pose/ sidecar beside data/, hand_pose.py). Its rows train the
# action losses on both wrists' poses as well as the video loss; no value, no TD pairs, no FrameSkip.
HUMAN_POSE = "human_pose"
SSV2_LICENCE = "Qualcomm Data License Agreement - Research Use (28 Jul 2022): internal non-profit research, no redistribution"
SSV2_ATTRIBUTION = ("Something-Something v2 (Goyal et al., 'The \"something something\" video database for learning and "
                    "evaluating visual common sense', arXiv 1706.04261; Mahdisoltani et al., arXiv 1804.09235), Qualcomm "
                    "Technologies. Never redistributed.")
EGODEX_LICENCE = "CC BY-NC-ND 4.0 (Apple)"
EGODEX_ATTRIBUTION = ("EgoDex (Hoque, Huang, Yoon, Sivapurapu, Zhang, 'EgoDex: Learning Dexterous Manipulation from Large-Scale "
                      "Egocentric Video', arXiv 2505.11709), Apple, CC BY-NC-ND 4.0, read from the archives of apple/ml-egodex. "
                      "The packed copy is adapted material: private use only.")
SOURCES["ssv2"] = Source(
    "ssv2", "human_video", "https://www.qualcomm.com/developer/software/something-something-v-2-dataset", "v2", SSV2_LICENCE,
    "human_hand", "video", 5, 1, 8, "none", 19.4, role="video_only", redistribute=False, attribution=SSV2_ATTRIBUTION,
    future_seconds=HUMAN_SECONDS, disabled="its licence forbids public weights and combining it with other data (24 Dec 2026)")
SOURCES["egodex"] = Source(
    "egodex", "human_video", "https://ml-site.cdn-apple.com/datasets/egodex", "part1-5 and extra, 2025", EGODEX_LICENCE,
    "human_hands", "egocentric", 30, 6, 8, "none", 0.0, role=HUMAN_POSE, redistribute=False,
    attribution=EGODEX_ATTRIBUTION, future_seconds=HUMAN_SECONDS)
# Human-1M (human1m.py): head-camera video of work, 21 keypoints a hand, the head camera's pose, task and step texts.
# NVIDIA's open slice, ungated, CC BY 4.0: it may be used and passed on with credit. Each source is one vendor.
HUMAN1M_LICENCE = "CC BY 4.0"
HUMAN1M_ATTRIBUTION = ("PhysicalAI-Human-1M-100K (NVIDIA), huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K, CC BY 4.0. Changed by us: "
                       "windows of 60 to 90 s chosen, 5 pictures a second at 256 x 256, hand poses cleaned and rebuilt as wrist poses, "
                       "task texts rewritten as orders.")
for _name, _camera in (("human1m_real", "observation.images.main_left"), ("human1m_studio", "observation.images.main")):
    SOURCES[_name] = Source(
        _name, "human1m", "https://huggingface.co/buckets/nvidia/human-1m-100k-oss", "release-staging/oss_100k_v1, read 24 Dec 2026", HUMAN1M_LICENCE,
        "human_hands", _camera, 30, 6, 8, "pose", 0.0, role=HUMAN_POSE, attribution=HUMAN1M_ATTRIBUTION, future_seconds=HUMAN_SECONDS)
# The prompt's tag says which hands a chunk really has (hand_pose.serve), so a hidden hand is never taught as a still one.
# One tag for all sources of the role: they share the pose converter, the rate and the statistics (stats_v2.human_pose_stats).
HAND_TAGS = {(True, True): "human_hands", (True, False): "human_left_hand", (False, True): "human_right_hand"}
for _name in ("egodex", "human1m_real", "human1m_studio"):
    TAGS[_name] = SPLIT_TAGS[_name] = "human_hands"
# Clips cut out of long recordings (human_segments.py). The licences are the datasets' own pages, read on 24 Dec 2026.
# Their stores hold 5 Hz clips (fps 5, step 1 per episode); fps and step here are the usual native rate.
EPIC_LICENCE = "CC BY-NC 4.0"
EPIC_ATTRIBUTION = ("EPIC-KITCHENS-100 (Damen et al., 'Rescaling Egocentric Vision: Collection, Pipeline and Challenges for "
                    "EPIC-KITCHENS-100', IJCV 2022, arXiv 2006.13256), CC BY-NC 4.0. The packed copy is private.")
HOLOASSIST_LICENCE = "CDLA-Permissive-2.0"
HOLOASSIST_ATTRIBUTION = ("HoloAssist (Wang, Kwon et al., 'HoloAssist: an Egocentric Human Interaction Dataset for Interactive AI "
                          "Assistants in the Real World', ICCV 2023), CDLA-Permissive-2.0.")
SOURCES["epic_kitchens"] = Source(
    "epic_kitchens", "human_video", "https://epic-kitchens.github.io", "train and validation, annotations ea8b404", EPIC_LICENCE,
    "human_hand", "egocentric", 60, 12, 8, "none", 0.0, role="video_only", redistribute=False,
    attribution=EPIC_ATTRIBUTION, future_seconds=HUMAN_SECONDS)
SOURCES["holoassist"] = Source(
    "holoassist", "human_video", "https://holoassist.github.io", "2023, annotations trainval v1.1", HOLOASSIST_LICENCE,
    "human_hand", "egocentric", 30, 6, 8, "none", 0.0, role="video_only",
    attribution=HOLOASSIST_ATTRIBUTION, future_seconds=HUMAN_SECONDS)
# EgoDex instructions that say nothing or name another task than the video (checked by eye at the source, 24 Dec):
# "description unavailable" (487 clips of our slice), and two wordings whose clips all show a toy screwdriver, hammer
# or saw, in the folders dry_hands and insert_remove_airpods (306 clips; 40 of 40 looked at). Their other wordings fit.
HUMAN_BAD_TEXT = re.compile(r"^description unavailable|^dry hands (?:with|using a) towel|\bairpods (?:from|into) ears", re.I)
for _n in ("ssv2", "epic_kitchens", "holoassist"):
    TAGS[_n] = SPLIT_TAGS[_n] = "human_hand"


# Two YAM arms (I2RT), 14 numbers (convert.yam): absolute joint targets in degrees and grippers in 0 ... 100, the
# arm targets served relative to the state (convert.RELATIVE). yam_modal.py packs both, yam.py holds the rules:
# the annotated part of ABC-130k with the annotators' "mistake" segments not sampled, and an evenly spaced slice
# of MolmoAct2-BimanualYAM with its per-episode instructions. The bases stand at different angles in the two
# sets, so each store has its own statistics.
EMBODIMENTS["yam_bimanual"] = 9          # 6 to 8 are the Tier-1 Franka arms
ABC_ATTRIBUTION = ("ABC-130k (XDOF, xdof/ABC-130k), Apache-2.0, read from the LeRobot copy "
                   "lerobot/abc_130k_v3_train; subtask labels from the same copy.")
MOLMOACT2_YAM_ATTRIBUTION = ("MolmoAct2-BimanualYAM Dataset (Fang, Duan et al., 'MolmoAct2: Action Reasoning Models for "
                             "Real-world Deployment', arXiv 2605.02881, Ai2), Apache-2.0; per-episode instructions from "
                             "the same repository.")
SOURCES["yam_abc"] = Source(
    "yam_abc", "yam", "lerobot/abc_130k_v3_train", "68651e4929d9fb00f798937b2d62617cab5c771d", "Apache-2.0",
    "yam_bimanual", "observation.images.top", 30, 6, 8, "joint_abs", 0.0, attribution=ABC_ATTRIBUTION)
SOURCES["yam_molmoact"] = Source(
    "yam_molmoact", "yam", "allenai/MolmoAct2-BimanualYAM-Dataset", "e9f21ae15074330839f2ac25ed4b49d76dfa1f9c",
    "Apache-2.0", "yam_bimanual", "observation.images.top", 30, 6, 8, "joint_abs", 0.0,
    attribution=MOLMOACT2_YAM_ATTRIBUTION)
TAGS["yam_abc"] = TAGS["yam_molmoact"] = "yam"
SPLIT_TAGS["yam_abc"], SPLIT_TAGS["yam_molmoact"] = "yam_abc", "yam_molmoact"
# The "mistake" segments that yam_abc never draws, each beside as many clean rows of the same task (yam_mistakes.py): value expert only, a
# balance domain of its own at 50/50, ranked within itself. A view: it reads yam_abc's packed store and has nothing to fetch or pack. It is in no
# mix yet: name it in $OPI_V2_MIX, or give it a share in v2_frames.MIX_GROUPS.
SOURCES["yam_abc_mistake"] = replace(
    SOURCES["yam_abc"], name="yam_abc_mistake", kind="view", role="value", raw_from="yam_abc", stats_from="yam_abc",
    domain="yam_abc_mistake_paired", view_of="yam_abc")
TAGS["yam_abc_mistake"], SPLIT_TAGS["yam_abc_mistake"] = TAGS["yam_abc"], SPLIT_TAGS["yam_abc"]
# TRI Raiden, two YAM arms (raiden.py holds the rules, raiden_modal.py packs both): demonstrations for the policy alone, and rollouts of policies in
# pairs of a win and a failure for the value expert alone, scaled by the demonstrations' statistics.
RAIDEN_ATTRIBUTION = ("Raiden multitask teleoperation and evaluation rollouts (Toyota Research Institute, TRI-ML on Hugging Face), CC BY-NC 4.0. "
                      "Non-commercial: private, never redistributed.")
SOURCES["raiden_teleop"] = Source(
    "raiden_teleop", "yam", "TRI-ML/raiden-multitask-teleop", "92ab1495bfb0aec9e811ff53fbbed2f623b6432d", "CC BY-NC 4.0", "yam_bimanual",
    "observation.images.top", 30, 6, 8, "joint_abs", 0.0, redistribute=False, attribution=RAIDEN_ATTRIBUTION)
SOURCES["raiden_paired"] = replace(
    SOURCES["raiden_teleop"], name="raiden_paired", kind="paired", repo="TRI-ML/raiden-multitask-eval-rollouts",
    revision="d1956db048b4a47777594766251b799007a3bb5f", role="value", stats_from="raiden_teleop", domain="raiden_paired")
for _n in ("raiden_teleop", "raiden_paired"):
    TAGS[_n], SPLIT_TAGS[_n] = "yam", "yam_raiden"
# Stores that carry meta/manifest.json, written last (store_manifest.py): the loader refuses one that is not whole.
MANIFEST_LAST = ("raiden_teleop", "raiden_paired")


# Two more two-arm robots (bimanual_modal.py packs both, bimanual.py holds the rules), the YAM layout: the left arm in
# slots 0-6, the right in 7-13, arm targets served relative to the state. FineART: joints in degrees. AgiBot's arms
# have seven joints each, which do not fit six slots, so it is stored as end-effector poses in the robot's base
# frame: x, y, z in centimetres and roll, pitch, yaw in degrees (convert.agibot, convert.ROTATIONS).
EMBODIMENTS["aloha_bimanual"], EMBODIMENTS["agibot_g1"] = 10, 11
FINEART_ATTRIBUTION = ("FineART (Choghari et al., 'FineART: Fine-Grained Annotated Robotic Trajectory Dataset and Vision-"
                       "Language-Action Model for Bimanual Manipulation', arXiv 2609.36416; Scale AI and Hugging Face LeRobot), "
                       "CC BY 4.0, read from lerobot/FineART. Changes: a selection of episodes, 5 Hz, resized frames, new units.")
AGIBOT_ATTRIBUTION = ("AgiBot World Beta (AgiBot World Colosseum contributors, arXiv 2503.06669), CC BY-NC-SA 4.0, read from "
                      "the LeRobot copy OpenWAM/AgiBotWorld-Beta. Non-commercial, share alike: private, never redistributed.")
SOURCES["fineart"] = Source(
    "fineart", "bimanual", "lerobot/FineART", "15746b76ddc21ffd38d73888fefe2e7a1496385b", "CC BY 4.0", "aloha_bimanual",
    "observation.images.cam_high", 30, 6, 8, "joint_abs", 0.0, attribution=FINEART_ATTRIBUTION)
SOURCES["agibot"] = Source(
    "agibot", "bimanual", "OpenWAM/AgiBotWorld-Beta", "35e1dd2f0f007f19da18a3a1efa97fd71703d69a", "CC BY-NC-SA 4.0",
    "agibot_g1", "observation.images.head", 15, 3, 8, "joint_abs", 0.0, redistribute=False, attribution=AGIBOT_ATTRIBUTION)
TAGS["fineart"] = SPLIT_TAGS["fineart"] = "aloha"
TAGS["agibot"] = SPLIT_TAGS["agibot"] = "agibot"


# Galaxea R1 Lite: two six-joint arms on a mobile base (convert.r1lite; joints in degrees, grippers 0 ... 100). The id, the
# tag and the converter belong to the robot, not to this source: another R1 Lite set is to use the same three. The scale does not come
# with the tag. Each store has its own stats.json, so under one tag the same normalised number would be two different angles. A second
# R1 Lite source (BodenAI's) therefore needs stats_from="galaxea", or a split tag of its own in SPLIT_TAGS, as DROID's sets have.
EMBODIMENTS["r1lite_bimanual"] = 12
GALAXEA_ATTRIBUTION = ("Galaxea Open-World Dataset (Galaxea), CC BY-NC-SA 4.0, read from the LeRobot copy "
                       "griffinlabs/Galaxea-Open-World-Dataset-LeRobot-v3.0. Non-commercial, share alike: private, never redistributed.")
SOURCES["galaxea"] = Source(                   # galaxea.py holds the rules, galaxea_modal.py packs it
    "galaxea", "bimanual", "griffinlabs/Galaxea-Open-World-Dataset-LeRobot-v3.0", "af387ac32cf238ab0595a30e7fcd4fbccacb2b57",
    "CC BY-NC-SA 4.0", "r1lite_bimanual", "observation.images.head_rgb", 15, 3, 8, "joint_abs", 0.0, redistribute=False,
    attribution=GALAXEA_ATTRIBUTION)
TAGS["galaxea"] = SPLIT_TAGS["galaxea"] = "r1lite"


# HABIT: two Franka FR3 arms on a table, a person working opposite (convert.fr3: hand poses in centimetres and degrees, each in its own arm's base
# frame, grippers 0 ... 100). "joint_abs" as for AgiBot: absolute targets, served relative to the state. The licence allows a copy; it is
# redistribute=False all the same, because some faces in the wrist views are not blurred. Private until someone decides otherwise.
EMBODIMENTS["fr3_bimanual"] = 13
HABIT_ATTRIBUTION = ("HABIT (configinc/HABIT; Song et al., 2026, arXiv 2606.31682), CC BY 4.0. Changes: a selection of episodes, 5 Hz, resized "
                     "frames, new units, task and step texts rewritten. Private: some faces are in view.")
SOURCES["habit"] = Source(                     # habit.py holds the rules, habit_modal.py packs it
    "habit", "bimanual", "configinc/HABIT", "bae97d251907743f8fb6db7e70c61d361df4dc1e", "CC BY 4.0", "fr3_bimanual",
    "observation.images.front_view", 10, 2, 8, "joint_abs", 0.0, redistribute=False, attribution=HABIT_ATTRIBUTION)
TAGS["habit"] = SPLIT_TAGS["habit"] = "fr3_two_arms"


# ---------- SO-100/101 sets beyond the three community aggregations (1 January 2027; README, "More SO-100/101 owners") ----------
# so100_v4: sets of owners that no other store has, each read from its uploader's own repository at a fixed revision
# (the candidate file, v4_candidates below). so100_v4_pack.py downloads, checks and packs them.
SOURCES["so100_v4"] = Source(
    "so100_v4", "community", "per set (candidate file)", "per set (candidate file)", "per set (candidate file)", "so100",
    "observation.images.front", 30, 6, 8, "joint_abs", 0.0)
# so101_sim: our own simulated SO-101 demonstrations, every one a success, in degrees of the newer calibration (so turn, as
# ArmnetBench): a local LeRobot v2.1 folder at 5 fps, packed by pack_v2.py and pack_wrist.py. Its store says sim_data, so no video
# or future target comes from its pictures (V2Frames.no_video), and train.py marks the run.
SOURCES["so101_sim"] = Source(
    "so101_sim", "tier1_v2", "generated here", "local", "our own; not shared before the licences of the scene's objects are checked", "so100",
    "observation.images.front", 5, 1, 8, "joint_abs", 0.0, redistribute=False, turn=(1,), domain="sim")
TAGS["so101_sim"] = SPLIT_TAGS["so101_sim"] = "so101"
SIM_SOURCES = ("so101_sim",)               # demonstrations from a simulator: a run that draws them is marked sim_data (train.py)
# Loaded only by a run that asks for them, and no part of the name of another run's mix cache: every other run stays as it was with
# their stores beside the others.
ON_REQUEST = ("so100_v4", "so101_sim")


def requested(env=None) -> tuple:
    """Which of ON_REQUEST a run with these variables asks for: those $OPI_V2_SOURCES names or, without that variable, those that $OPI_V2_MIX gives
    a share. (A share for a source that $OPI_V2_SOURCES leaves out is no request.)"""
    env = os.environ if env is None else env
    only, mix = env.get("OPI_V2_SOURCES"), env.get("OPI_V2_MIX")
    if only:
        names = {x.strip() for x in only.split(",")}
    else:
        pairs = [x.partition("=") for x in (mix or "").split(",") if x.strip()]
        names = {k.strip().removesuffix("+reason") for k, _, v in pairs if float(v or 0) > 0}
    return tuple(n for n in ON_REQUEST if n in names)


# The owners of the 30 sets on which every run is scored as on arms it never saw (Hub names, lower case).
UNSEEN_OWNERS = frozenset(
    "0xnoy daviddai102 dmitrystrog kimz1 raquelisqueen shizhec temmp1e twu31 ankithreddy anvilbot-patrickhhh azaracla c299m cchenalds17 furuya02 "
    "gabrycina infoslack joelsung karimnihal msmandelbrot omunaman pargup pryorwk puneetpanwar rads2 tachikoki targabor tobdeu wkal yadan0418 "
    "yinxinyuchen".split())
V4_ROLES = {"train": "train", "holdout": "heldout_test", "heldout_test": "heldout_test"}
V4_COLUMNS = ("set", "revision", "robot", "codebase", "fps", "episodes", "cameras", "licence", "role")
V4_DIR = "OPI_SO100_V4_DIR"                # the folder with so100_v4_manifest.csv and so100_v4_wrist.csv that so100_v4_pack.py writes
WRIST_NAME = re.compile(r"wrist|grip|hand|arm|ego|eye", re.I)       # a camera's short name that says gripper view


def v4_candidates(path) -> list[dict]:
    """The rows of the candidate file, `at` their number in it, `owner` in lower case, `role` train or heldout_test. Refuses a file with a set
    twice, a set without a fixed revision, an unknown role, or an owner that has both roles."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    miss = [c for c in V4_COLUMNS if not rows or c not in rows[0]]
    if miss:
        raise SystemExit(f"{path}: no rows or no column {', '.join(miss)}")
    roles: dict[str, set] = {}
    for k, r in enumerate(rows):
        if r["role"] not in V4_ROLES:
            raise SystemExit(f"{path}: {r['set']} has the role {r['role']!r}: train or heldout_test")
        if not re.fullmatch(r"[0-9a-f]{40}", r["revision"]):
            raise SystemExit(f"{path}: {r['set']} has no fixed revision (40 hexadecimal digits)")
        if not re.fullmatch(r"[\w.\-]+/[\w.\-]+", r["set"]) or ".." in r["set"]:
            raise SystemExit(f"{path}: {r['set']!r} is no <owner>/<set>")
        r.update(at=k, owner=r["set"].split("/")[0].lower(), role=V4_ROLES[r["role"]])
        roles.setdefault(r["owner"], set()).add(r["role"])
    names = [r["set"].lower() for r in rows]
    if len(set(names)) < len(names):
        raise SystemExit(f"{path}: {next(n for n in names if names.count(n) > 1)} is listed twice")
    both = sorted(o for o, x in roles.items() if len(x) > 1)
    if both:
        raise SystemExit(f"{path}: {', '.join(both[:5])}: an owner is for training or for the test, not both")
    return rows


def v4_test_owners(rows) -> set[str]:
    """Every owner (lower case) no run may train on: the 30 of UNSEEN_OWNERS and the candidate file's held-out ones."""
    return set(UNSEEN_OWNERS) | {r["owner"] for r in rows if r["role"] == "heldout_test"}


def v4_train_rows(rows) -> list[dict]:
    """The candidate rows that may be trained on: the role train, without any test owner whatever the file says."""
    test = v4_test_owners(rows)
    return [r for r in rows if r["role"] == "train" and r["owner"] not in test]


def v4_robot(robot: str, set_name: str) -> str:
    """One robot type for the many spellings of these sets ("so_follower", "so-101", "SO101_Follower"), so that tag_of's rule reads it: an SO-101 if
    the type or the set's name says so, else an SO-100 (the same arm to the model, but for its tag)."""
    return "so101_follower" if re.search(r"so[-_]?101", f"{robot} {set_name.split('/')[-1]}", re.I) else "so100_follower"


def v4_rows(name: str) -> list[dict]:
    """so100_v4_<name>.csv of $OPI_SO100_V4_DIR, [] without the variable."""
    folder = os.environ.get(V4_DIR)
    if not folder:
        return []
    with open(Path(folder) / f"so100_v4_{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


# The stores with two wrist cameras (two arms, or a person's two hands): the loader reads wrist_left/ and wrist_right/
# (wrist_pair.py) and gives wrist_left_image and wrist_right_image. Their old wrist/ folder holds both views stitched into
# one picture; it is only read, cut in two, for a shard without a pair. Every other store has one wrist camera at most.
TWO_WRISTS = ("yam_abc", "yam_molmoact", "fineart", "agibot", "robocolosseum_yam", "human1m_studio", "galaxea", "habit",
              "raiden_teleop", "raiden_paired")


def value_only(name: str, info: dict) -> bool:
    """Whether a store's samples train the value expert and nothing else (info: its meta/info.json). Narrower than
    role "value": with train.py --fail-policy low_q (not run v2's default) droid_fail's and armnetbench_fail's
    failures also train the policy, at a low quality level."""
    return bool(info.get("value_only", False)) or SOURCES[name].kind in ("paired", "view")


def source_step(src: Source, fps: float | None = None) -> int:
    """Native frames per model step: the source's own, or for a community set from its own rate."""
    if src.kind == "community" and fps is not None:
        return step_for(fps)
    return src.step


def manifest_rows(source: str | None = None, keep_only: bool = True) -> list[dict]:
    """The community sets of so100_manifest.csv (built by build_manifest.py); so100_v4's are in its own manifest (v4_rows), and only when it is named."""
    if source == "so100_v4":
        rows = v4_rows("manifest")
    else:
        with open(MANIFEST, newline="") as f:
            rows = list(csv.DictReader(f))
    if source:
        rows = [r for r in rows if r["source"] == source]
    if keep_only:
        rows = [r for r in rows if r["keep"] == "yes"]
    return rows


# ---------- the main camera of the community sets ----------
# The aggregations renamed every set's cameras to image, image2, ...; "image" is a scene view on most sets
# but the wrist camera on some. We looked at a first frame of every camera of every kept set
# (docs/pilots/2026-12-21-v2-data.md, section 9) and wrote down, per set, what "image" shows (view:
# scene, wrist or blank) and the camera we use (main_camera: a scene camera, or empty to leave the set
# out). Camera names do not tell: "wrist" is a scene camera on some sets and "top" a wrist camera on others.
CAMERA_CHECK = HERE / "so100_cameras.csv"


def camera_check() -> dict[tuple[str, str], dict]:
    with open(CAMERA_CHECK, newline="") as f:
        return {(r["source"], r["set"]): r for r in csv.DictReader(f)}


def camera_faults(source: str) -> dict[str, str]:
    """{set: what is wrong} of the community sets whose packed pictures no one should train on (the check's `fault`). The loader leaves
    them out of the stores as they are (V2Frames._set_rules). To use a set's better camera instead: name it in main_camera, empty its
    fault, run build_manifest.py --cameras, and pack the source again."""
    return {s: r["fault"] for (src, s), r in camera_check().items() if src == source and r.get("fault")}


# Sets whose cameras were swapped part of the way through: {(source, set): (first, last)} episode of the uploader's own set (src_episode, which a
# repack keeps) whose packed picture is the gripper camera's. The rest of the set is a good scene view (all looked at, 26 Dec).
SWAPPED_EPISODES = {("so100_v1", "Chojins/chess_game_000_white_red"): (51, 102), ("so100_v1", "Chojins/chess_game_009_white"): (331, 341)}


def camera_faulty(source: str, sets, src_episodes) -> list[bool]:
    """Per episode: no one should train on its packed pictures (camera_faults for its whole set, or SWAPPED_EPISODES)."""
    fault = camera_faults(source)
    return [s in fault or ((r := SWAPPED_EPISODES.get((source, s))) is not None and r[0] <= int(e) <= r[1]) for s, e in zip(sets, src_episodes)]


def choose_camera(source: str, set_name: str, cameras, check: dict) -> tuple[str | None, str]:
    """The main camera (short name, e.g. 'image2') of a community set and, when there is none, why.
    cameras: the set's camera names; check: camera_check(). A set nobody has looked at is left out."""
    r = check.get((source, set_name))
    if r is None:
        return None, "camera not checked" if "image" in cameras else "no main camera"
    if r["view"] == "blank":
        return None, "main camera blank"
    if not r["main_camera"]:
        return None, "main is wrist"
    if r["main_camera"] not in cameras:
        return None, "no main camera"
    return r["main_camera"], ""


_SET_CAMERAS: dict[tuple[str, str], str] = {}


@lru_cache(maxsize=2)
def _v4_cameras(path: str, stamp: int) -> dict[str, str]:
    """{set: main camera} of so100_v4's manifest, read once. stamp: the file's time, so a new file is read."""
    with open(path, newline="") as f:
        return {r["set"]: r["main_camera"] for r in csv.DictReader(f)}


def set_camera(src: Source, set_name: str = "") -> str:
    """The LeRobot feature key of the camera we use: the source's own, or for a community set the
    main_camera of its manifest row."""
    if src.kind != "community":
        return src.camera
    if src.name == "so100_v4":                       # its own manifest, whole feature keys
        p = Path(os.environ[V4_DIR]) / "so100_v4_manifest.csv" if os.environ.get(V4_DIR) else None
        return _v4_cameras(str(p), p.stat().st_mtime_ns).get(set_name) or src.camera if p else src.camera
    if not _SET_CAMERAS:
        _SET_CAMERAS.update({(r["source"], r["set"]): r.get("main_camera") or ""
                             for r in manifest_rows(keep_only=False)})
    cam = _SET_CAMERAS.get((src.name, set_name))
    return f"observation.images.{cam}" if cam else src.camera


# ---------- the gripper of the community sets ----------
# In each set's own units, a larger gripper value means wider jaws on every set we could judge (69 sets of 53
# uploaders; docs/pilots/2026-12-21-v2-data.md, section 9). The loader turns the gripper of the uploaders listed
# here over after scaling: nobody now. Until 26 Dec it listed psg777, whose 16 sets count like all others: their
# arm rests with shut jaws (about 2), opens to 20 or 32 over the object, carries it at 3 (tape) or 12.5 (cube, held
# against a command of 2.3) and lets go at 9 to 24.
GRIPPER_LOW_OPEN_OWNERS = ()
# Uploaders whose reasoning labels were asked with open and shut the wrong way round (the list above, 25 Dec): their
# texts call shut jaws open, so v2_frames.ReasonView leaves them out. Take a name off once its sets are labelled again.
REASON_GRIPPER_WRONG = ("psg777",)
# A set whose gripper value spans less than this (p01 ... p99, its own units: degrees or 0 ... 100)
# does not use its gripper (pushing, drawing, a stuck reading). Scaling that span to 0 ... 1 would
# turn noise into full open-close swings, so stats_v2 gives it the range pooled over its robot type.
MIN_GRIPPER_SPAN = 5.0


# Community sets in degrees that so100_calib.py cannot tell from sets in -100 ... 100, because no joint of theirs passes 100: the step
# between their values is 360 / 4096 of a turn on every joint. Found by that check on all 928 sets (26 December 2026); it agrees with
# the calibration file on every other set a run trains on. so101_sim is written in degrees and has no servo step at all; its one
# statistics entry has the source's name.
SO100_IN_DEGREES = ("so100_v3/willnorris/cylinder-in-box-hillside-1", "so100_v3/willnorris/cylinder-in-box-hillside-2", "so101_sim")


def _owner(key: str) -> str:
    parts = key.split("/")
    return parts[-2] if len(parts) >= 2 else ""


def reason_gripper_wrong(key: str) -> bool:
    """True for a community set (its statistics key) whose reasoning labels say open for shut."""
    return _owner(key) in REASON_GRIPPER_WRONG


def gripper_low_open(key: str) -> bool:
    """True for a community set whose gripper value falls as the jaws open. key: '<owner>/<set>' or a
    statistics key '<source>/<owner>/<set>'; anything else (a source, a pooled key) is False."""
    return _owner(key) in GRIPPER_LOW_OPEN_OWNERS


# ---------- the instructions of the community sets ----------
# Rules that mark an instruction as unusable (docs/pilots/2026-12-21-v2-data.md, section 9). The loader
# drops episodes whose instruction breaks one ($OPI_V2_LABELS, label_mode below).
LABEL_RULES = ("empty", "identifier", "placeholder", "short", "meta")
# The recording tool's default task string, left unchanged by many uploaders: right on about two
# thirds of the sets we looked at, so it is dropped only in "strict" mode.
LABEL_TEMPLATE = "grasp a lego block and put it in the bin"
_PLACEHOLDER = re.compile(r"^(tests?\d*|testing|debug|demo|do nothing|nothing|none|null|task( desc)?|default|"
                          r"record(ing)?|pick|place|grab|grasp|move|push|eval|train(ing)?|data(set)?|teleoperation)"
                          r"( \d+)?$")
_META = re.compile(r"\banomal|\berrors?\b|\bfailures?\b|\bincorrect|\bwrong(ly)?\b|"
                   r"\b\d+\s*[-:]\s*\d+\b.*\b\d+\s*[-:]\s*\d+\b")      # two episode ranges, "0-4: ..., 5-9: ..."


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def label_problem(text: str, set_name: str = "") -> str | None:
    """Why an instruction is unusable, or None:
      empty        no text
      identifier   a file or set name, not a sentence ("toffee_to_hand", "push_0094", the set's own name)
      placeholder  a filler word ("test1", "Do Nothing", "teleoperation", "task desc")
      short        under 3 words ("Play LA", "pack stuff.")
      meta         describes deliberate errors or anomalies, or lists episode ranges
      template     the recording tool's default task (only counted in strict mode)"""
    t = (text or "").strip()
    if not t:
        return "empty"
    n = _norm(t)
    tail = _norm(set_name.split("/")[-1]) if set_name else ""
    if (" " not in t and re.search(r"[_\-]", t)) or (n == tail and len(n.split()) < 4):
        return "identifier"
    if _PLACEHOLDER.match(n):
        return "placeholder"
    if len(n.split()) < 3:
        return "short"
    if _META.search(t.lower()):
        return "meta"
    if n == LABEL_TEMPLATE:
        return "template"
    return None


def label_mode(mode: str | None = None) -> str:
    """off: keep every instruction; drop (default): drop LABEL_RULES; strict: also the template."""
    m = (mode or os.environ.get("OPI_V2_LABELS") or "drop").strip().lower()
    if m not in ("off", "drop", "strict"):
        raise ValueError(f"OPI_V2_LABELS={m!r}: use off, drop or strict")
    return m


def label_dropped(text: str, set_name: str = "", mode: str | None = None) -> str | None:
    """The rule that drops this instruction under the mode, or None if it stays."""
    m = label_mode(mode)
    if m == "off":
        return None
    p = label_problem(text, set_name)
    if p in LABEL_RULES or (m == "strict" and p == "template"):
        return p
    return None


def read_token() -> str | None:
    """$HF_TOKEN, or else ~/.config/open-pi/hf_token. Never printed."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    p = Path("~/.config/open-pi/hf_token").expanduser()
    return p.read_text().strip() if p.exists() else None
