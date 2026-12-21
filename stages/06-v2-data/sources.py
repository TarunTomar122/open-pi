"""The v2 robot data sources: where each one lives on the Hub, its camera, rate and embodiment.

Only the standard library here, so every script and the fetch helper can import it.

The model runs at about 5 Hz on every robot (Bridge's own rate): one model step is `step` native
frames, a chunk is `horizon` model steps (at most 8, 1.6 s), and the past frames are 1 s apart.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "so100_manifest.csv"

MODEL_HZ = 5.0
CHUNK = 8                  # model steps in a chunk, as in v1 (vla.CHUNK)
ACT_DIM = 7                # the shared action width: 6 arm numbers and the gripper in slot 6
STATE_DIM = 7              # the shared state width, same slots
GRIPPER = 6                # the gripper slot: 1 = open, 0 = closed, on every robot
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
}

# The robot tag the model writes into its prompt ("Robot: <tag>", stages/02-base-vla/V2.md). Statistics
# stay per source (per set for the community data), which is finer than per tag.
TAGS = {"bridge": "widowx", "fractal": "google_robot", "bc_z": "google_robot", "taco_play": "franka",
        "droid": "franka"}


def tag_of(source: str, robot: str = "") -> str:
    if source in TAGS:
        return TAGS[source]
    return "so101" if robot.startswith("so101") else "so100"


@dataclass(frozen=True)
class Source:
    name: str               # folder name under raw/v2/ and datasets/v2/
    kind: str               # bridge | lerobot_v2 | lerobot_v3 | community
    repo: str
    revision: str
    licence: str            # as we read it (docs/pilots, licence pilot and the v2 data note)
    embodiment: str
    camera: str             # the main view, a LeRobot feature key
    fps: float              # native rate (community sets: the usual rate; each set's own is in its info.json)
    step: int               # native frames per model step (community sets: from each set's own rate)
    horizon: int            # model steps per chunk (<= CHUNK)
    action: str             # delta_eef | joint_abs
    gb_download: float      # what fetch_v2.sh downloads (main camera, tables, meta), from the Hub listing


def step_for(fps: float) -> int:
    """Native frames per model step for a community set. Rates that are not a whole multiple of
    5 Hz are refused (the manifest marks those sets as left out)."""
    s = fps / MODEL_HZ
    if abs(s - round(s)) > 1e-6 or round(s) < 1:
        raise ValueError(f"{fps} fps is not a whole multiple of {MODEL_HZ} Hz")
    return int(round(s))


SOURCES = {s.name: s for s in [
    Source("bridge", "bridge", "IPEC-COMMUNITY/bridge_orig_lerobot", "0e9d76d07e9df3ea3eba257b2520d4913833fad2",
           "CC BY 4.0", "widowx_bridge", "observation.images.image_0", 5, 1, 8, "delta_eef", 0.0),
    Source("fractal", "lerobot_v2", "IPEC-COMMUNITY/fractal20220817_data_lerobot",
           "91bf7d7f7ce50770a1ba5c6db14b8d1c0815122e", "CC BY 4.0", "google_fractal", "observation.images.image",
           3, 1, 5, "delta_eef", 21.9),
    Source("bc_z", "lerobot_v2", "IPEC-COMMUNITY/bc_z_lerobot", "ddc4da6f3baa0196e42d22a177d038274b0ba8ae",
           "CC BY 4.0", "google_bcz", "observation.images.image", 10, 2, 8, "delta_eef", 15.4),
    Source("taco_play", "lerobot_v2", "IPEC-COMMUNITY/taco_play_lerobot", "f46f2478738d33cbc67317d879aa091567f0db8e",
           "CC BY 4.0", "franka_taco", "observation.images.rgb_static", 15, 3, 8, "delta_eef", 0.84),
    Source("droid", "lerobot_v3", "lerobot/droid_1.0.1", "71da9dcba338f53889907ac5762a2ebc6c2e55ff",
           "CC BY 4.0", "franka_droid", "observation.images.exterior_1_left", 15, 3, 8, "delta_eef", 167.5),
    Source("so100_v1", "community", "HuggingFaceVLA/community_dataset_v1", "9aec91fdb060ef116fb200abb17e3c0994147c80",
           "per set (manifest)", "so100", "observation.images.image", 30, 6, 8, "joint_abs", 59.7),
    Source("so100_v2", "community", "HuggingFaceVLA/community_dataset_v2", "815dd11af21a488d2c8c6a87e550d6e890fbf558",
           "per set (manifest)", "so100", "observation.images.image", 30, 6, 8, "joint_abs", 61.1),
    Source("so100_v3", "community", "HuggingFaceVLA/community_dataset_v3", "89a1ecc770b1e99112d845e13076db1b481eb13a",
           "per set (manifest)", "so100", "observation.images.image", 30, 6, 8, "joint_abs", 212.1),
]}
# Fractal's 3 Hz is not a multiple of 5 Hz: it keeps its own rate, one native frame per model step
# (0.33 s), and a chunk of 5 steps (1.67 s), the nearest to Bridge's 1.6 s.


def source_step(src: Source, fps: float | None = None) -> int:
    """Native frames per model step: the source's own, or for a community set from its own rate."""
    if src.kind == "community" and fps is not None:
        return step_for(fps)
    return src.step


def manifest_rows(source: str | None = None, keep_only: bool = True) -> list[dict]:
    """The community sets of so100_manifest.csv (built by build_manifest.py)."""
    with open(MANIFEST, newline="") as f:
        rows = list(csv.DictReader(f))
    if source:
        rows = [r for r in rows if r["source"] == source]
    if keep_only:
        rows = [r for r in rows if r["keep"] == "yes"]
    return rows


def read_token() -> str | None:
    """$HF_TOKEN, or else ~/.config/open-pi/hf_token. Never printed."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    p = Path("~/.config/open-pi/hf_token").expanduser()
    return p.read_text().strip() if p.exists() else None
