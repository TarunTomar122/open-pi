# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0", "pyarrow==26.0.1"]
# ///
"""Back up the prepared data to Hugging Face, and keep the copy in sync (docs/data.md, "Backup on
Hugging Face").

Every logical set goes to its own dataset repository, `<user>/open-pi-<set>`. Paths in a repository
are the paths under the data root ($OPI_DATA), so restoring is one download per repository into the
data root. Sets whose sources allow redistribution are public; the rest are private (SETS below says
which, and why).

  uv run stages/00-set-the-table/data/hf_backup.py plan                  # what a sync would do
  uv run stages/00-set-the-table/data/hf_backup.py sync                  # every set that exists
  uv run stages/00-set-the-table/data/hf_backup.py sync --sets bridge-frames,bridge-latents
  uv run stages/00-set-the-table/data/hf_backup.py verify                # file counts and bytes
  uv run stages/00-set-the-table/data/hf_backup.py coverage              # files no set holds
  uv run stages/00-set-the-table/data/hf_backup.py quota                 # private storage in use
  uv run stages/00-set-the-table/data/hf_backup.py restore [--sets ...]  # download into $OPI_DATA

A sync uploads only files that are new, whose size differs from the copy on the Hub, or whose
modification time changed since this machine last uploaded them (kept in ~/.cache/open-pi-hf-sync).
Public copies of JSON files in a set with `redact` keys (hardware names that some step reports
write) say "removed" for those values; everything else is uploaded byte for byte.
`--rehash` sends every file; the Hub's deduplication then transfers only what changed. Files
deleted locally stay on the Hub: this is a backup. An interrupted sync resumes when run again.

Safety rules:
- A private set is never uploaded into a repository that is public; the sync stops that set.
- A set with a file of a source that may not be passed on (sources.py, redistribute=False) is never uploaded, public or
  private; the sync stops that set.
- A public set is scanned for leaks first (tools/leak_patterns.txt, plus the private pattern
  file named by OPI_LEAK_PATTERNS when it is set): text files whole, and the string columns of
  Parquet files. A match stops that set. Raw third-party downloads are not scanned.
- Before a private upload, the private storage in use plus the new bytes must stay under the
  account's private limit (100 GB on a free account; --private-limit-gb); otherwise the set is
  skipped and reported, not half uploaded.

The token is read from $HF_TOKEN, or else from ~/.config/open-pi/hf_token. It is never printed.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

GH = "https://github.com/TarunTomar122/open-pi"
DATA_DOC = f"{GH}/blob/main/docs/data.md"
CODE = f"{GH}/blob/main/stages/00-set-the-table/data"
REPO_ROOT = Path(__file__).resolve().parents[3]
STATE_DIR = Path("~/.cache/open-pi-hf-sync").expanduser()
STAGE_DIR = Path(os.environ.get("OPI_HF_STAGE", "~/open-pi-hf-stage")).expanduser()
TOKEN_FILE = Path("~/.config/open-pi/hf_token").expanduser()
USER = os.environ.get("OPI_HF_USER", "tarat122")
# "*.tmp[0-9]*": a shard tar pack_v2.py or pack_wrist.py is still writing (<name>.tmp<pid>).
SKIP_ALWAYS = (".cache/*", "*/.cache/*", "*.tmp", "*.tmp[0-9]*", "*.incomplete", "*.lock", "*/__pycache__/*")


def script(name: str) -> str:
    return f"[`{name}`]({CODE}/{name})"


@dataclass
class Part:
    path: str                      # folder or file under the data root
    include: list[str] | None = None   # fnmatch patterns on the path relative to `path`
    exclude: list[str] = field(default_factory=list)


@dataclass
class Set:
    name: str
    private: bool
    why: str                       # why public or private, one line
    parts: list[Part]
    licence: str                   # the card's licence tag
    title: str
    what: str                      # what it is (markdown)
    built: str                     # how we built it (markdown)
    credits: str                   # licence and source credits (markdown)
    raw: bool = False              # a third-party download as fetched: no leak scan
    optional: bool = False         # may not exist yet; skipped quietly
    redact: tuple[str, ...] = ()   # JSON keys whose values the public copy replaces with "removed"
    base: str = ""                 # repo paths are relative to this folder (default: the data root)
    own_card: bool = True          # False: the repository's README is a file of the set (or written by hand)
    repo_name: str = ""            # the repository's name, if not open-pi-<name>

    @property
    def repo(self) -> str:
        return f"{USER}/{self.repo_name or 'open-pi-' + self.name}"


WEB = ["aokvqa", "clevr", "ln", "sat", "vg", "visual7w", "vqav2", "vsr"]
ROBOT = ["libero", "rpobj", "rpreg", "rssim"]
# Hardware fields some step reports write; public copies say "removed" instead.
HW_KEYS = ("device", "devices", "gpu", "gpus", "gpu_name", "host", "hostname", "node", "nodes")
BRIDGE_CREDIT = ("BridgeData V2 (Walke et al., 2023, <https://rail-berkeley.github.io/bridgedata/>), "
                 "CC BY 4.0, read from the LeRobot copy `IPEC-COMMUNITY/bridge_orig_lerobot`.")
ECOT_CREDIT = ("Embodied Chain-of-Thought labels (Zawalski et al., 2024, "
               "`Embodied-CoT/embodied_features_bridge`), MIT.")

YAM_LAYOUT = ("Frames are 256 × 256 JPEG at quality 90 on the 5 Hz grid (`frames/`). State and action have 14 numbers: the left "
              "arm in 0-6 and the right in 7-13, each six joints in degrees and a gripper in 0 ... 100 (100 = open); the "
              "action is the absolute joint target. `meta/stats.json` has the statistics, also of the targets relative to "
              "the state, which is how our loader serves them. `wrist_left/` and `wrist_right/` hold the two wrist cameras, "
              "one 256 × 256 image per row and camera (`wrist_offset` -1: none).")
YAM_BUILT = (f"[`yam.py`]({GH}/blob/main/stages/06-v2-data/yam.py) and "
             f"[`yam_modal.py`]({GH}/blob/main/stages/06-v2-data/yam_modal.py).")
PAIRED_TABLE = ("Frames are 256 × 256 JPEG at quality 90 on a 5 Hz grid (`frames/`, wrist views in `wrist/`, of two arms in `wrist_left/` and `wrist_right/`). "
                "`meta/episodes.parquet` has `success`, `partial_success`, `policy`, `pair` (the two halves share it), "
                "`pair_by` (what the halves share: `same_policy`, `start`, `scene_task` or `scene_policy`) and `match_group` (the "
                "scene, a number).")
PAIRED_BUILT = (f"[`paired.py`]({GH}/blob/main/stages/06-v2-data/paired.py) and "
                f"[`paired_modal.py`]({GH}/blob/main/stages/06-v2-data/paired_modal.py).")

SETS: list[Set] = [
    Set("bridge-frames", False, "Bridge frames and robot states only (CC BY 4.0); the subtask labels are kept apart",
        [Part("datasets/bridge_jpeg", exclude=["labels/*"])], "cc-by-4.0",
        "open-π1: Bridge frame store",
        "Every `image_0` camera frame of BridgeData V2 (53,192 episodes, 1.89 million frames), decoded once "
        "and stored as 256 × 256 JPEG at quality 90 in one tar file per chunk (`frames/`), with the robot "
        "states, actions and the byte offset of each frame (`data/`), the episode table, splits, environment "
        "map, normalisation statistics and instruction text embeddings (`meta/`), and the per-chunk build "
        "reports (`reports/`). The subtask labels sit in a separate private repository, because their source "
        "states no licence.",
        f"Steps P1–P7 of [docs/data.md]({DATA_DOC}): {script('p4_frames.py')} decodes the videos, "
        f"{script('p5_splits.py')} makes the splits, {script('p6_stats.py')} the statistics and "
        f"{script('p7_text.py')} the text embeddings (SigLIP 2 base).",
        f"Derived from {BRIDGE_CREDIT} Please cite BridgeData V2 when you use it."),
    Set("v2-bridge-ivy", False, "Bridge frames and robot states (CC BY 4.0) with machine-written instructions",
        [Part("datasets/v2/bridge_ivy", exclude=["meta/plan.json"])], "cc-by-4.0",
        "open-π1: v2 robot store, Bridge episodes with Ivy's instructions",
        "Teleoperated BridgeData V2 episodes that carry no instruction of their own, each with one written by a "
        "vision model: Ivy (Interlatent) with GPT 6.1 Sol (OpenAI), from 10 frames of the episode. Only episodes "
        "of our Bridge training split are here. In a test on 40 episodes that do have an instruction, 29 of the "
        "written ones matched it fully, 8 in part and 1 not at all; in the other 2 Bridge's own label looked wrong. "
        "Object names are often plain (\"green object\"). `meta/episodes.parquet` has the text, the model's own "
        "confidence and whether it saw the task completed; `episode` is the episode number of the LeRobot copy. "
        "The frames are 256 × 256 JPEG at quality 90, 5 Hz (`frames/`), the same bytes as in "
        "`open-pi-bridge-frames`, with state, action and JPEG offsets in `data/` and Bridge's normalisation "
        "statistics in `meta/stats.json`.",
        f"[`bridge_ivy.py`]({GH}/blob/main/stages/06-v2-data/bridge_ivy.py), from `open-pi-bridge-frames` and the labels in "
        "`open-pi-ivy-labels`.",
        f"Derived from {BRIDGE_CREDIT} Please cite BridgeData V2 when you use it. Instructions: Ivy (Interlatent) with "
        "GPT 6.1 Sol. They are output of an OpenAI model, so read OpenAI's terms before you train on them.",
        optional=True),
    Set("v2-yam-abc", False, "its source is Apache-2.0", [Part("datasets/v2/yam_abc", exclude=["meta/plan.json"])], "apache-2.0",
        "open-π1: v2 robot store, two YAM arms, ABC-130k",
        "About 900 hours of ABC-130k (two I2RT YAM arms), top and wrist cameras: up to 5 hours of each of its tasks (196 "
        "after merging duplicates), episodes with subtask labels first (about 530 hours), then episodes without. " + YAM_LAYOUT + " The source's 224 × 224 videos hold a wide picture between black bars; the bars are "
        "cut and the picture resized. `meta/episodes.parquet` keeps the subtask labels (`subtask_rows`, `subtasks`) and "
        "`skip_rows`, the 5 Hz rows of the segments the annotators marked \"mistake\" (start and end pairs): the frames "
        "are here, but our loader never draws a training chunk that touches one. `has_subtasks` is false on the "
        "unlabelled episodes: nobody marked the mistakes in those, so they are still in. In the labelled episodes "
        "mistakes are about 7% of the time.",
        YAM_BUILT, "ABC-130k (XDOF, `xdof/ABC-130k`), Apache-2.0, read from the LeRobot copy `lerobot/abc_130k_v3_train`, "
        "which also has the subtask labels. Changes: a selection of episodes, 5 Hz, cropped and resized "
        "frames, new units. Please cite ABC-130k.", optional=True),
    Set("v2-yam-molmoact", False, "its source is Apache-2.0", [Part("datasets/v2/yam_molmoact", exclude=["meta/plan.json"])],
        "apache-2.0", "open-π1: v2 robot store, two YAM arms, MolmoAct2",
        "About 52 hours of Ai2's MolmoAct2-BimanualYAM dataset (two I2RT YAM arms), top and wrist cameras: every episode of 194 "
        "evenly spaced video files. " + YAM_LAYOUT + " The operator's task is the first instruction (tasks that say the same "
        "thing in two ways are merged), Ai2's per-episode instruction the second.",
        YAM_BUILT, "MolmoAct2-BimanualYAM Dataset (Ai2; Fang, Duan et al., 2026, 'MolmoAct2: Action Reasoning Models for "
        "Real-world Deployment', arXiv 2605.02881), Apache-2.0, read from `allenai/MolmoAct2-BimanualYAM-Dataset`. "
        "Changes: a selection of episodes, 5 Hz, resized frames, new units. Please cite MolmoAct2.",
        optional=True),
    Set("v2-fineart", False, "its source is CC BY 4.0", [Part("datasets/v2/fineart", exclude=["meta/plan.json"])], "cc-by-4.0",
        "open-π1: v2 robot store, two ALOHA arms, FineART",
        "About 448 hours of FineART (two Trossen ALOHA arms), the camera from above and both wrist cameras: 11,071 episodes of 149 tasks, "
        "at most 4 hours of each. " + YAM_LAYOUT + " `meta/episodes.parquet` keeps the annotators' subtasks (`subtask_rows`, "
        "`subtasks`) and each episode's own rate (`fps`: some run at 90 Hz). We left out 498 of the source's 40,543 "
        "episodes: their rows cover only the first third of their video, so pictures and joints do not match. The first "
        "picture of nearly every source video is black; the next one stands for it.",
        f"[`bimanual.py`]({GH}/blob/main/stages/06-v2-data/bimanual.py) and "
        f"[`bimanual_modal.py`]({GH}/blob/main/stages/06-v2-data/bimanual_modal.py).",
        "FineART (Scale AI and Hugging Face LeRobot; Choghari et al., 2026, arXiv 2609.36416), CC BY 4.0, read from "
        "`lerobot/FineART`. Changes: a selection of episodes, 5 Hz, resized frames, new units, "
        "repaired task names. Please cite FineART.", optional=True),
    Set("bridge-labels", True, "subtask text comes from the steering labels, which state no licence",
        [Part("datasets/bridge_jpeg/labels")], "other",
        "open-π1: Bridge subtask labels (private)",
        "One subtask phrase per Bridge frame (`episode_index`, `frame_index`, `raw_step`, `subtask`, "
        "`subtask_src`), the stage-4 labels.",
        f"Step P7 ({script('p7_labels.py')}), through the label join of step P3.",
        "Built from `Embodied-CoT/steering_features_bridge`, which states no licence, so this stays "
        "private; and from ECoT labels (MIT). Frames: BridgeData V2, CC BY 4.0."),
    Set("bridge-latents", False, "Wan 2.1 VAE latents of Bridge frames (CC BY 4.0 data, Apache-2.0 VAE)",
        [Part("datasets/bridge_latents")], "cc-by-4.0",
        "open-π1: Bridge video latents",
        "Wan 2.1 VAE latents (16 × 32 × 32, float16) of 1,187,185 frames from 34,999 whole Bridge episodes "
        "(every one of the 34,699 stage-2 training episodes and 300 validation episodes), in 274 shards of 128 "
        "episodes (`shards/shard-NNN.npy` with a Parquet table of episode and frame per shard, and "
        "`index.parquet` over all of them), plus the plan. Shards 0 to 72 are the first, evenly spread "
        "subset of 9,300 episodes (`plan-subset.parquet`). "
        "`report.json` holds the per-channel mean and standard deviation. These are the stage-3 "
        "video-prediction targets.",
        f"Step P8 ({script('p8_latents.py')}), with `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (`vae/`, Apache-2.0).",
        f"Derived from {BRIDGE_CREDIT} The VAE is Wan 2.1 (Apache-2.0).", redact=HW_KEYS),
    Set("bridge-grounding", False, "questions we built from Bridge frames and ECoT boxes (CC BY 4.0, MIT)",
        [Part("derived/imagetext/records", include=[
            "bridge.parquet", "bridge_verified.parquet", "bridge_verify/*", "bridge_big/*",
            "bridge_big_verify/*", "d7/*", "d7_heldout/*"])], "cc-by-4.0",
        "open-π1: Bridge grounding questions",
        "About 2.3 million grounding questions on Bridge frames (group A of the stage-2 image-text mix): "
        "object boxes, gripper points now and in one second, gripper traces, object lists, left or right, "
        "closer to the gripper, and the next move, with held-out sets from validation episodes. Each record "
        "points into the frame store (`open-pi-bridge-frames`) by tar file and byte offset, so no image is "
        "copied. `*_verify` folders hold the second-detector (OWLv2) results used to drop wrong boxes.",
        f"Step P12 ({script('p12_bridge.py')}, {script('p12_bridge_big.py')} and {script('p12_verify.py')}).",
        f"Frames: {BRIDGE_CREDIT} Boxes, gripper positions and move primitives: {ECOT_CREDIT} "
        "The box check uses OWLv2 (`google/owlv2-base-patch16-ensemble`, Apache-2.0)."),
    Set("robot-scenes", False, "sources allow reuse (Apache-2.0, MIT); made public on 21 Dec 2026",
        [Part("derived/imagetext/images", include=[f"{p}-*" for p in ROBOT]),
         Part("derived/imagetext/records", include=[f"{p}-*" for p in ROBOT]),
         Part("derived/imagetext/prep", include=["refspatial_qa.parquet", "robopoint_qa.parquet"])], "other",
        "open-π1: varied robot-scene grounding, group F",
        "Group F of the stage-2 image-text mix: RoboPoint, the RefSpatial simulator part and LIBERO-90 "
        "frames resized to 256 × 256 JPEG in tar files, with one Parquet table of questions per build task.",
        f"Step P12, group F ({script('p12_robot_download.py')}, {script('p12_robot_build.py')}).",
        "RoboPoint (`wentao-yuan/robopoint-data`, Apache-2.0), RefSpatial (`JingkunAn/RefSpatial`, Apache-2.0), "
        "LIBERO-90 through ECoT-Lite (`Embodied-CoT/embodied_features_and_demos_libero`, MIT). We follow these "
        "cards; the simulated scenes also contain 3D assets that carry their own licences."),
    Set("imagetext-web", True, "images from COCO, Flickr, Visual Genome and other web photo sets",
        [Part("derived/imagetext/images", include=[f"{p}-*" for p in WEB]),
         Part("derived/imagetext/records", include=[f"{p}-*" for p in WEB]),
         Part("derived/imagetext/prep", include=["vg_*"]),
         Part("derived/imagetext/reports"),
         Part("derived/imagetext/index.parquet"), Part("derived/imagetext/manifest.json")], "other",
        "open-π1: web image-text mix (private)",
        "Groups B–E of the stage-2 image-text mix (Visual Genome boxes and points, SAT, VSR, CLEVR, VQAv2, "
        "A-OKVQA, Visual7W, Localized Narratives), every image resized to 256 × 256 JPEG in tar files with "
        "one Parquet table of records per build task, plus the joined index of all groups and the build "
        "manifest.",
        f"Step P12 ({script('p12_download.py')}, {script('p12_build.py')}, {script('p12_check.py')}).",
        "Each record keeps its source's licence in its `licence` column. The photos come from COCO, Flickr, "
        "Visual Genome, Open Images and ADE20K, whose image terms differ, so this stays private."),
    Set("fast", False, "a tokenizer fit on Bridge actions (CC BY 4.0 data, Apache-2.0 tokenizer)",
        [Part("derived/fast")], "apache-2.0",
        "open-π1: FAST action tokenizer fit on Bridge",
        "Three FAST action tokenizers (vocabulary 1,024; DCT scale 10, 25 and 50) fit on Bridge training "
        "actions, each with its fit report (`fit.json`).",
        f"Fit as described in [docs/data.md]({DATA_DOC}), starting from `physical-intelligence/fast`.",
        f"Base tokenizer: `physical-intelligence/fast` (Apache-2.0). Actions: {BRIDGE_CREDIT}"),
    Set("fast-codes", False, "codes of Bridge action chunks (CC BY 4.0 data, Apache-2.0 tokenizer)",
        [Part("derived/fast_codes")], "cc-by-4.0",
        "open-π1: precomputed FAST codes of Bridge chunks",
        "The FAST codes of every 8-action chunk of the stage-2 Bridge episodes (train and validation splits), "
        "one Parquet table per split (`episode_index`, `frame_index`, `codes`) for each fitted tokenizer, with "
        "a JSON report holding the tokenizer's fingerprint and the code lengths. Stage-2b training reads them "
        "instead of encoding every chunk while loading.",
        f"[`fast_codes.py`]({GH}/blob/main/stages/02-base-vla/fast_codes.py), with the tokenizers of `open-pi-fast`.",
        f"Tokenizer: `physical-intelligence/fast` (Apache-2.0), fit on Bridge actions. Actions: {BRIDGE_CREDIT}",
        optional=True),
    Set("join", False, "episode ids, match scores and relative paths only",
        [Part("derived/join")], "cc-by-4.0",
        "open-π1: Bridge to ECoT label join",
        "The table that maps every Bridge episode of the LeRobot copy to its ECoT label episode "
        "(`ipec_to_ecot.parquet`: ids, scores, relative paths), the unmatched episodes and the join log.",
        f"Step P3 ({script('p3_join.py')}); section 4 of [docs/data.md]({DATA_DOC}).",
        f"Built from {BRIDGE_CREDIT} and {ECOT_CREDIT}"),
    Set("checks", True, "check sheets show web photos; logs and versions are internal",
        [Part("derived/checks"), Part("versions.json"), Part("logs")], "other",
        "open-π1: data pipeline checks (private)",
        "The JSON report and picture sheets of every data step (P0–P12), the pinned versions of every "
        "download and package, and the data logs.",
        f"Written by the step scripts in [{'stages/00-set-the-table/data'}]({CODE}).",
        "Sheets show frames from Bridge (CC BY 4.0) and photos from the web image-text sets, whose terms "
        "differ, so this stays private."),
    Set("raw-bridge-data", False, "the LeRobot copy of BridgeData V2, CC BY 4.0, as downloaded",
        [Part("raw/ipec", exclude=["videos/*"])], "cc-by-4.0",
        "open-π1: raw BridgeData V2 tables (mirror)",
        "The `data/` (states, actions, one Parquet per episode) and `meta/` folders of "
        "`IPEC-COMMUNITY/bridge_orig_lerobot` exactly as we downloaded them; the videos sit in "
        "`open-pi-raw-bridge-videos` (split to keep each repository under 100,000 files).",
        f"Step P1 ({script('p1_download.py')}), at the revision pinned in `versions.json`.",
        BRIDGE_CREDIT, raw=True),
    Set("raw-bridge-videos", False, "the LeRobot copy of BridgeData V2, CC BY 4.0, as downloaded",
        [Part("raw/ipec", include=["videos/*", "meta/*"])], "cc-by-4.0",
        "open-π1: raw BridgeData V2 videos (mirror)",
        "The `image_0` camera videos (AV1) and `meta/` of `IPEC-COMMUNITY/bridge_orig_lerobot` exactly as we "
        "downloaded them.",
        f"Step P1 ({script('p1_download.py')}), at the revision pinned in `versions.json`.",
        BRIDGE_CREDIT, raw=True),
    Set("raw-labels", True, "the steering labels state no licence",
        [Part("raw/labels")], "other",
        "open-π1: raw ECoT and steering labels (private mirror)",
        "`Embodied-CoT/embodied_features_bridge` and `Embodied-CoT/steering_features_bridge` as downloaded.",
        f"Step P1 ({script('p1_download.py')}).",
        "ECoT labels: MIT. Steering labels: no licence stated, so private.", raw=True),
    # Not built yet: picked up by the sync once they exist.
    Set("bridge-sessions", False, "Bridge session index (CC BY 4.0)",
        [Part("derived/sessions")], "cc-by-4.0",
        "open-π1: Bridge recording sessions",
        "The BridgeData V2 recording sessions rebuilt from the raw release: which trajectory follows which, "
        "with first and last frames of each trajectory.",
        f"Step P14 ({script('p14_sessions_fetch.py')}, {script('p14_sessions.py')}).",
        BRIDGE_CREDIT, optional=True, base="derived/sessions", own_card=False),
    Set("reasoning", True, "reasoning text built partly from the steering labels, which state no licence",
        [Part("derived/reason")], "other",
        "open-π1: reasoning labels (private)",
        "Reasoning labels for Bridge chains: keyframes, detector hints, model replies and the checked "
        "reasoning tables.",
        f"Step P13 ({script('p13_keyframes.py')}, {script('p13_label.py')}, {script('p13_check.py')}).",
        "Inputs include the steering labels (no licence), so private.", optional=True),
    Set("reasoning-public", False, "our reasoning text (Apache-2.0) with Bridge references (CC BY 4.0) and ECoT points (MIT); no steering strings",
        [Part("derived/reason_public")], "apache-2.0",
        "open-π1: Bridge reasoning",
        "The public export of the reasoning labels: one row per keyframe with the memory, task-level and "
        "motion-level reasoning written by Qwen 3.5 397B (after reason_ends.py), the filled points, and references to the Bridge frame.",
        f"{script('reason_public.py')}, from the private `reasoning` set.",
        "Text: Apache-2.0. Bridge references and instructions: CC BY 4.0. Points: ECoT (MIT). The card "
        "(README.md, written by reason_public.py) has the full credits.",
        optional=True, base="derived/reason_public", own_card=False, repo_name="open-pi-bridge-reasoning"),
    Set("reasoning-v2", False, "our reasoning text (Apache-2.0) on episodes of openly licensed sets (CC BY 4.0, Apache-2.0, MIT)",
        [Part("derived/reason-v2", include=[
            "*/chains*.parquet", "*/chains*.json", "*/keyframes*.parquet", "*/label-off/reasoning.parquet", "*/label-off/mismatched.json",
            "*/label-off/dropped_steps.json"],
            exclude=["code/*", "pilot*/*", "gripcheck/*", "*.log", "*.pid"])], "apache-2.0",
        "open-π1: reasoning labels on the v2 robot sets",
        "**Which labels we use** (27 December 2026): independent readers checked samples of these labels against the videos, and our bar is under 20% wrong steps. "
        "`droid`, `fractal`, `yam_abc`, `yam_molmoact`, `so100_v2` and `so100_v3` did not pass, most often because the text was ahead of the video or named another object. "
        "We no longer train on their reasoning. The `droid` and `fractal` tables are now empty (the 26 December versions remain in this repo's history); `yam_abc`, `yam_molmoact` and `so100_v3` are left as they were on 26 December. So is the table of `so100_v2`. `so100_v1` was labelled again; its table here gets the new labels only once they pass that check.\n\n"
        "π1-style reasoning labels (memory with a plan, task-level and motion-level reasoning) for DROID, "
        "Fractal and other episodes of run v2, written by Qwen 3.5 397B without coordinate hints: per source the chosen "
        "chains, the keyframes with their gripper and motion hints, and `reasoning.parquet` (one row per keyframe). "
        "**The end of a task:** the subtask \"done\", a fully ticked plan and any text that says the task is over appear only at the final step "
        "of successful episodes. The labeller often wrote them earlier, while the arm was still moving away, and a policy "
        "trained on that stopped too early; `reason_ends.py` rewrote those steps. Episodes whose instruction the labeller did not see "
        "in the video have no rows in `reasoning.parquet`; `mismatched.json` beside it lists them (episode number and instruction), so that "
        "a training run can leave them out altogether. Task steps whose reasoning the robot's own gripper readings contradict (\"lifted\" before the "
        "arm rose, \"empty\" while it holds something) have no rows either; `dropped_steps.json` lists them (episode, frame, kind). The second round (25 December 2026) adds DROID and Fractal chains "
        "and the first on the community SO-100/101 sets and the two-arm YAM sets (`reason_more.py`; their chains and keyframes "
        "are the `-more` files). Frames are referenced by their place in the v2 packed store.",
        f"{script('reason_v2.py')} (docs/reasoning.md, section 7).",
        "Text: Apache-2.0 (written by Qwen 3.5 397B, Apache-2.0). Instructions: DROID (Khazatsky et al., 2024) "
        "and Fractal / RT-1 (Brohan et al., 2022, through Open X-Embodiment), both CC BY 4.0; ABC-130k (XDOF) and MolmoAct2-BimanualYAM (Ai2), "
        "Apache-2.0; the community SO-100/101 sets, each under the licence in the store's own table.", optional=True),
    Set("reasoning-v2-runs", True, "labelling logs and pilots, kept private (raw attempts, error texts)",
        [Part("derived/reason-v2", exclude=["code/*", "gripcheck/*", "*.log", "*.pid"]), Part("derived/reason-v2-more")], "other",
        "open-π1: reasoning v2 runs (private)",
        "Everything of `derived/reason-v2`: every attempt, the pilot runs and their contact sheets.",
        f"{script('reason_v2.py')}.",
        "As `reasoning-v2`; private because the raw attempts keep endpoint error texts.", optional=True),
    Set("sim", True, "renders of simulator assets treated as non-commercial",
        [Part("datasets/sim_rollouts"), Part("datasets/sim_value_holdout")], "other",
        "open-π1: simulator rollouts (private)",
        "Simulator rollouts for the value model (section 7 of docs/data.md).",
        f"Section 7 of [docs/data.md]({DATA_DOC}).",
        "Renders of the ManiSkill Bridge assets, treated as CC BY-NC 4.0, so private.", optional=True),
    Set("bridge-objects", True, "not yet described; private until checked",
        [Part("datasets/bridge_objects")], "other",
        "open-π1: Bridge object data (private)", "Object data for Bridge frames.",
        f"See [docs/data.md]({DATA_DOC}).", "Bridge frames: CC BY 4.0.", optional=True),
]


# ---------- v2 robot stores (stages/06-v2-data) ----------
V2_CODE = f"{GH}/blob/main/stages/06-v2-data"
V2_EXCLUDE = ["meta/plan.json"]        # the packing plan: box paths, rebuilt by pack_v2.py


def v2_store(name: str, licence: str, title: str, what: str, credits: str) -> Set:
    """A packed v2 store (datasets/v2/<name>), public: its source allows redistribution with credit."""
    return Set(f"v2-{name.replace('_', '-')}", False, f"its source's licence ({licence}) allows redistribution with credit",
               [Part(f"datasets/v2/{name}", exclude=V2_EXCLUDE)], licence, f"open-π1: v2 robot store, {title}",
               what + " Frames are 256 × 256 JPEG at quality 90 on the 5 Hz grid (`frames/`), with state and action in "
               "the shared 7 slots, the JPEG offsets and pixel spread (`data/`), the episode table, layout and "
               "normalisation statistics (`meta/`), the per-shard build reports (`reports/`) and, once packed, the wrist "
               "sidecar (`wrist/`: the wrist camera at the same size and quality, one row per data row; [`pack_wrist.py`]"
               f"({V2_CODE}/pack_wrist.py)).",
               f"[`pack_v2.py`]({V2_CODE}/pack_v2.py) with the rules of [`tier1.py`]({V2_CODE}/tier1.py), then "
               f"[`stats_v2.py`]({V2_CODE}/stats_v2.py).", credits, optional=True)


SETS += [
    v2_store("molmoact_household", "apache-2.0", "MolmoAct Household",
             "Ai2's MolmoAct Household set (single Franka arm in homes), every episode, the operator's task first and "
             "Ai2's per-episode annotation as a second phrasing.",
             "MolmoAct Dataset (Ai2; Lee, Duan, Fang et al., 2025, arXiv 2508.07917), CC BY 4.0, read from the Apache-2.0 "
             "copy `allenai/MolmoAct2-MolmoAct-Dataset-Household`. Please cite MolmoAct."),
    v2_store("molmoact_tabletop", "apache-2.0", "MolmoAct Tabletop",
             "Ai2's MolmoAct Tabletop set (single Franka arm), every episode.",
             "MolmoAct Dataset (Ai2; Lee, Duan, Fang et al., 2025, arXiv 2508.07917), CC BY 4.0, read from the Apache-2.0 "
             "copy `allenai/MolmoAct2-MolmoAct-Dataset-Tabletop`. Please cite MolmoAct."),
    v2_store("fmb", "cc-by-4.0", "FMB multi-stage pick and insert",
             "The multi-stage clips of FMB (a Franka picks an object and inserts it into a board); the insert-only "
             "clips are left out.",
             "FMB (Luo, Xu, Liu, Tan, Lin, Wu, Abbeel, Levine, 2024, arXiv 2401.08553), CC BY 4.0, read from the Open "
             "X-Embodiment copy `IPEC-COMMUNITY/fmb_dataset_lerobot`. Please cite FMB."),
    v2_store("hydra", "mit", "Stanford Hydra",
             "Stanford HYDRA's 570 long kitchen episodes (coffee, dishes, toast) on a Franka.",
             "HYDRA (Belkhale, Cui, Sadigh, 2023, arXiv 2306.17237), MIT, read from "
             "`IPEC-COMMUNITY/stanford_hydra_dataset_lerobot`. Please cite HYDRA."),
    v2_store("armnetbench", "apache-2.0", "ArmnetBench wins (SO-101)",
             "The episodes of ArmnetBench v0.1 that human evaluators judged successful: teleoperation and successful "
             "policy rollouts on SO-101 arms.",
             "ArmnetBench v0.1 (armnet.dev, `armnet/armnetbench_v01_lerobot_so101`), Apache-2.0."),
    v2_store("armnetbench_fail", "apache-2.0", "ArmnetBench failures (SO-101, value only)",
             "The ArmnetBench v0.1 policy rollouts that human evaluators judged failed, for the value expert only.",
             "ArmnetBench v0.1 (armnet.dev, `armnet/armnetbench_v01_lerobot_so101`), Apache-2.0."),
    v2_store("roboarena_fail", "mit", "RoboArena failures (DROID platform, value only)",
             "RoboArena policy rollouts that the evaluator scored as failed (binary success 0), for the value expert "
             "only. Only the instruction, binary and partial success, preference, duration and policy name are kept "
             "of the session metadata; evaluator names, locations, timestamps and feedback are dropped.",
             "RoboArena (Atreya, Pertsch et al., 2025, arXiv 2506.18123), snapshot of 17 July 2026 "
             "(`RoboArena/DataDump_07-17-2026`), MIT. Please cite RoboArena."),
    Set("v2-robocolosseum", False, "its source is Apache-2.0",
        [Part("datasets/v2/robocolosseum_franka", exclude=["meta/plan.json"]),
         Part("datasets/v2/robocolosseum_yam", exclude=["meta/plan.json"])], "apache-2.0",
        "open-π1: v2 value stores, RoboColosseum wins and failures in pairs",
        "Real rollouts of open-weight robot policies from RoboColosseum's open track, as pairs of one success and one "
        "failure of the same scene, most from the same start with the same instruction: `robocolosseum_franka` (one "
        "Franka arm on DROID's platform) and `robocolosseum_yam` (two I2RT YAM arms). For training a value "
        "function: half of the episodes are failures, so do not imitate them blindly. " + PAIRED_TABLE +
        " Franka: 7 numbers, the pose in metres and radians and the gripper (1 = open); the action is the measured change of the pose "
        "over 0.2 s. YAM: 14 numbers, the left arm in 0-6 and the right in 7-13, each six joints in degrees and a "
        "gripper in 0 ... 100 (100 = open); the action is the absolute joint target, and `wrist_left/` and `wrist_right/` hold the "
        "two wrist cameras, one image per row and camera.",
        PAIRED_BUILT, "RoboColosseum 25K (Nguyen, Wang et al., 'RoboColosseum: Evaluating Physical Intelligence at Scale "
        "In-The-Wild', arXiv 2611.02497), Apache-2.0, read from `RoboColosseum/RoboColosseum-25K`. Changes: a "
        "selection of trials (none driven by a commercial language model, no failure scored above 0.75), 5 Hz, "
        "resized frames, new units; evaluator ids, notes, sites and times are dropped and scene labels are numbers. "
        "Please cite RoboColosseum.", optional=True),
    Set("v2-roboarena-paired", False, "its source is MIT", [Part("datasets/v2/roboarena_paired", exclude=["meta/plan.json"])], "mit",
        "open-π1: v2 value store, RoboArena wins and failures in pairs",
        "RoboArena policy rollouts on DROID's Franka platform, as pairs of one success and one failure of the same lab "
        "and day, most from the same session: same start, same instruction, another policy. For training a value "
        "function: half of the episodes are failures, so do not imitate them blindly. " + PAIRED_TABLE +
        " 7 numbers: the pose in metres and radians and the gripper (1 = open); the action is the measured change of the pose over 0.2 s. "
        "44 failures whose video shows the task done are left out.",
        PAIRED_BUILT, "RoboArena (Atreya, Pertsch et al., 2025, arXiv 2506.18123), snapshot of 17 July 2026 "
        "(`RoboArena/DataDump_07-17-2026`), MIT. Evaluator names, locations, timestamps and feedback are dropped. Please "
        "cite RoboArena.", optional=True),
    Set("v2-so100-relabels", False, "Ai2's annotations are Apache-2.0; the table holds only episode keys and text",
        [Part("datasets/v2/so100_v1/meta", include=["episodes.parquet", "episodes.orig.parquet", "relabel.json"]),
         Part("datasets/v2/so100_v2/meta", include=["episodes.parquet", "episodes.orig.parquet", "relabel.json"])],
        "apache-2.0", "open-π1: SO-100/101 community episode tables with Ai2's relabels",
        "The episode tables of our packed community SO-100/101 stores after relabelling (`episodes.parquet`), the "
        "tables before it (`episodes.orig.parquet`) and the counts (`relabel.json`). Text and episode keys only; "
        "the frames are not here.",
        f"[`relabel_so100.py`]({V2_CODE}/relabel_so100.py).",
        "Instructions from `allenai/MolmoAct2-SO100_101-Dataset` (Apache-2.0); the episodes come from the community "
        "sets of `HuggingFaceVLA/community_dataset_v1` and `_v2`, each under its own repository's licence "
        "(apache-2.0 for every set we keep).", optional=True),
]


def v2_wrist(name: str, licence: str, title: str, credits: str) -> Set:
    """The wrist sidecar alone of a v2 store whose frames sit elsewhere (wrist/, meta/wrist.json and the
    wrist build reports); the Tier-1 stores above carry their sidecar in their own set."""
    return Set(f"v2-{name.replace('_', '-')}-wrist", False, f"its source's licence ({licence}) allows redistribution with credit",
               [Part(f"datasets/v2/{name}", include=["wrist/*", "meta/wrist.json", "reports/wrist-*"])], licence,
               f"open-π1: v2 wrist sidecar, {title}",
               "The wrist-camera sidecar of our packed store: `wrist/shard-XXXX.tar` (256 × 256 JPEG at quality 90, "
               "the main frames' settings) and `wrist/shard-XXXX.parquet` (episode, row, wrist_offset, wrist_size, "
               "wrist_std; offset -1 where an episode has no wrist frame), one row per row of the store's "
               "`data/shard-XXXX.parquet`, with the coverage summary (`meta/wrist.json`) and build reports.",
               f"[`pack_wrist.py`]({V2_CODE}/pack_wrist.py).", credits, optional=True)


SETS += [
    v2_wrist("taco_play", "cc-by-4.0", "Taco Play (rgb_gripper)",
             "TACO-RL / Taco Play (Rosete-Beas, Mees, Kalweit, Boedecker, Burgard, 2022, arXiv 2210.01911), CC BY 4.0, "
             "read from `IPEC-COMMUNITY/taco_play_lerobot`. Please cite TACO-RL."),
    v2_wrist("so100_v1", "apache-2.0", "SO-100/101 community sets v1",
             "Community SO-100/101 sets of `HuggingFaceVLA/community_dataset_v1`, each under its own repository's "
             "licence (apache-2.0 for every set we keep); the wrist view only for the sets `so100_wrist.csv` lists."),
    v2_wrist("so100_v2", "apache-2.0", "SO-100/101 community sets v2",
             "Community SO-100/101 sets of `HuggingFaceVLA/community_dataset_v2`, each under its own repository's "
             "licence (apache-2.0 for every set we keep); the wrist view only for the sets `so100_wrist.csv` lists."),
    Set("v2-holoassist", False, "HoloAssist's licence (CDLA-Permissive-2.0) allows sharing, with the licence text",
        [Part("datasets/v2/holoassist", exclude=V2_EXCLUDE)], "cdla-permissive-2.0",
        "open-π1: v2 human video, HoloAssist actions",
        "68 hours of people handling objects, filmed from their own head: labelled fine-grained actions cut out of "
        "HoloAssist's recordings (furniture, printers, cameras, coffee machines, computers and more), each clip with a short "
        "instruction. No robot, no action: run v2 trains only its video prediction on it. Frames are 256 × 256 JPEG at quality "
        "90 at 5 Hz (`frames/`, the 16:9 picture squeezed to a square), with their offsets, time (`frame`, the native frame number) and "
        "pixel spread (`data/`; `state` and `action` are zeros), the clip table with the instructions (`meta/episodes.parquet`), "
        "the statistics of the frames' Wan 2.1 latents (`meta/latent_stats.json`) and the build reports (`reports/`). No audio.\n\n"
        "**Changed from the original:** cut to actions, 5 frames a second, resized. The instruction is put together from the "
        "dataset's verb, adjective, noun and hand labels. Actions under 1.2 s or over 60 s, actions that only look, point, touch "
        "or hold, and actions marked \"hand not visible\" are left out; the most repeated verb and noun pairs are capped.",
        f"[`human_segments.py`]({V2_CODE}/human_segments.py), run by [`human_modal.py`]({V2_CODE}/human_modal.py).",
        "HoloAssist (Wang, Kwon, Rad, Pan, Chakraborty, Andrist, Bohus, Feniello, Tekin, Frujeri, Joshi, Pollefeys, 'HoloAssist: "
        "an Egocentric Human Interaction Dataset for Interactive AI Assistants in the Real World', ICCV 2023, "
        "<https://holoassist.github.io>), Microsoft and ETH Zurich, under the [Community Data License Agreement - Permissive, "
        "Version 2.0](https://cdla.dev/permissive-2-0/). The full licence text is in "
        "`datasets/v2/holoassist/meta/LICENSE-CDLA-Permissive-2.0.txt`; keep it with the data when you share it. Please cite "
        "HoloAssist.", optional=True),
    # packed on Modal; so100_modal.py's `card` writes its card, which lists every set with its licence
    Set("v2-so100-v3", False, "every kept set states apache-2.0 at its original repository (read again on 24 December 2026)",
        [Part("datasets/v2/so100_v3", exclude=V2_EXCLUDE)], "apache-2.0",
        "open-π1: v2 robot store, SO-100/101 community sets, aggregation v3",
        "The kept sets of `HuggingFaceVLA/community_dataset_v3`, with Ai2's relabels and the wrist sidecar.",
        f"[`so100_modal.py`]({V2_CODE}/so100_modal.py).", "Each set belongs to its uploader; see the list in the card.",
        optional=True, own_card=False),
]
BY_NAME = {s.name: s for s in SETS}
# Files no set holds, on purpose: model weights (on the Hub at pinned revisions), the group-F raw
# downloads (about 100 GB, more than the private limit allows; on the Hub at pinned revisions), the empty
# simulator asset folder, the raw web image-text downloads (dropped on 21 Dec 2026 to free private
# storage; on the Hub at the pinned revisions in raw/image_text/manifest.json), and download caches.
# SOAR's data has no stated licence: we never redistribute it, raw or packed (stages/06-v2-data/sources.py,
# redistribute=False). This list only keeps `coverage` quiet; what stops an upload is not_ours_to_share().
NOT_BACKED_UP = ["raw/weights/*", "raw/image_text/*", "raw/sim_assets/*", "raw/v2/soar_fail/*", "datasets/v2/soar_fail/*", "raw/v2/soar/*", "datasets/v2/soar/*",  # soar: never redistributed
                 # Human video: ssv2 and egodex may not be passed on, epic_kitchens is non-commercial, and the private Hub quota has no
                 # room for their stores, so they stay on the packing volume and the box. human_modal.py makes them again.
                 "raw/v2/ssv2/*", "datasets/v2/ssv2/*", "datasets/v2/egodex/*",
                 "raw/v2/epic_kitchens/*", "datasets/v2/epic_kitchens/*",
                 # Human-1M: may be passed on with credit, but its stores are larger than the private quota; human1m_modal.py makes them again
                 "raw/v2/human1m/*", "datasets/v2/human1m_real/*", "datasets/v2/human1m_studio/*",
                 # agibot: non-commercial, share alike, and larger than the private quota; bimanual_modal.py makes it again
                 "datasets/v2/agibot/*",
                 # galaxea: non-commercial, share alike, and people's faces are in view; galaxea_modal.py makes it again
                 "datasets/v2/galaxea/*",
                 # habit: some faces in the wrist views are not blurred, so no copy leaves the volume; habit_modal.py makes it again
                 "datasets/v2/habit/*",
                 # Raiden: non-commercial, and people's hands and the lab are in view; raiden_modal.py makes both again
                 "datasets/v2/raiden_teleop/*", "datasets/v2/raiden_paired/*"]


# ---------------------------------------------------------------- helpers

def data_root() -> Path:
    return Path(os.environ.get("OPI_DATA", "~/open-pi-data")).expanduser()


def token() -> str:
    t = os.environ.get("HF_TOKEN")
    if not t and TOKEN_FILE.exists():
        t = TOKEN_FILE.read_text().strip()
    if not t:
        sys.exit("hf_backup: no token (HF_TOKEN or ~/.config/open-pi/hf_token)")
    return t


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def skipped(rel: str) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in SKIP_ALWAYS) or "/.cache/" in f"/{rel}"


def _redact(obj, keys):
    if isinstance(obj, dict):
        return {k: ("removed" if k in keys else _redact(v, keys)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact(v, keys) for v in obj]
    return obj


def public_bytes(s: Set, root: Path, rel: str) -> bytes | None:
    """The bytes the Hub copy holds when they differ from the local file (redacted JSON), else None."""
    if not s.redact or not rel.endswith(".json"):
        return None
    obj = json.loads((root / s.base / rel).read_text())
    red = _redact(obj, set(s.redact))
    if red == obj:
        return None
    return (json.dumps(red, indent=1) + "\n").encode()


def hub_size(s: Set, root: Path, rel: str, size: int) -> int:
    b = public_bytes(s, root, rel)
    return size if b is None else len(b)


def local_files(s: Set, root: Path) -> dict[str, tuple[int, int]]:
    """path under the data root -> (size, mtime_ns)"""
    out = {}
    for part in s.parts:
        base = root / part.path
        if base.is_file():
            st = base.stat()
            out[base.relative_to(root / s.base).as_posix()] = (st.st_size, st.st_mtime_ns)
            continue
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in (".cache", "__pycache__")]
            for fn in filenames:
                p = Path(dirpath) / fn
                rel_part = p.relative_to(base).as_posix()
                rel = p.relative_to(root / s.base).as_posix()
                if skipped(rel):
                    continue
                if part.include is not None and not any(fnmatch.fnmatch(rel_part, g) for g in part.include):
                    continue
                if any(fnmatch.fnmatch(rel_part, g) for g in part.exclude):
                    continue
                st = p.stat()
                out[rel] = (st.st_size, st.st_mtime_ns)
    return out


def not_ours_to_share(s: Set, files) -> list[str]:
    """Of a set's files, those of a source that may not be passed on: under a v2/<source>/ folder (raw or packed, on whatever volume) of
    a source with redistribute=False in stages/06-v2-data/sources.py."""
    v2 = str(REPO_ROOT / "stages" / "06-v2-data")
    if v2 not in sys.path:
        sys.path.append(v2)
    from sources import SOURCES
    never = {n for n, src in SOURCES.items() if not src.redistribute}
    parts = {f: (Path(s.base) / f).parts for f in files}
    return [f for f, p in parts.items() if any(a == "v2" and b in never for a, b in zip(p, p[1:-1]))]


def exists(s: Set, root: Path) -> bool:
    return any((root / p.path).exists() for p in s.parts)


def card(s: Set) -> str:
    vis = "private" if s.private else "public"
    return f"""---
license: {s.licence}
pretty_name: "{s.title}"
tags:
- robotics
- open-pi
---

# {s.title}

Part of the data backup of [open-π1]({GH}), our attempt to build a small version of π1 in the open.
This repository is {vis}: {s.why}.

## What it is

{s.what}

## How we built it

{s.built} The full pipeline, with every check, is in [docs/data.md]({DATA_DOC}).

## Layout and restore

Paths here are the paths under our data root (`$OPI_DATA`). To restore, download into the data root:

```bash
hf download {s.repo} --repo-type dataset --local-dir "$OPI_DATA" --exclude README.md .gitattributes
```

## Licence and credits

{s.credits}
"""


def http_json(url: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token()}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def private_used_bytes() -> tuple[int, list[tuple[str, int]]]:
    rows = []
    for kind in ("datasets", "models", "spaces"):
        items = http_json(f"https://huggingface.co/api/{kind}?author={USER}&limit=1000")
        for it in items:
            rid = it["id"]
            try:
                info = http_json(f"https://huggingface.co/api/{kind}/{urllib.parse.quote(rid, safe='/')}"
                                 "?expand[]=usedStorage&expand[]=private")
            except Exception:
                continue
            if info.get("private"):
                rows.append((f"{kind}/{rid}", int(info.get("usedStorage") or 0)))
    return sum(b for _, b in rows), rows


def remote_files(api, s: Set) -> dict[str, int] | None:
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        out = {}
        for e in api.list_repo_tree(s.repo, repo_type="dataset", recursive=True):
            if hasattr(e, "size") and e.__class__.__name__ == "RepoFile":
                out[e.path] = e.size
        return out
    except RepositoryNotFoundError:
        return None


def load_state(s: Set) -> dict:
    f = STATE_DIR / f"{s.name}.json"
    return json.loads(f.read_text()) if f.exists() else {"files": {}, "card": ""}


def save_state(s: Set, st: dict):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_DIR / f"{s.name}.json.tmp"
    tmp.write_text(json.dumps(st))
    os.replace(tmp, STATE_DIR / f"{s.name}.json")


# ---------------------------------------------------------------- leak scan

def leak_patterns() -> list[tuple[str, int, re.Pattern]]:
    pats = []
    files = [("tools/leak_patterns.txt", REPO_ROOT / "tools" / "leak_patterns.txt")]
    if os.environ.get("OPI_LEAK_PATTERNS"):
        files.append(("the private pattern file", Path(os.environ["OPI_LEAK_PATTERNS"]).expanduser()))
    for label, f in files:
        if not f.exists():
            sys.exit(f"hf_backup: leak pattern file missing: {label}")
        for i, line in enumerate(f.read_text().splitlines(), 1):
            line = line.strip("\r")
            if not line or line.startswith("#"):
                continue
            pats.append((label, i, re.compile(line, re.I)))
    return pats


TEXT_EXT = {".json", ".jsonl", ".csv", ".txt", ".md", ".yaml", ".yml", ".tsv", ".log", ".out"}


def scan_text(text: str, pats) -> list[tuple[str, int]]:
    # Our own Hub links (huggingface.co/[datasets/]<USER>/...) are public by design: mask them first.
    text = re.sub(r"(huggingface\.co/(?:datasets/|models/)?)" + re.escape(USER) + r"/", r"\1HUB_USER/", text)
    return [(label, i) for label, i, p in pats if p.search(text)]


def leak_scan(s: Set, root: Path, files: list[str]) -> list[str]:
    """Return 'path: pattern-file line N' for every hit (never the matched text)."""
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    pats = leak_patterns()
    hits = []
    for rel in files:
        p = root / s.base / rel
        ext = p.suffix.lower()
        found = []
        found += [(lab, i) for lab, i in scan_text(rel, pats)]          # the file name itself
        pb = public_bytes(s, root, rel)
        if pb is not None:
            found += scan_text(pb.decode(errors="replace"), pats)
        elif ext in TEXT_EXT and p.stat().st_size < 512 * 2**20:
            found += scan_text(p.read_text(errors="replace"), pats)
        elif ext == ".parquet" and p.stat().st_size < 1024 * 2**20:
            pf = pq.ParquetFile(p)
            cols = [f.name for f in pf.schema_arrow if _has_strings(f.type)]
            if cols:
                t = pf.read(columns=cols)
                for c in cols:
                    for leaf in _string_leaves(t.column(c)):
                        vals = pc.unique(leaf).to_pylist()
                        found += scan_text("\n".join(v for v in vals if v), pats)
        for lab, i in sorted(set(found)):
            hits.append(f"{rel}: {lab} line {i}")
    return hits


def _string_leaves(arr):
    """Every string array inside a (possibly nested) column."""
    import pyarrow as pa
    import pyarrow.compute as pc
    t = arr.type
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        yield arr
    elif pa.types.is_list(t) or pa.types.is_large_list(t):
        yield from _string_leaves(pc.list_flatten(arr))
    elif pa.types.is_struct(t):
        chunks = arr.chunks if hasattr(arr, "chunks") else [arr]
        for k in range(t.num_fields):
            yield from _string_leaves(pa.chunked_array([ch.field(k) for ch in chunks], type=t.field(k).type))


def _has_strings(t) -> bool:
    import pyarrow as pa
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return True
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        return _has_strings(t.value_type)
    if pa.types.is_struct(t):
        return any(_has_strings(t.field(i).type) for i in range(t.num_fields))
    return False


# ---------------------------------------------------------------- commands

def plan_set(api, s: Set, root: Path, rehash: bool):
    loc = local_files(s, root)
    rem = remote_files(api, s)
    st = load_state(s)
    todo = []
    for rel, (size, mt) in sorted(loc.items()):
        r = None if rem is None else rem.get(rel)
        prev = st["files"].get(rel)
        if rehash or r is None or r != hub_size(s, root, rel, size) or (prev is not None and prev[1] != mt):
            todo.append(rel)
    c = card(s)
    card_todo = s.own_card and (rem is None or "README.md" not in rem or st.get("card") != hashlib.sha1(c.encode()).hexdigest())
    return loc, rem, st, todo, c, card_todo


def cmd_plan(api, sets, root, args):
    for s in sets:
        loc, rem, st, todo, c, card_todo = plan_set(api, s, root, args.rehash)
        nb = sum(loc[r][0] for r in todo)
        say(f"{s.name:18s} {'private' if s.private else 'public ':7s} local {len(loc):7d} files "
            f"{sum(v[0] for v in loc.values())/1e9:8.2f} GB | hub "
            f"{'none' if rem is None else len(rem)} | to send {len(todo)} files {nb/1e9:.2f} GB"
            f"{' + card' if card_todo else ''}")


def published_kind(part: Part, rel: str) -> bool:
    """Does the part's list of files to publish name this one? A part without a list names none. A table of labels counts as
    not named: one that is not in the cleaned export is an old, raw one."""
    names = [x for x in part.include or () if not x.endswith("/reasoning.parquet")]
    return any(fnmatch.fnmatch(rel.removeprefix(part.path.rstrip("/") + "/"), x) for x in names)


def early_ends(root: Path, files) -> list[str]:
    """The reasoning tables that are not cleaned: with raw columns, or with a text that says too early that the task is over.
    The shards of the Bridge export (data/*.parquet) count as one table: a chain can go over a shard's edge."""
    import pyarrow.parquet as pq
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from reason_more import RAW_COLUMNS, clean_rows
    tables = {f: [root / f] for f in files if f.endswith("/reasoning.parquet")}
    if any(f.startswith("data/") for f in files):
        tables["data"] = sorted((root / "data").glob("*.parquet"))
    out = []
    for f, parts in tables.items():
        rows = [r for p in parts for r in pq.read_table(p).to_pylist()]
        if any(set(RAW_COLUMNS) & set(pq.read_schema(p).names) for p in parts) or clean_rows(rows) != rows:
            out.append(f)
    return out


def cmd_sync(api, sets, root, args):
    from huggingface_hub import create_repo
    results = {}
    used, _ = private_used_bytes()
    limit = int(args.private_limit_gb * 1e9)
    say(f"private storage in use: {used/1e9:.2f} GB of {limit/1e9:.0f} GB")
    for s in sets:
        try:
            loc, rem, st, todo, c, card_todo = plan_set(api, s, root, args.rehash)
            if not loc:
                results[s.name] = "no local files yet; nothing to do"
                continue
            if never := not_ours_to_share(s, loc):
                results[s.name] = f"STOPPED: {len(never)} files of a source that may not be passed on (redistribute=False), e.g. {never[0]}"
                say(results[s.name])
                continue
            nb = sum(loc[r][0] for r in todo)
            say(f"== {s.name} -> {s.repo} ({'private' if s.private else 'public'}): "
                f"{len(todo)} of {len(loc)} files, {nb/1e9:.2f} GB to send")
            if not todo and not card_todo:
                results[s.name] = "in sync"
                continue
            if s.private and used + nb > limit:
                results[s.name] = f"SKIPPED: private limit ({used/1e9:.1f} + {nb/1e9:.1f} GB > {limit/1e9:.0f} GB)"
                say(results[s.name])
                continue
            if s.name in ("reasoning-v2", "reasoning-public") and (early := early_ends(root / s.base, todo)):
                results[s.name] = f"STOPPED: raw labels, publish the output of reason_more.py export or reason_public.py: {', '.join(early)[:300]}"
                say(results[s.name])
                continue
            if not s.private and not s.raw and todo:
                hits = leak_scan(s, root, todo)
                if hits:
                    results[s.name] = f"STOPPED: leak scan matched {len(hits)} time(s)"
                    for h in hits[:50]:
                        say("  leak:", h)
                    continue
                say(f"leak scan clean ({len(todo)} files)")
            create_repo(s.repo, repo_type="dataset", private=s.private, exist_ok=True, token=token())
            info = api.repo_info(s.repo, repo_type="dataset")
            if s.private and not info.private:
                results[s.name] = "STOPPED: the repository is public but the set is private"
                say(results[s.name])
                continue
            if not s.private and info.private:
                say("note: the repository is private; the set could be public")
            stage = STAGE_DIR / s.name
            if stage.exists():
                shutil.rmtree(stage)
            stage.mkdir(parents=True)
            for rel in todo:
                (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                pb = public_bytes(s, root, rel)
                if pb is None:
                    os.symlink(root / s.base / rel, stage / rel)
                else:
                    (stage / rel).write_bytes(pb)
            if s.own_card:
                (stage / "README.md").write_text(c)
            t0 = time.time()
            api.upload_folder(repo_id=s.repo, repo_type="dataset", folder_path=stage,
                              commit_message=f"Sync {len(todo)} files")
            dt = time.time() - t0
            say(f"uploaded {nb/1e9:.2f} GB in {dt/60:.1f} min ({nb/max(dt,1)/1e6:.0f} MB/s)")
            for rel in loc:
                st["files"][rel] = list(loc[rel])
            st["card"] = hashlib.sha1(c.encode()).hexdigest()
            save_state(s, st)
            shutil.rmtree(stage, ignore_errors=True)
            if s.private:
                used += nb
            results[s.name] = verify_set(api, s, root)["status"]
        except Exception as e:  # keep going with the other sets
            results[s.name] = f"ERROR: {type(e).__name__}: {str(e)[:300]}"
            say(results[s.name])
    say("== summary")
    for k, v in results.items():
        say(f"{k:18s} {v}")
    return results


def verify_set(api, s: Set, root: Path) -> dict:
    loc = local_files(s, root)
    rem = remote_files(api, s) or {}
    # A set whose README is one of its own files (own_card False) counts it like any other file.
    rem = {k: v for k, v in rem.items() if k != ".gitattributes" and (k != "README.md" or not s.own_card)}
    missing = sorted(set(loc) - set(rem))
    extra = sorted(set(rem) - set(loc))
    wrong = sorted(r for r in set(loc) & set(rem) if hub_size(s, root, r, loc[r][0]) != rem[r])
    lb, rb = sum(v[0] for v in loc.values()), sum(rem.values())
    ok = not missing and not wrong
    rep = dict(set=s.name, repo=s.repo, private=s.private, local_files=len(loc), hub_files=len(rem),
               local_bytes=lb, hub_bytes=rb, missing=len(missing), size_mismatch=len(wrong),
               only_on_hub=len(extra), missing_examples=missing[:5], mismatch_examples=wrong[:5],
               status="OK" if ok else "INCOMPLETE")
    say(f"verify {s.name}: local {len(loc)} files {lb/1e9:.3f} GB, hub {len(rem)} files {rb/1e9:.3f} GB, "
        f"missing {len(missing)}, size mismatch {len(wrong)}, only on hub {len(extra)} -> {rep['status']}")
    return rep


def cmd_verify(api, sets, root, args):
    reps = [verify_set(api, s, root) for s in sets]
    if args.report:
        Path(args.report).write_text(json.dumps(reps, indent=1))
    return reps


def cmd_coverage(api, sets, root, args):
    held = set()
    for s in SETS:
        held |= {(Path(s.base) / k).as_posix() for k in local_files(s, root)}
    loose = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in (".cache", "__pycache__")]
        for fn in filenames:
            rel = (Path(dirpath) / fn).relative_to(root).as_posix()
            if rel in held or skipped(rel) or any(fnmatch.fnmatch(rel, p) for p in NOT_BACKED_UP):
                continue
            loose.append(rel)
    say(f"{len(loose)} files under the data root belong to no set and are not on the skip list")
    for r in loose[:100]:
        print("  ", r)


def cmd_quota(api, sets, root, args):
    used, rows = private_used_bytes()
    for r, b in rows:
        say(f"{r:60s} {b/1e9:8.2f} GB")
    say(f"private storage in use: {used/1e9:.2f} GB (free accounts: 100 GB)")
    need = sum(sum(v[0] for v in local_files(s, root).values()) for s in SETS if s.private)
    say(f"private sets on this disk: {need/1e9:.2f} GB")


def cmd_restore(api, sets, root, args):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError
    for s in sets:
        try:
            api.repo_info(s.repo, repo_type="dataset")
        except RepositoryNotFoundError:
            say(f"skip {s.repo}: not on the Hub (or no access)")
            continue
        say(f"restore {s.repo} -> {root}")
        snapshot_download(s.repo, repo_type="dataset", local_dir=root / s.base, token=token(),
                          ignore_patterns=["README.md", ".gitattributes"], max_workers=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "sync", "verify", "coverage", "quota", "restore"])
    ap.add_argument("--sets", default="", help="comma-separated set names (default: every set that exists)")
    ap.add_argument("--rehash", action="store_true", help="send every file; the Hub deduplicates")
    ap.add_argument("--private-limit-gb", type=float, default=float(os.environ.get("OPI_HF_PRIVATE_GB", 100)) * 0.97)
    ap.add_argument("--report", default=None, help="verify: write the JSON report here")
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    root = data_root()
    if args.sets:
        unknown = [n for n in args.sets.split(",") if n not in BY_NAME]
        if unknown:
            sys.exit(f"hf_backup: unknown set(s) {unknown}; known: {list(BY_NAME)}")
        sets = [BY_NAME[n] for n in args.sets.split(",")]
    elif args.command == "restore":
        sets = SETS
    else:
        sets = [s for s in SETS if exists(s, root)]
    {"plan": cmd_plan, "sync": cmd_sync, "verify": cmd_verify, "coverage": cmd_coverage,
     "quota": cmd_quota, "restore": cmd_restore}[args.command](api, sets, root, args)


if __name__ == "__main__":
    main()
