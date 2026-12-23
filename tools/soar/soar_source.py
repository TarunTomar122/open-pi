"""The v2 source `soar`: SOAR's successes and failures in pairs, for the value expert only.

Branch v2 knows only `soar_fail` (the failures alone, from the RLDS release). This adds `soar`, which holds both
outcomes, balanced within each robot and scene. register() puts it into the tables of stages/06-v2-data/sources.py
at run time, so the packer and the tests need no edit of the branch.

Training needs soar_v2.patch on the v2 branch (it applies to v2-wrist, alone or merged with v2-tier1). It adds the
same entry, and it makes the store's value_only mark count: without it, v2's default --fail-policy low_q would
still train the action head on value-only episodes, at a low quality level.
"""
from __future__ import annotations

ZIP_URL = "https://rail.eecs.berkeley.edu/datasets/soar_release/soar-dataset-numpy.zip"
ZIP_BYTES = 27_181_294_108
ZIP_DATE = "2025-10-10"
LICENCE = "no public data licence (code MIT); used with approval, 23 Dec 2026; never redistributed"
ATTRIBUTION = ("SOAR: Zhou, Atreya, Lee, Walke, Mees, Levine, 'Autonomous Improvement of Instruction Following Skills "
               "via Foundation Models', CoRL 2024, arXiv 2407.20635; data from rail-berkeley/soar. For the value "
               "expert only. Do not redistribute the raw or packed data.")


def register():
    """Add `soar` to sources.SOURCES and the tag tables (a no-op when the branch already has it)."""
    import sources as S
    if "soar" not in S.SOURCES:
        S.SOURCES["soar"] = S.Source(
            "soar", "soar_numpy", ZIP_URL, f"soar-dataset-numpy.zip {ZIP_DATE}", LICENCE, "widowx_bridge", "image_0",
            5, 1, 8, "delta_eef", ZIP_BYTES / 1e9, role="value", family="soar", stats_from="bridge_v1",
            redistribute=False, attribution=ATTRIBUTION)
    S.TAGS.setdefault("soar", "widowx")
    if hasattr(S, "SPLIT_TAGS"):
        S.SPLIT_TAGS.setdefault("soar", "widowx")
    return S.SOURCES["soar"]


def match_group(robot_dir: str, scene: str) -> str:
    """The robot and scene an episode is compared within: every group holds as many successes as failures."""
    return f"soar/{robot_dir}/{scene}"
