"""Load-time options of the v2 loader (v2_frames.py): fixes that change what the packed stores serve
without packing them again. Each one is off by default, so a run without the variables reads the
stores exactly as before. Only the standard library here.

  OPI_V2_SO100_CALIB=<json>     so100_calib.py's verdicts: community sets marked "flip" have their
                                shoulder_lift (slot 1) turned over after scaling, in state and action,
                                and every episode of a set marked "unsure" left out
  OPI_V2_SO100_UNSURE=keep      with OPI_V2_SO100_CALIB, keep the unsure sets (default drop)
  OPI_V2_FILTER=<folder>        filter_v2.py's lists: episodes marked keep=no are left out
  OPI_V2_FILTER_IGNORE=a,b      drop reasons that do not drop (e.g. "label_template")
  OPI_V2_TRIM=1                 also cut the idle starts and ends filter_v2.py computed
  OPI_V2_TAGS=split             one robot tag per source and rate instead of one per robot
  OPI_V2_FAST_STEPS=valid       FAST codes cover only the source's own horizon (Fractal: 5 steps);
                                needs OPI_V2_TAGS=split and a tokenizer refit with the same setting
  OPI_V2_SO100_RELATIVE=1       SO-100 arm targets as target minus the current state (the gripper
                                stays absolute), scaled with statistics computed at load time
  OPI_V2_STATE_DROPOUT=p        in training draws, the state is zeroed (and its mask cleared) with
                                probability p; "so100_v1=0.2,so100_v2=0.2" sets it per source
  OPI_V2_IDLE=1                 behaviour-cloning sources: leave out samples whose chunk is near still
                                and whose gripper does not change (a number scales the arm thresholds)
  OPI_V2_VIDEO_SECONDS=0.8,1.6  the video targets' offsets in seconds (default 1, 2: frames t + 5
                                and t + 10 at 5 Hz, as the Bridge latent cache has them)
  OPI_V2_VIDEO_PAST_END=drop    a sample whose video target falls past the episode's end gets
                                has_video False (Bridge, and every source with train.py --video-all
                                1); the default keeps the clamped copy, weighted 0 by video_valid
  OPI_V2_FUTURE_IMAGES=1        samples also carry the future frames themselves (future_images);
                                train.py --video-all 1 gets them as video_frames without it
  OPI_V2_SO100_SETS=ivy         the per-set text check of the community sets (so100_ivy_sets.csv, or
                                another such file by its path; so100_sets.py): sets whose text does not
                                fit the video are left out, loose ones get half the draws, and a set
                                whose default text ("grasp a lego block ...") fits is no longer dropped
                                for it. Without it the loader warns on so100_v1 and _v2
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "on", "yes", "true")


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(",") if x.strip())


def per_source(text: str | None) -> dict[str, float]:
    """"0.15" -> {"*": 0.15}; "so100_v1=0.2,so100_v2=0.1" -> {"so100_v1": 0.2, "so100_v2": 0.1}."""
    if not text or not text.strip():
        return {}
    if "=" not in text:
        return {"*": float(text)}
    out = {}
    for part in text.split(","):
        k, _, v = part.partition("=")
        out[k.strip()] = float(v)
    return out


@dataclass
class LoadOptions:
    calib: str = ""                       # so100_calib.py verdict file
    so100_unsure: str = "drop"            # with calib: drop | keep the sets marked unsure
    filter_dir: str = ""                  # filter_v2.py output folder
    filter_ignore: frozenset = frozenset()
    trim: bool = False
    tags: str = "shared"                  # shared | split
    fast_steps: str = "chunk"             # chunk | valid
    so100_relative: bool = False
    state_dropout: dict = field(default_factory=dict)
    idle: float = 0.0                     # 0 = off, else a scale on the stillness thresholds
    video_seconds: tuple = (1.0, 2.0)
    video_past_end: str = "keep"          # keep | drop
    future_images: bool = False
    so100_sets: str = ""                  # so100_sets.py rules: "ivy" (the file in this folder) or a path

    @classmethod
    def from_env(cls) -> "LoadOptions":
        e = os.environ.get
        tags = (e("OPI_V2_TAGS") or "shared").strip().lower()
        steps = (e("OPI_V2_FAST_STEPS") or "chunk").strip().lower()
        past_end = (e("OPI_V2_VIDEO_PAST_END") or "keep").strip().lower()
        if tags not in ("shared", "split"):
            raise ValueError(f"OPI_V2_TAGS={tags!r}: use shared or split")
        if steps not in ("chunk", "valid"):
            raise ValueError(f"OPI_V2_FAST_STEPS={steps!r}: use chunk or valid")
        if past_end not in ("keep", "drop"):
            raise ValueError(f"OPI_V2_VIDEO_PAST_END={past_end!r}: use keep or drop")
        unsure = (e("OPI_V2_SO100_UNSURE") or "").strip().lower()
        if unsure and unsure not in ("drop", "keep"):
            raise ValueError(f"OPI_V2_SO100_UNSURE={unsure!r}: use drop or keep")
        if unsure and not (e("OPI_V2_SO100_CALIB") or "").strip():
            raise ValueError("OPI_V2_SO100_UNSURE needs OPI_V2_SO100_CALIB (so100_calib.py's verdict file)")
        idle = (e("OPI_V2_IDLE") or "").strip().lower()
        idle_v = 0.0 if idle in ("", "0", "off", "no") else (1.0 if idle in ("on", "yes", "true") else float(idle))
        return cls(calib=(e("OPI_V2_SO100_CALIB") or "").strip(), so100_unsure=unsure or "drop", filter_dir=(e("OPI_V2_FILTER") or "").strip(),
                   filter_ignore=frozenset(x.strip() for x in (e("OPI_V2_FILTER_IGNORE") or "").split(",") if x.strip()),
                   trim=_on("OPI_V2_TRIM"), tags=tags, fast_steps=steps, so100_relative=_on("OPI_V2_SO100_RELATIVE"),
                   state_dropout=per_source(e("OPI_V2_STATE_DROPOUT")), idle=idle_v,
                   video_seconds=_floats(e("OPI_V2_VIDEO_SECONDS") or "1,2"), video_past_end=past_end,
                   future_images=_on("OPI_V2_FUTURE_IMAGES"), so100_sets=(e("OPI_V2_SO100_SETS") or "").strip())

    def dropout_for(self, source: str) -> float:
        return float(self.state_dropout.get(source, self.state_dropout.get("*", 0.0)))

    def describe(self) -> str:
        """The options that differ from the defaults, for the loader's log line ("" if none)."""
        d = LoadOptions()
        parts = [f"{k}={getattr(self, k)!r}" for k in self.__dataclass_fields__
                 if getattr(self, k) != getattr(d, k) or (k == "so100_unsure" and self.calib)]
        return ", ".join(parts)
