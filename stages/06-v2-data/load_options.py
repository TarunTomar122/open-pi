"""Load-time options of the v2 loader (v2_frames.py): fixes that change what the packed stores serve
without packing them again. Only the standard library here.

The quality filters are ON by default (24 Dec): the filter lists, the idle trims, the idle chunks, the
SO-100 calibration check and the SO-100 per-set text check. Their files are looked for under the data
root (derived/v2-quality, DEFAULT_FILTER and DEFAULT_CALIB below); "off" turns one off. A run with one of
them off, or without its file, is refused by train.py (quality_problems); for research only,
OPI_V2_RESEARCH_UNFILTERED=1 lets it through with a loud warning. The other options are off by default.
LoadOptions() itself, without from_env, has everything off.

  OPI_V2_SO100_CALIB=<json>     (default on) so100_calib.py's verdicts: community sets marked "flip" have their
                                shoulder_lift (slot 1; on a few sets elbow_flex, slot 2, too) turned over after
                                scaling, in state and action, and every episode of a set marked "unsure" or "bad"
                                left out
  OPI_V2_SO100_UNSURE=keep      with OPI_V2_SO100_CALIB, keep the unsure sets (default drop); bad ones always leave
  OPI_V2_FILTER=<folder>        (default on) filter_v2.py's lists: episodes marked keep=no are left out
  OPI_V2_FILTER_IGNORE=a,b      drop reasons that do not drop (e.g. "label_template")
  OPI_V2_TRIM=1                 (default on) also cut the idle starts and ends filter_v2.py computed
  OPI_V2_TAGS=split             one robot tag per source and rate instead of one per robot
  OPI_V2_FAST_STEPS=valid       FAST codes cover only the source's own horizon (Fractal: 5 steps);
                                needs OPI_V2_TAGS=split and a tokenizer refit with the same setting
  OPI_V2_ACTION_SCALE=symmetric (default symmetric) how the arm slots that are a movement are scaled: the deltas of the
                                end-effector sources (Bridge too) and the relative targets of the two-arm sets and
                                hands. symmetric: -m ... m to -1 ... 1, m the larger of |p01| and |p99|, so "do not
                                move" is 0 on every source; range: p01 ... p99, as before 26 December, where it is up
                                to 0.49. Grippers, states and absolute targets are not touched. Saved in the
                                checkpoint; needs a tokenizer fitted with it. v1 never reads it
  OPI_V2_SO100_RELATIVE=1       (default on) the arm targets of the SO-100 family (so100_v1, _v2, _v3, ArmnetBench) are the
                                target minus the state of the chunk's first row; the gripper stays absolute. 0: absolute
                                targets, p01 ... p99 of each set, as before 26 December. Left out with
                                OPI_V2_ACTION_SCALE=range (which asks for the run before that day); 1 with range is refused
  OPI_V2_SO100_SCALE=a,b,c,d,e  how those relative targets are scaled: the degrees of shoulder_pan, shoulder_lift, elbow_flex,
                                wrist_flex and wrist_roll that count as 1 on every set. Default SO100_SCALE below, so
                                a new arm needs no statistics of its own. Sets in -100 ... 100 of the joint's range are
                                turned into degrees for it (v2_frames.SO100_DEGREES). symmetric: each set's own -m ... m
                                instead, from the episodes the run trains on. range (each set's p01 ... p99) is refused: "do
                                not move" was not 0, and it did worse on people the run had not seen. Both variables are
                                saved in the checkpoint and in the FAST tokenizer's record: a change needs a refit
  OPI_V2_HIDE_STITCHED_WRISTS=1 (default off; train.py --hide-stitched-wrists is the same) a row of a two-arm store whose two wrist
                                views are still in one old stitched picture has no wrist view at all, instead of its two halves
                                stretched to twice their width. Rows with a true pair keep both views, and train.py's check
                                (v2_frames.check_stitched) has nothing left to refuse
  OPI_V2_STATE_DROPOUT=p        in training draws, the state is zeroed (and its mask cleared) with
                                probability p; "so100_v1=0.2,so100_v2=0.2" sets it per source
  OPI_V2_IDLE=1                 (default on) every robot source, wins and failures alike: leave out samples whose chunk is near still
                                and whose gripper does not change (a number scales the arm thresholds)
  OPI_V2_VIDEO_SECONDS=1,2      the video targets' offsets in seconds (default 0.8, 1.6: frames t + 4
                                and t + 8 at 5 Hz, both inside the 8-step action chunk; 1, 2 was the
                                default before 24 Dec and is what the v1 Bridge latent cache holds)
  OPI_V2_VIDEO_PAST_END=drop    a sample whose video target falls past the episode's end gets
                                has_video False (Bridge, and every source with train.py --video-all
                                1); the default keeps the clamped copy, weighted 0 by video_valid
  OPI_V2_FUTURE_IMAGES=1        samples also carry the future frames themselves (future_images);
                                train.py --video-all 1 gets them as video_frames without it
  OPI_V2_SO100_SETS=ivy         (default on) the per-set text check of the community sets (so100_ivy_sets.csv, or
                                another such file by its path; so100_sets.py): sets whose text does not
                                fit the video are left out, loose ones get half the draws, and a set
                                whose default text ("grasp a lego block ...") fits is no longer dropped
                                for it. Without it the loader warns on so100_v1 and _v2
  OPI_V2_RESEARCH_UNFILTERED=1  research only: train.py starts although a quality filter is off or missing
  OPI_V2_UNLABELLED=<0 ... 1>   the share of the rows drawn from episodes the store marks has_subtasks =
                                false (yam_abc: nobody marked their mistakes); 0 leaves them out, the
                                default 1 uses them all
  OPI_V2_AGIBOT_STATIC_WEIGHT=x (default 1, off; 0.05 ... 1) how often a row of an AgiBot episode in which one arm is not used
                                (V2Frames.arm_parts; 63.8% of them in the real store) is drawn, against a row of an episode that
                                uses both. The ones with both arms have 41.3% of its draws at 1, 58.5% at 0.5 and 73.8% at 0.25.
                                Unset for the launch and never tested in training; under 0.5 the loader warns
  OPI_V2_TASK_TEMP=t            (default 1, off; 0 ... 1) a task's share of its source's draws goes with its rows to the
                                power t instead of 1 (0.7: common tasks less, rare ones more). A task is the episode's
                                top-level instruction. One number is for v2_frames.TASK_SOURCES; "fractal=0.7,bc_z=0.5"
                                names the sources. No episode leaves
  OPI_V2_TASK_MAX_RATIO=r       (default 3) with OPI_V2_TASK_TEMP: no row is drawn more than r times as often as its
                                source's average row
  OPI_V2_ROW_PASSES=n           (default 10; 0: no limit) with either of the two: neither takes an episode's rows above n
                                expected plain draws each over the launch run (v2_frames.REASON_RUN, both phases). An average,
                                not a count per row: chance and TD partners put single rows above it. train.py prints the passes for
                                its own --steps, warns above the limit and refuses a --turn-boost that goes past it.
                                All four: the training split only, and the shares of the sources stay as they are
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

AUTO = "auto"                                         # the default place under the data root (resolved())
DEFAULT_FILTER = "derived/v2-quality/filter"          # filter_v2.py --out
DEFAULT_CALIB = "derived/v2-quality/so100_calib.json"  # so100_calib.py --out
UNFILTERED = "OPI_V2_RESEARCH_UNFILTERED"
# Degrees that count as 1 in the relative targets of every SO-100/101 arm: the larger of |p01| and |p99| of target minus state
# over the three community stores, as the run draws them (so100_scale.py; 26 December 2026, so100_calib.json 054e79ab).
# One such scale, measured on the calibration file before that (56.9,96.9,92.2,62.5,62.5), beat absolute targets on each
# set's own p01 ... p99 in a paired test, on people the run had and had not seen. A change needs a FAST refit, and no run
# resumes across it.
SO100_SCALE = "58,98.2,94.1,67.9,61.5"
OFF = ("off", "0", "no", "none", "false")


def _on(name: str, default: bool = False) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return v in ("1", "on", "yes", "true") if v else default


def _path(name: str, default: str) -> str:
    """A file or folder option: unset, its default; "off", none."""
    v = (os.environ.get(name) or "").strip()
    return default if not v else "" if v.lower() in OFF else v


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


def action_scale(text: str | None) -> str:
    v = (text or "").strip().lower() or "symmetric"
    if v not in ("symmetric", "range"):
        raise ValueError(f"OPI_V2_ACTION_SCALE={text!r}: use symmetric or range")
    return v


def so100_scale(text: str | None) -> str:
    v = (text or "").strip().lower() or SO100_SCALE
    if v == "range":
        raise ValueError(NO_RANGE)
    if v != "symmetric":
        try:
            d = _floats(v)
        except ValueError:
            d = ()
        if len(d) != 5 or not all(0 < x < 1000 for x in d):
            raise ValueError(f"OPI_V2_SO100_SCALE={text!r}: use symmetric, or five positive numbers (degrees)")
        v = ",".join(f"{x:g}" for x in d)             # one way to write a number: the records compare the text
    return v


NO_RANGE = ("relative SO-100 targets are not scaled by p01 ... p99 (range): \"do not move\" would not be 0. Use "
            "OPI_V2_ACTION_SCALE=symmetric, and leave OPI_V2_SO100_SCALE unset (one scale in degrees)")


@dataclass
class LoadOptions:
    calib: str = ""                       # so100_calib.py verdict file
    so100_unsure: str = "drop"            # with calib: drop | keep the sets marked unsure
    filter_dir: str = ""                  # filter_v2.py output folder
    filter_ignore: frozenset = frozenset()
    trim: bool = False
    tags: str = "shared"                  # shared | split
    fast_steps: str = "chunk"             # chunk | valid
    action_scale: str = "range"           # range | symmetric: the arm slots that are a movement
    so100_relative: bool = False
    so100_scale: str = "symmetric"        # with so100_relative: five degrees (from_env: SO100_SCALE) | symmetric, each set's own
    state_dropout: dict = field(default_factory=dict)
    idle: float = 0.0                     # 0 = off, else a scale on the stillness thresholds
    video_seconds: tuple = (1.0, 2.0)
    video_past_end: str = "keep"          # keep | drop
    future_images: bool = False
    so100_sets: str = ""                  # so100_sets.py rules: "ivy" (the file in this folder) or a path
    unlabelled: float = 1.0               # share of rows drawn of episodes without subtask labels (has_subtasks)
    agibot_static_weight: float = 1.0     # draws of an AgiBot episode with one arm barely moving, against one with both
    task_temp: dict = field(default_factory=dict)     # {source or "*": power of a task's rows}; {} = every row alike
    task_max_ratio: float = 3.0           # with task_temp: the most a row is drawn, against its source's average
    row_passes: float = 10.0              # what those two may take a row to over the launch run; 0 = no limit
    hide_stitched_wrists: bool = False    # no wrist view from an old picture of both wrists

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
        unlabelled = float(e("OPI_V2_UNLABELLED") or 1)
        if not 0 <= unlabelled <= 1:
            raise ValueError(f"OPI_V2_UNLABELLED={unlabelled}: use a number from 0 to 1")
        static = float(e("OPI_V2_AGIBOT_STATIC_WEIGHT") or 1)
        if not 0.05 <= static <= 1:
            raise ValueError(f"OPI_V2_AGIBOT_STATIC_WEIGHT={static}: use a number from 0.05 to 1")
        temp = per_source(e("OPI_V2_TASK_TEMP"))
        if not all(0 <= t <= 1 for t in temp.values()):
            raise ValueError(f"OPI_V2_TASK_TEMP={e('OPI_V2_TASK_TEMP')!r}: use numbers from 0 to 1")
        ratio, passes = float(e("OPI_V2_TASK_MAX_RATIO") or 3), float(e("OPI_V2_ROW_PASSES") or 10)
        if not ratio >= 1:
            raise ValueError(f"OPI_V2_TASK_MAX_RATIO={ratio}: use a number of at least 1")
        if not passes >= 0:
            raise ValueError(f"OPI_V2_ROW_PASSES={passes}: use a positive number, or 0 for no limit")
        unsure = (e("OPI_V2_SO100_UNSURE") or "").strip().lower()
        if unsure and unsure not in ("drop", "keep"):
            raise ValueError(f"OPI_V2_SO100_UNSURE={unsure!r}: use drop or keep")
        calib = _path("OPI_V2_SO100_CALIB", AUTO)
        if unsure and not calib:
            raise ValueError("OPI_V2_SO100_UNSURE needs OPI_V2_SO100_CALIB (so100_calib.py's verdict file)")
        arm = action_scale(e("OPI_V2_ACTION_SCALE"))
        relative = _on("OPI_V2_SO100_RELATIVE", arm == "symmetric")
        scale = so100_scale(e("OPI_V2_SO100_SCALE"))
        if (e("OPI_V2_SO100_SCALE") or "").strip() and not relative:
            raise ValueError("OPI_V2_SO100_SCALE is the scale of relative targets: it needs OPI_V2_SO100_RELATIVE=1")
        if relative and arm == "range":
            raise ValueError(NO_RANGE)
        idle = (e("OPI_V2_IDLE") or "on").strip().lower()
        idle_v = 0.0 if idle in OFF else (1.0 if idle in ("on", "yes", "true") else float(idle))
        return cls(calib=calib, so100_unsure=unsure or "drop", filter_dir=_path("OPI_V2_FILTER", AUTO),
                   filter_ignore=frozenset(x.strip() for x in (e("OPI_V2_FILTER_IGNORE") or "").split(",") if x.strip()),
                   trim=_on("OPI_V2_TRIM", True), tags=tags, fast_steps=steps, action_scale=arm, so100_relative=relative, so100_scale=scale,
                   state_dropout=per_source(e("OPI_V2_STATE_DROPOUT")), idle=idle_v,
                   video_seconds=_floats(e("OPI_V2_VIDEO_SECONDS") or "0.8,1.6"), video_past_end=past_end,
                   future_images=_on("OPI_V2_FUTURE_IMAGES"), so100_sets=_path("OPI_V2_SO100_SETS", "ivy"),
                   unlabelled=unlabelled, agibot_static_weight=static, task_temp=temp, task_max_ratio=ratio, row_passes=passes,
                   hide_stitched_wrists=_on("OPI_V2_HIDE_STITCHED_WRISTS"))

    def draw_options(self) -> dict[str, str]:
        """The options behind the draw weights as variables, for the checkpoint (V2Mix.contents)."""
        temp = ",".join(f"{v:g}" if k == "*" else f"{k}={v:g}" for k, v in self.task_temp.items())
        return dict(OPI_V2_AGIBOT_STATIC_WEIGHT=f"{self.agibot_static_weight:g}", OPI_V2_TASK_TEMP=temp or "1",
                    OPI_V2_TASK_MAX_RATIO=f"{self.task_max_ratio:g}", OPI_V2_ROW_PASSES=f"{self.row_passes:g}")

    def resolved(self, store_root) -> "LoadOptions":
        """The same options with "auto" paths replaced by the default places under the data root of
        store_root (<data root>/datasets/v2). A file that is not there stays named: the loader warns and
        reads the store without it, and quality_problems() reports it."""
        if AUTO not in (self.filter_dir, self.calib):
            return self
        base = Path(store_root).parent.parent
        return replace(self, filter_dir=str(base / DEFAULT_FILTER) if self.filter_dir == AUTO else self.filter_dir,
                       calib=str(base / DEFAULT_CALIB) if self.calib == AUTO else self.calib)

    def switched_off(self) -> list[str]:
        """The quality filters these options turn off or weaken, one line each ([] for a full run)."""
        from sources import label_mode
        out = [f"{name} is off ({what})" for on, name, what in (
            (self.filter_dir, "OPI_V2_FILTER", "filter_v2.py's lists of broken episodes"),
            (self.trim, "OPI_V2_TRIM", "idle starts and ends"),
            (self.idle > 0, "OPI_V2_IDLE", "near-still chunks"),
            (self.calib, "OPI_V2_SO100_CALIB", "the SO-100 calibration check"),
            (self.so100_sets, "OPI_V2_SO100_SETS", "the SO-100 per-set text check"),
            (label_mode() != "off", "OPI_V2_LABELS", "unusable SO-100 instructions")) if not on]
        if self.filter_ignore:
            out.append(f"OPI_V2_FILTER_IGNORE keeps episodes dropped for {', '.join(sorted(self.filter_ignore))}")
        if self.calib and self.so100_unsure == "keep":
            out.append("OPI_V2_SO100_UNSURE=keep keeps the sets the calibration check could not judge")
        return out

    def dropout_for(self, source: str) -> float:
        return float(self.state_dropout.get(source, self.state_dropout.get("*", 0.0)))

    def record(self) -> dict:
        """The options as plain values, for a resume (train.settle_mix). A file or folder counts as on or off alone, so a copy on
        another disk is the same run; what it does to the rows is in the mix's own hash. hide_stitched_wrists stands there only
        when it is on, so a checkpoint from before it goes on as it is."""
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "hide_stitched_wrists" or self.hide_stitched_wrists}
        return dict(out, **{k: bool(out[k]) for k in ("calib", "filter_dir", "so100_sets")}, filter_ignore=sorted(self.filter_ignore),
                    video_seconds=[float(x) for x in self.video_seconds], state_dropout=dict(sorted(self.state_dropout.items())))

    def describe(self) -> str:
        """The options that differ from the defaults, for the loader's log line ("" if none)."""
        d = LoadOptions()
        parts = [f"{k}={getattr(self, k)!r}" for k in self.__dataclass_fields__
                 if getattr(self, k) != getattr(d, k) or (k == "so100_unsure" and self.calib)]
        return ", ".join(parts)


def check_quality(problems, env=None) -> str:
    """For train.py at start: "" when problems is empty; else SystemExit with every problem, or, with
    OPI_V2_RESEARCH_UNFILTERED=1, the warning to print."""
    problems = list(dict.fromkeys(problems))
    if not problems:
        return ""
    text = "\n".join(f"  - {p}" for p in problems)
    if (os.environ if env is None else env).get(UNFILTERED, "").strip() != "1":
        raise SystemExit("v2: the quality filters are not all on:\n" + text + "\nMake the lists with filter_v2.py and "
                         "so100_calib.py (stages/06-v2-data/README.md, \"Quality filters\") and leave the OPI_V2_ filter "
                         f"variables unset. Only for research, never for the main run: {UNFILTERED}=1.")
    bar = "!" * 100
    return (f"{bar}\nWARNING {UNFILTERED}=1: this run trains WITHOUT all quality filters (research only, not a main run):\n"
            f"{text}\n{bar}")
