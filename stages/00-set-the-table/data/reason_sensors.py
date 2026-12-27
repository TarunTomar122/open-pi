"""Do the reasoning labels say what the sensors say? It only reads.

A label comes from pictures, and a shut gripper in a picture can look full or empty. The packed state settles it on most robots: jaws that
stand still wider than their command are stopped by something. For every labelled keyframe this works out what the jaws do and how far the arm
has gone since they shut, and lists the texts (as the loaders clean them) that say otherwise:

  held, jaws open      something is held, and the jaws are open
  held, jaws empty     something is held, and the jaws are shut on nothing: they have not opened yet for the first grasp, or let go of a
                       thicker thing here before
  empty, jaws hold     the gripper is empty, and the jaws are stopped on something
  shut, said open      the gripper is open, and it is shut
  open, said shut      the gripper is closed, and it is open
  lifted too early     the object is lifted or carried, and the arm has not moved since the jaws shut on it; or it is lifted, and the gripper has
                       not risen RISE since they were told to close (end-effector robots, also while the jaws still close, and where shut
                       jaws do not say whether they hold something)
  released, not opened (two arms) let go already, and the jaws that hold something have not opened since the step before
  released, jaws still shut  (one arm) the same for the object that the memory has in the gripper, or a plan step that puts it somewhere is ticked (released_early)
  held, jaws still closing  something is held or grasped, or the jaws are closed, and they are still on their way shut (DROID; Jaws.closes)
  progress, arm at its start  a plan step is ticked, or an act is told as done, before the arm has moved at all (progress_early): every later memory has it
  above or reached, arm at rest  (SO-100) the gripper is above something or has reached it, and the arm is folded up at the pose it began in (back_at_rest), has gone to rest away from where it last let go (gone_to_rest), or is still far from the first thing it takes (far_off)
  in its place, hand still high above; at the object, hand still far off; door shut, view not as at the end  (Fractal) by_hand_pose in check()
  released, jaws still opening  (Fractal) the thing is released, or no longer held, and the jaws are not FREE of it yet (freed_early, Jaws.opens)
  held, after the last release  (SO-100) something is held, and the jaws have shut on nothing for the last time (done_holding)
  let go or clear, arm still there  (SO-100) the gripper has let go, or is clear of the thing, and the arm has not moved OFF_IT since its jaws began to open for the last time (clear_early)
  to take, place or let go, after the last release  (SO-100) that is what comes next, and it is done (done_already)
  a plan step again, after the last release  (SO-100) that is what comes next once more, whatever the step is ("solder the board"; plan_again)
  jaws that never move  (SO-100) every step of such an episode: the readings tell nothing there
  to move clear, and the arm stays still  (SO-100) the subtask orders a move, and the hints of the step are all "stop"
  put down, jaws have not opened  (SO-100) a thing that the memory before had in the gripper lies somewhere, and the jaws have not opened since that step (put_down, opened_by)
  called over, and the jaws take more  (SO-100) every step of an episode whose labels say "move clear" or "wait" to the end while the arm goes on and takes something (goes_on)
  drawer shut, and a thing goes in  (SO-100) the memory has a drawer or door shut that the jaws put something into, and nothing in the task opens it (called_shut)
  in its place, jaws still at its width  (SO-100) a thing is "in the cup" while the jaws are as wide as when they held it (holds_on, put_in)
  waits, but the arm moves  the subtask is to wait or stay, and the gripper goes more than 5 cm during the step (end-effector robots)
  read by a person     steps that a person found wrong in the frames (READ_WRONG)
  memory of a wrong step  a later step whose memory still has the wrong sentence of one of the kinds above
  not plain words      Chinese characters, or words of the request ("the hint says ...")
  let go too late      let go now, and the jaws let go a while ago (in the thinks; counted apart where the words are the cleaner's own)

  python reason_sensors.py [--root <root>] --sources so100_v1,droid [--out flags.json] [--drops]

--drops writes dropped_steps.json beside each label file: the task steps with a text of a serious kind (serious()), and every step of an episode
with too many of them (gone_whole()). A source that would lose too many whole episodes gets the reason instead of a list, and gives no reasoning. Run v2's loader and reason_more.py export then leave their reasoning out
(reason_ends.drop_steps); the label files stay as they are, and run v1 never reads the list.

Rows near a change of the jaws are left out (sure()), and so is what the sensors cannot tell: FMB's and Fractal's jaws read as open or shut
only, so nothing is said there about shut jaws that may hold something. SO-100 jaws may stop on a thick object while their command still counts as
open: stopped() finds that. The YAM arms are checked one by one, by the words that name the arm. A wrong object or a wrong place is not seen.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
from pathlib import Path

import numpy as np

EMPTY, GAP, STEADY = 0.07, 0.05, 0.03          # jaw opening, 0 shut and 1 the widest: as good as shut; wider than the command; standing still
SLOW = 0.01                                    # as good as the end of a closing
THICK, WIDEST = 0.12, 0.9                      # a thing this wide cannot sit in shut jaws; jaws this wide have not shut at all
OFF = 0.15                                     # where an arm's offset is not known, only jaws this much wider than their command (and GAP) are held
AT, NEAR = dict(joint=12.0, eef=0.015), dict(joint=30.0, eef=0.05)       # how far the arm is from a spot: degrees of the joint that differs most, metres
HALF_OPEN = 0.45                                 # Fractal jaws narrower than this, on their way shut, may be on the thing already
LATE_S = 0.8                                   # let go this long ago is over
RESTS, AWAY, SIDEWAYS = dict(joint=5.0, eef=0.015), dict(joint=30.0, eef=0.1), dict(joint=12.0, eef=0.25)    # an arm at its starting pose: moved less than this; this far, and this far sideways (a joint robot: its base), from where its jaws first close
DRIVES = ("google_fractal",)                    # their base drives too, and the arm's pose does not show it: the arm itself must have SIDEWAYS to go
HIGH = 0.1                                       # metres: a thing carried less far than this has just been taken
LOWER = 0.06                                     # metres that the hand still goes down before its jaws are open: what it holds is not in its place yet (3365 and 85486: 8 to 10 cm; right at 5, 70804)
FREE = 0.9                                       # Fractal jaws narrower than this, on their way open, still have the thing between them
SHORT_S = 1.5                                    # a closing of Fractal's jaws for no longer than this, never narrower than HALF_OPEN, takes nothing
VIEW, SAME_VIEW = 10.0, 20.0                     # view_change: the robot drives, where its arm is still; a door as it is in the last picture
RISE = 0.02                                    # metres: a gripper that rose less than this since it closed has lifted nothing
ALARM = 0.3                                    # a list that drops more of a source's episodes than this is not written unasked
MANY, MOST = 2, 0.25                           # an episode of up to LONG steps with this many contradicted ones, or this share of them, gives no reasoning at all
LONG, SHARE = 20, 0.1                          # a longer one: with MANY of them that are also this share
FAR_TO_GO = 0.2                                # jaws that have this much still to close hold nothing yet
STILL_OPEN, HALF_WAY = "open, closing", "part-way, closing"
TURNS, JAW = 0.15, 0.1                         # radians, jaw opening: an arm that did not even turn, nor move its jaws, by this much since the start has done nothing
OPENED, LONG_OPEN, NO_WAY = 0.1, 2.0, 2.0       # SO-100: jaws that opened by no more than this let go of nothing; seconds after which a release is over; degrees: an arm that turns less than this until the next step goes nowhere
NO_MOVE = 0.1                                  # jaw opening: SO-100 jaws that change by less than this in a whole episode never move
ONLY_OPEN_OR_SHUT = ("google_fractal", "franka_fmb")

_G = r"\{?(?:gripper|fingers|jaws)\}?"
_SPLIT = re.compile(r"(?<=[.;!?])\s+")
_MAYBE = re.compile(r"\b(?:if|until|once|before|after|when|will|should|about to|ready to|prepar\w+|must|next (?:frame|step)|to (?:close|open|grasp|release))\b", re.I)
_BARE = re.compile(rf"{_G}[^.;,]*?\b(?:is|are|remains?|stays?|and)\s+(?:(?:now|still|closed|open|shut|but|and)\s+)*empty\b|\bempty\s+(?:closed\s+|open\s+)?{_G}|"
                   rf"{_G}\s+(?:(?:still|now|is|closed|and|but)\s+)*(?:holds?|holding|grips?|carries)\s+nothing\b|\bnothing\s+(?:is\s+)?(?:held|in\s+the\s+{_G})", re.I)
# "open gripper" alone is an action, or the start of one
_OPEN = re.compile(rf"\b(?:the|an|its|with|now)\s+(?:\w+\s+)?open\s+{_G}|{_G}\s+(?:(?:is|are|remains?|stays?|now|still|fully|wide)\s+)+open\b", re.I)
_CLOSED = re.compile(rf"\b(?:closed|shut)\s+{_G}|{_G}\s+(?:(?:is|are|remains?|stays?|now|still|fully)\s+)+(?:closed|shut)\b", re.I)
_LIFTED = re.compile(r"\b(?:lifted|raised|picked up|carried)\b|\boff the (?:\w+ )?(?:table|desk|counter|mat|surface|floor)\b|\b(?:carries|carrying|lifts|lifting)\b", re.I)
_RAISED = re.compile(r"\b(?:lifted|raised|picked up)\b|\boff the (?:\w+ )?(?:table|desk|counter|mat|surface|floor)\b", re.I)
_NOT_YET = re.compile(r"\b(?:not|never|yet|nothing|no longer|still on|lift (?:it|the)|to lift|ready|begin\w*|start\w*|keep|continue)\b|n't", re.I)
_RELEASE = re.compile(rf"^\W*(?:now\s+)?(?:release|let\s+go|drop\s+(?:it|the)|open\s+the\s+{_G})\b(?!\s+(?:is|was|done|succe\w+|confirm\w+|complete\w*|worked))", re.I)
_CLEANERS = re.compile(r"^\W*let go and move clear of\b", re.I)          # reason_ends.act's words, not the labeller's
_STAYS = re.compile(r"\bholds?\s+(?:its|the|this)\s+(?:\w+\s+){0,2}(?:position|pose)\b|\bhold(?:s|ing)\b[^.;]*\b(?:door|drawer|lid|cabinet)\b|\bheld\s+(?:\w+\s+)?(?:still|open|clear|position|steady|stationary|above|near|over|at)\b|\bhold(?:s|ing)?\s+(?:above|near|over|at|here|clear|it\s+open)\b|"
                    # held, but not by the gripper: "held by a person", "held inside the drawer"; or it is the arm that is held still
                    r"\bheld\s+(?:by|in|inside)\s+(?!(?:[\w-]+\s+){0,3}\{?(?:left |right )?(?:gripper|fingers|jaws|arm|hand|robot|air)\b)|\bgrasped\s+and\s+(?:placed|released|dropped)\b|\b(?:pose|position)\s+held\b|\bh(?:olds?|olding|eld)\s+(?:the\s+|its\s+)?(?:gripper|arm)\b", re.I)


# "The open gripper is raised above the bowl.": the gripper went up, not an object
_ITSELF = re.compile(r"\b(?:gripper|arm|hand|fingers|jaws)\}?\s+(?:(?:now|still|then|already|slightly)\s+)*(?:is|are|remains?|stays?)\s+(?:(?:now|still|then|already|slightly|open|closed|empty|and|fully|well)\s+)*"
                     r"(?:raised|lifted)\b(?:\s+(?:\w+\s+){0,2}off\s+the\s+(?:\w+\s+)?(?:table|desk|counter|mat|surface|floor)\b)?|\b(?:raised|lifted)\s+\{?(?:gripper|arm|hand|surface|platform|shelf|edge)\b", re.I)


def not_the_hand(x: str, state: bool = False) -> bool:
    """Is it the arm that is held still, or a thing that something else holds (_STAYS)? "Held above the table" may be said of the arm, but in an object's own line (state) of the object."""
    return bool(_STAYS.search(re.sub(r"\bheld\s+(?:\w+\s+)?(?:above|near|over|at)\b", "held", x, flags=re.I) if state else x))


def sentences(text: str | None) -> list[str]:
    return [x for x in _SPLIT.split((text or "").strip()) if x]


def far(a, b, kind: str) -> float:
    return float(np.abs(a[:4] - b[:4]).max()) if kind == "joint" else float(np.linalg.norm(a[:3] - b[:3]))


def calm(o: np.ndarray) -> np.ndarray:
    """The rows in which the jaws stand still: as wide as in the row before or after."""
    d = np.abs(np.diff(o)) < STEADY
    return np.r_[False, d] | np.r_[d, False] if len(o) > 1 else np.zeros(len(o), bool)


def closing(o: np.ndarray) -> np.ndarray:
    """The rows in which SO-100 jaws are on their way shut, however slowly: they fell to this row, fall on after it, and by GAP or more in all. A row
    without a move does not end it. The last part of a slow close counted as open jaws (so100_v3 21539 at frame 52, the cube between them)."""
    out, r, n = np.zeros(len(o), bool), 0, len(o)
    while r < n - 1:
        if o[r + 1] >= o[r]:
            r += 1
            continue
        z = r + 1                                          # the last row it fell to
        while z + 1 < n and (o[z + 1] < o[z] or z + 2 < n and o[z + 1] == o[z] and o[z + 2] < o[z + 1]):
            z += 1
        if o[r] - o[z] >= GAP:
            k = np.arange(r + 1, z)
            out[k] = o[k] - o[z] >= SLOW
        r = z
    return out


def offsets(o: np.ndarray, near: np.ndarray, told_open: np.ndarray) -> tuple[float, float, bool]:
    """How far free jaws stand wider than their command (some SO-100 arms are off by a constant): (told open, told shut, is that known).
    Learned where nothing can be held yet: from the open jaws that stand still before the first closing. Later rows do not count, since a thick
    object held there looks the same. Too few such rows, rows that differ by GAP, or an offset of GAP or more: not known, and nothing is taken off,
    since an episode may start with a thing in the jaws (no arm of 1,200 episodes was off by that much). Jaws narrower than their command
    only trail behind it while they open, so that counts as no difference. Told shut, the jaws are off by
    no more than that, nor by more than they are at their best when shut."""
    still, falls = calm(o) & calm(near), (np.maximum.accumulate(o) - o >= GAP) | (np.maximum.accumulate(near) - near >= GAP)
    first = int(np.argmax(falls)) if falls.any() else len(o)
    before = (o - near)[:first][(still & told_open)[:first]]
    if len(before) < 2 or np.ptp(np.maximum(before, 0)) >= GAP or (free := max(0.0, float(np.percentile(before, 25)))) >= GAP:
        return 0.0, 0.0, False
    shut = (o - near)[calm(o) & ~told_open]
    return free, float(np.clip(shut.min(), 0.0, free)) if len(shut) else free, True


def stopped(o: np.ndarray, near: np.ndarray, more: float = 0.0) -> np.ndarray:
    """The rows where something between the jaws stops them. For SO-100: its operators close on a thick object with a command that still counts
    as open. The jaws closed to there, stand still for two rows or more, and stay GAP wider than the command (and `more`, where the arm's
    offset is not known). o: without the offset; near: the command in the opening's units."""
    on = calm(o) & (o - near >= GAP + more) & (o >= EMPTY) & (np.maximum.accumulate(o) - o >= GAP)
    return on & (np.r_[False, on[:-1]] | np.r_[on[1:], False])


def stretches(S: np.ndarray, o: np.ndarray, cmd: np.ndarray, kind: str, widths: bool, on_thing: np.ndarray | None = None) -> list[dict]:
    """The stretches of rows with the command shut (or, with on_thing, the jaws stopped on something: stopped()): a, z (the first open row, or the length), held (True: stopped on something; False: shut on
    nothing for certain; None: cannot tell), settle (the first row the jaws stand still in)."""
    shut, n, out, r = cmd < 0.5 if on_thing is None else (cmd < 0.5) | on_thing, len(o), [], 0
    while r < n:
        if not shut[r]:
            r += 1
            continue
        z = r
        while z < n and shut[z]:
            z += 1
        k = np.arange(r, z)
        still = np.array([any(0 <= i + d < n and abs(o[i] - o[i + d]) < STEADY for d in (-1, 1)) for i in k])
        on = k[still & (o[k] >= EMPTY) & (o[k] < WIDEST) & (o[k] - cmd[k] >= GAP)]
        down = k[still & (o[k] < EMPTY)]
        x = dict(a=r, z=z, held=None, settle=int(down[0]) if len(down) else z, width=0.0)
        if widths and len(on) >= 2 and len(on) >= len(down):
            x.update(held=True, settle=int(on[0]), width=float(np.median(o[on])))
        elif len(down):
            last = out[-1] if out else None
            if widths and last and last["held"] and last["width"] >= THICK and far(S[r], S[last["z"]], kind) <= NEAR[kind]:
                x["held"] = False                                      # shut again where it let go
        out.append(x)
        r = z
    if len(out) > 1 and out[0]["a"] == 0 and out[0]["held"] is None and out[0]["settle"] < out[0]["z"] and out[1]["held"]:
        out[0]["held"] = False                                         # shut from the start, then opened to take something: before that, empty
    return out


def sure(cs: list[dict], o: np.ndarray, cmd: np.ndarray, r: int, wide: float = 2 * EMPTY, beside: bool = True) -> str | None:
    """What the jaws do at row r and at the rows beside it: "open", "held", "empty", "shut" (perhaps on something thin), or None near a change.
    wide: the opening from which open jaws have let go. cmd: in the opening's units; "open" jaws that stay wider than it sit on something wide.
    beside False: by row r alone."""
    n = len(o)

    def one(i):
        c = next((c for c in cs if c["a"] <= i < c["z"]), None)
        if c is None:
            return "open" if o[i] >= wide and o[i] - cmd[i] < GAP else None
        if i < c["settle"]:
            return None
        return "held" if c["held"] and o[i] >= EMPTY else "empty" if c["held"] is False and o[i] < EMPTY else "shut" if o[i] < EMPTY else None
    got = {one(i) for i in ((r - 1, r, r + 1) if beside else (r,)) if 0 <= i < n}
    return got.pop() if len(got) == 1 else "shut" if got == {"held", "shut"} else None        # on something thin, at the edge of what counts


class Jaws:
    """One gripper over an episode: at(r) is what it does at row r (sure()), cs its shut stretches. o: its opening, cmd: the command in force (0.5:
    where it counts as open), wide: what turns the opening's units into the command's. c: the opening without the arm's offset (offsets())."""

    def __init__(self, V, S, o, cmd, wide: float, embodiment: str):
        self.kind = V.profile_for(embodiment)["moves"]
        self.o = self.c = o
        self.near, self.on, told_open, more = cmd / wide, None, cmd >= 0.5, 0.0
        self.known = bool(o.min() >= -0.5 and o.max() <= 2)
        self.fixed = False
        self.closing = closing(o) if self.kind == "joint" else np.zeros(len(o), bool)
        self.widths = embodiment not in ONLY_OPEN_OR_SHUT
        self.slow = embodiment in DRIVES              # its jaws take over a second to shut, and read open all the way (FMB gives a command only)
        self.wide = 2 * EMPTY if self.kind == "joint" else V.OPEN_JAWS                # SO-100 arms open only as far as the task needs
        if self.kind == "joint" and self.known:
            free, shut, sure_of_it = offsets(o, self.near, told_open)
            more = 0.0 if sure_of_it else OFF
            self.c = o - np.where(told_open, free, shut)
            self.on = stopped(self.c, self.near, more)
            self.fixed = bool(np.ptp(o) < GAP and o.min() >= self.wide)              # never moved: a tool may be fixed in them
        # the command's 0.5 is where the gripper counts as open; the gap is taken in the opening's own units
        shut = ~told_open if self.on is None else ~told_open | self.on
        self.cs = stretches(S, self.c, np.where(shut, self.near + more, cmd), self.kind, self.widths, self.on)

    def at(self, r: int, beside: bool = True) -> str | None:
        got = None if self.fixed or not self.known else sure(self.cs, self.c, self.near, r, self.wide, beside)
        return None if got == "open" and self.closing[r] else got                  # still on their way shut, perhaps with something between them

    def closes(self, r: int, rate: float) -> str | None:
        """Are the jaws of an end-effector robot still on their way shut at row r, or do they begin to close in a moment? None: no, or they read as open or shut only.
        STILL_OPEN: they are as good as open; HALF_WAY. at() says nothing there, since the rows beside r differ. Only while at least FAR_TO_GO is still to come
        and they move now: jaws that stand still around something thick, and close further when it is let go, hold it (droid 49821, 49969)."""
        o, c = self.o, next((c for c in self.cs if c["z"] > r), None)
        if self.slow and self.known and c is not None and c["a"] <= r and o[r] - o[r:c["z"]].min() >= FAR_TO_GO and self.at(r) not in ("held", "empty", "shut"):
            return STILL_OPEN if o[r] >= self.wide else HALF_WAY              # however slowly they creep (fractal 67522@32); jaws that stand still around something thick until they open have nothing to go
        if self.kind != "eef" or not (self.widths or self.slow) or not self.known or c is None or c["a"] > r + (0 if self.slow else 2) or self.at(r) in ("held", "empty", "shut"):
            return None
        fell, z = (o[r - 1] - o[r] if r else 0.0), min(c["z"], r + 1 + int(np.ceil(rate)))
        soon = z > r + 1 and o[r] - o[r:z].min() >= FAR_TO_GO and (r <= c["a"] or fell >= STEADY)
        if not soon and not (r >= c["a"] and fell >= 2 * GAP and o[r] - o[r:c["z"]].min() >= FAR_TO_GO):
            return None
        return STILL_OPEN if o[r] >= self.wide else HALF_WAY

    def free(self, c: dict) -> int:
        """The row at which the jaws are open again after the closing c; the number of rows if they never are."""
        return next((k for k in range(c["z"], len(self.o)) if self.o[k] >= FREE), len(self.o))

    def opens(self, r: int) -> bool:
        """Are Fractal's jaws on their way open at row r, after they shut on something, or may have? The command says "open" up to a second before they are."""
        return self.slow and self.known and any(c["a"] > 0 and c["z"] <= r < (z := self.free(c)) < len(self.o) for c in self.cs)

    def partly(self, r: int, rate: float) -> bool:
        """Do Fractal's jaws at row r shut only part of the way, for a moment, and open again (85486@16 and @24, told as "closed")?"""
        return self.slow and self.known and self.o[r] < FREE and any(0 < c["a"] <= r < (z := self.free(c)) < len(self.o) and c["z"] - c["a"] <= SHORT_S * rate and self.o[c["a"]:z].min() >= HALF_OPEN for c in self.cs)

    def now(self, r: int) -> dict | None:
        return next((c for c in self.cs if c["a"] <= r < c["z"]), None)

    def gaps(self) -> tuple[int, int]:
        """(the rows where the jaws stand still well inside their command, those where they stand well outside it), without the rows at either
        end of their travel, where a command past the end stops them too."""
        x, still = self.o - self.near, calm(self.o)
        return int((still & (x <= -0.1) & (self.o < self.o.max() - 0.1)).sum()), int((still & (x >= 0.1) & (self.o > self.o.min() + 0.1)).sum())


# Sets that upside_down() names, but whose frames show jaws read the right way (one episode each, 26 December): these arms stay short of a command to open
SEEN = frozenset(("so100_v1/356c/so100_nut_sort_1", "so100_v1/pierfabre/pig2", "so100_v1/pierfabre/sheep", "so100_v1/pierfabre/cow2", "so100_v1/koenvanwijk/orange50-1",
                  "so100_v2/zaringleb/so100_cube_2", "so100_v2/zaringleb/so100_cube_4_binary", "so100_v2/bnarin/so100_tic_tac_toe_we_do_it_live",
                  "so100_v3/dongseon/so100_062802", "so100_v3/kyomangold/so100_ttt_A2", "so100_v1/pierfabre/pig3", "so100_v2/bnarin/so100_tic_tac_toe_move_2_1",
                  "so100_v3/dongseon/so100_062801", "so100_v3/vicwu666/so100_test2"))


def upside_down(key: str, narrow: int, wider: int, rows: int) -> bool:
    """Do the jaws of a set keep stopping narrower than their command? An object can only stop them wider, so the set's numbers may be read with
    shut and open the wrong way round (sources.GRIPPER_LOW_OPEN_OWNERS). Only a reason to look at its frames."""
    return key not in SEEN and narrow > 2 * wider and narrow > 0.1 * rows


def risen(S: np.ndarray, c: dict | None, r: int) -> float | None:
    """How far an end-effector robot's gripper rose, from row r back to when it was told to close (of the stretch c): the most above the lowest
    height before it, since it often still goes down as the jaws close. None where that is not known."""
    if c is None or c["a"] == 0 or r < c["a"]:
        return None
    z = S[c["a"]:r + 1, 2]
    return float((z - np.minimum.accumulate(z)).max())


def last_hold(j, f: int) -> int:
    """The last row up to f at which one arm's jaws were shut, perhaps on something, -1 before any such row. Jaws shut since the start count only where they surely hold something."""
    settled = lambda c: min(c["settle"], c["z"] - 1)
    return max((min(f, c["z"] - 1) for c in j.cs if c["held"] is not False and (c["a"] > 0 or c["held"]) and settled(c) <= f), default=-1)


def lifted_since(j, S: np.ndarray, f: int) -> int:
    """The row since which the thing that the jaws hold at row f is off its place (the arm has moved, or the gripper risen, since they shut on it); -1 where nothing is surely held and lifted."""
    c = j.now(f)
    if not c or not c["held"] or f < c["settle"]:
        return -1
    up = (lambda k: far(S[k], S[c["settle"]], "joint") > AT["joint"]) if j.kind == "joint" else (lambda k: (risen(S, c, k) or 0) >= RISE)
    return next((k for k in range(c["settle"], f + 1) if up(k)), -1)


def first_close(j) -> int | None:
    """The row at which jaws first begin to close after the start (Jaws, or ArmJaws with swings), None where they never do."""
    if isinstance(j, ArmJaws):
        from reason_ask import swings
        return next((a for a, _, way in swings(j.o) if way < 0), None)
    return next((c["a"] for c in j.cs if c["a"] > 0), None) if j.known and not j.fixed else None


def full_until(j) -> int:
    """The row up to which the jaws hold something that they had from the start (0: they do not, or it cannot be told: SO-100 arms mostly begin with empty jaws shut)."""
    if isinstance(j, ArmJaws):
        return next((r for r, x in enumerate(j.rows) if x == "open"), len(j.rows)) if "held" in j.rows[:3] else 0
    c = j.now(0) if j.known else None
    return len(j.o) if j.fixed else c["z"] if c and c["held"] else 0


def shut_until(j) -> int:
    """The row up to which the jaws are shut from the start, on nothing or perhaps on something thin."""
    if isinstance(j, ArmJaws):
        return next((r for r, x in enumerate(j.rows) if x == "open"), len(j.rows)) if {"held", "shut"} & set(j.rows[:3]) else 0
    c = j.now(0) if j.known else None
    return len(j.o) if j.fixed else c["z"] if c and c["held"] is not False else 0


def at_start(S: np.ndarray, kind: str, close: int | None, r: int, drives: bool = False, full: int = 0) -> str | None:
    """Is an arm still at its starting pose at row r? None: it has moved. "still": it has not, and no more is known. "far": nor has it begun to reach what it takes
    first, which is AWAY from here (drives: SIDEWAYS); "aside": that lies SIDEWAYS too, so the gripper is not above it either. S: this arm's part of the state.
    Up to the row `full` (full_until) it may have a thing in its jaws already: "still"."""
    n, unit = (3, "eef") if kind == "eef" else (4, "joint")
    size = (lambda d: np.linalg.norm(d, axis=-1)) if unit == "eef" else (lambda d: np.abs(d).max(axis=-1))
    if size(S[:r + 1, :n] - S[0, :n]).max() > RESTS[unit]:
        return None
    if r < full or close is None or close <= r or size(S[close, :n] - S[r, :n]) < (SIDEWAYS if drives else AWAY)[unit]:
        return "still"
    d = S[close, :n] - S[r, :n]
    return "aside" if (np.linalg.norm(d[:2]) if unit == "eef" else abs(d[0])) >= SIDEWAYS[unit] else "far"


_ME = r"\{?(?:left |right )?(?:gripper|fingers|jaws|arm|hand)\}?"
_THERE = re.compile(rf"\breached\b|\bbetween\s+(?:the\s+|its\s+)?(?:(?:open|partly|two|wide|{_ME})\s+)*\{{?(?:left |right )?(?:fingers|jaws)|{_ME}\s+(?:(?:is|are|now|already|positioned)\s+)*(?:around|surrounds?)\b", re.I)
_ABOVE = re.compile(rf"{_ME}[^.;,]*?\b(?P<just>(?:just|directly|right|straight|now)\s+)?above\s+(?!(?:the\s+)?(?:table|counter|desk|surface|floor|mat|scene|workspace|robot)\b)", re.I)
_NOT_THERE = re.compile(r"\b(?:toward|towards|to\s+reach|not|never|yet|nearly|almost|approach\w*|near(?:s|ing)|start\w*|high\s+above|far\s+above|image|picture|view|camera)\b|n't", re.I)


# "Nothing is between the open fingers."; "No object has been reached.", but not "The gripper has reached the cup and nothing blocks it"
_NONE_THERE = re.compile(r"\b(?:nothing|none|without|no\s+(?:\w+\s+){1,3}?(?:is|are|has|have|was|between|in)|no\s+object)\b", re.I)
_NONE_REACHED = re.compile(r"\b(?:nothing|none|no\s+(?:\w+\s+){1,3}?)\b[^.;,]*\breached\b|\breached\s+(?:nothing|none|no)\b|\bwithout\b[^.;,]*\breached\b", re.I)


def reached_early(text: str | None, rests: dict[str, str | None], first: bool, shut=()) -> str | None:
    """The first sentence that says the gripper is at the object while the arm has not left its starting pose (at_start of each arm, by the side's name; one arm: ""). A sentence is
    about the arms it names, else about all of them. "Above" alone may only say that the gripper is higher up: it counts from the second keyframe on (first: this is the
    first), and only where the object lies to the side. shut: the sides whose jaws are still shut from the start (shut_until); a thin thing "between the fingers" may be there."""
    for x in sentences(text):
        if _MAYBE.search(x) or _NOT_THERE.search(x) or _NONE_REACHED.search(x):
            continue
        mine = [w for side, w in rests.items() if not side or re.search(rf"\b{side}\b", x, re.I)] or list(rests.values())
        if None in mine or not {"far", "aside"} & set(mine):
            continue
        there, above = _THERE.search(x), _ABOVE.search(x)
        if there and there[0].lower().startswith("between") and _NONE_THERE.search(x) or above and re.search(r"\b(?:nothing|none|no\s+\w+)\b", x[:above.end()], re.I) and not there:
            continue
        if there and there[0].lower().startswith("between") and any(not side or re.search(rf"\b{side}\b", x, re.I) or len(shut) == len(rests) for side in shut):
            continue
        if there or above and "aside" in mine and "far" not in mine and (above["just"] or not first):
            return x
    return None


_OWN_PLACE = re.compile(r"\b(?:goal|target|task|limit|end|rest(?:ing)?|home|poses?|positions?)\b", re.I)


def back_at_rest(j, S: np.ndarray, r: int, back: int | None) -> bool:
    """Is a SO-100 arm at the pose it began in at row r, before it left or after it came back? Its rest pose is folded up beside its base, far from everything on the table. Not where the
    jaws took or let go of something near that pose: then that is no rest pose. back: reason_ask.way_back, whose last closing is of empty jaws."""
    if j.kind != "joint" or not j.known or far(S[r], S[0], "joint") > RESTS["joint"]:
        return False
    near = lambda k: 0 < k < len(S) and far(S[k], S[0], "joint") <= AT["joint"]
    return not any(c["held"] is not False and (near(c["a"]) or near(c["z"])) for c in (j.cs[:-1] if back is not None else j.cs))


OFF_IT = 15.0                                     # degrees: until a SO-100 arm has moved this far since its jaws began to open, the fingers are still around the thing


def last_release(j, S: np.ndarray) -> int | None:
    """The row where SO-100 jaws open for the last time after they held something, or may have. A last closing that lasts to the end, fully shut and under half as wide as the hold before it, is
    of empty jaws, wherever the arm rests then. None: they never held, or never let go."""
    if j.kind != "joint" or not j.known or j.fixed:
        return None
    cs = [c for c in j.cs if c["held"] is not False and (c["a"] > 0 or c["held"])]             # shut from the start, and not told as empty: the arm has taken nothing yet
    if len(cs) > 1 and cs[-1] is j.cs[-1] and not cs[-1]["held"] and cs[-1]["z"] >= len(S) and np.median(j.c[-3:]) < max(EMPTY, cs[-2]["width"] / 2 if cs[-2]["held"] else 0):
        cs = cs[:-1]
    return cs[-1]["z"] if cs and cs[-1]["z"] < len(S) else None


_MOVE_CLEAR = re.compile(r"^\W*(?:(?:now|then|next)\s+)?move\b[^.;]*\bclear\b", re.I)          # an order to move, not "wait clear of the bin"
_NO_HOLD = re.compile(r"^\W*(?:open|close|shut|press|push|pull|switch|turn|flip|knock|touch|tap|hit)\b|\b(?:home|start(?:ing)?\s+(?:pose|position)|rest\s+(?:pose|position)|clear|away|back\s+off|reset|retract|withdraw|wait|stop|hold\s+still)\b", re.I)
_SMALL = frozenset("the a an to of it its and then in on into onto at with from up".split())


def words_of(text: str | None) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower())) - _SMALL


def plan_again(text: str | None, plan) -> str | None:
    """The first sentence that is a step of the plan once more ("solder the electronic board"), for an arm that is done with its last release. Not where it is something that shut jaws can still do, or moves the
    arm off ("close the drawer", "return to the start pose")."""
    steps = [w for p in plan if (w := words_of(p))]
    return next((x for x in sentences(text) if not _NO_HOLD.search(x) and not re.search(r"\b(?:confirm|check|verify)\b", x, re.I) and (has := words_of(x)) and any(len(has & w) >= 0.75 * len(w) for w in steps)), None)


_IN_PLACE = re.compile(r"\b(?:in|inside|into|within)\s+(?:the\s+|a\s+|an\s+|its\s+)?(?!(?:\w+\s+)?(?:gripper|fingers|jaws|hand|air|way|mid\w*|transit|motion|place|position|contact|reach|grasp|grip|front|between|center|centre|middle|left|right)\b)\w+", re.I)
_BY_HAND = re.compile(r"\b(?:held|holds|grasped|gripped|gripper|fingers|jaws|carried|hover\w*|above|over|near|toward|towards|moving|lower\w*|being|entering|partly|half|almost|nearly|lifted)\b", re.I)


def put_in(memory: str | None) -> dict[str, str]:
    """{object: its line} of the objects that a memory has in something ("fruit: in the cup")."""
    return {n: x for n, x in _states(memory).items() if _IN_PLACE.match(x.strip()) and not _BY_HAND.search(x) or re.match(r"\W*(?:now\s+)?(?:rests?|sits?|lies|placed|dropped|released|is)\s+(?:in|inside|into|within)\b", x, re.I) and not _BY_HAND.search(x)}


_DRAWER = re.compile(r"\b(?:drawers?|doors?|cabinets?|cupboards?)\b", re.I)
_SHUT_NOW = re.compile(r"\W*(?:(?:still|fully|now|remains?|stays?|is)\s+)*(?:closed|shut)\b", re.I)


def called_shut(rs: list[dict], let: int | None) -> dict[int, str]:
    """{frame: the line} of the task steps of a SO-100 episode whose memory has a drawer or door shut that a thing goes into, where the jaws let go of that thing at row `let`. If neither the task nor the
    plan opens it, it stood open from the start (so100_v1 6546: "top drawer: closed" on all of its steps). After `let` nothing is said where the task closes it. A task that opens it itself is not judged."""
    if let is None or not rs:
        return {}
    task = " ".join([rs[0]["instruction"] or "", *(rs[0].get("plan") or [])])
    if re.search(r"\b(?:open|pull|slide)(?:s|ing)?\b", task, re.I):
        return {}
    lines = [(n, x) for r in rs if r["frame"] >= let for n, x in _states(r["memory_out"]).items() if not _DRAWER.search(n)]
    names = {n for r in rs for n in _states(r["memory_out"]) if _DRAWER.search(n)}
    # "in the top drawer" is of "top drawer", or of the only one there is; not "in the box next to the drawer"
    called = lambda n: re.escape(n.split(" of ")[0]) + (rf"|(?:\w+\s+)?{_DRAWER.search(n)[0]}" if len(names) == 1 else "")
    into = {n for n in names if any(re.match(rf"\W*(?:(?:now|rest(?:s|ing)?|sit(?:s|ting)?|lies|lying|placed|is|still)\s+)*(?:in|inside|into)\s+(?:the\s+|a\s+)?(?:{called(n)})\b", x, re.I) for _, x in lines)}
    ends = re.search(r"\b(?:close|shut|push)(?:s|ing)?\b", task, re.I)
    return {r["frame"]: f"{n}: {x}" for r in rs if r["frame"] < let or not ends for n, x in _states(r["memory_out"]).items() if n in into and _SHUT_NOW.match(x)}


_HELD_NOW = re.compile(r"\b(?:held|holds?|gripped|grasped|carried|carrying|gripper|fingers|jaws)\b", re.I)
_PUT_DOWN = re.compile(r"\b(?:on|onto|in|inside|into|at|near|under|beside|next\s+to|against|over|released|placed|dropped)\b", re.I)


def put_down(was: str | None, now: str | None) -> str | None:
    """The first object line of a memory that has a thing put down or let go of which the memory before had in the gripper ("cube: held above the box", then "cube: in the box")."""
    old = _states(was)
    return next((f"{n}: {x}" for n, x in _states(now).items() if _HELD_NOW.search(old.get(n, "")) and not re.search(r"\b(?:not|no\s+longer|never|released)\b", old.get(n, ""), re.I)
                 and _PUT_DOWN.search(x) and not _HELD_NOW.search(x) and not _BY_HAND.search(re.sub(r"\b(?:above|over|near|toward|towards)\b", "", x, flags=re.I)) and not re.search(r"\bheld\b|\bmoving\b", x, re.I)), None)


_TAKES = re.compile(r"\b(?:reach|grasp|grab|pick|re-?grasp|re-?grip|retry|adjust|search|find|retrieve|push|position)\b", re.I)          # it slipped or was never held, and the step says so


def opened_by(j, before: int, f: int) -> float:
    """How far the jaws have opened at most from row `before` to row f, above the narrowest they were in between."""
    o = j.o[before:f + 1]
    return float(max(o[k] - o[:k + 1].min() for k in range(len(o))))


_OVER = re.compile(r"\b(?:clear|away|wait\w*|done|hold\s+still|stay\w*|rest|home|start)\b", re.I)


def goes_on(j, rs: list[dict], rate: float) -> dict | None:
    """The task step from which the labels of a SO-100 episode call the work over to the end, where the jaws surely take and hold something for a second or more after it: another block, or a thing that
    was never seen (so100_v2 4255: two drawers). Its plan does not fit the video."""
    k = len(rs)
    while k and _OVER.search(rs[k - 1]["subtask"] or ""):
        k -= 1
    if k == len(rs):
        return None
    a = rs[k]["frame"] + rate
    return rs[k] if any(c["held"] is True and c["a"] >= a and c["z"] - c["a"] >= rate for c in j.cs) else None


def holds_on(j, f: int) -> dict | None:
    """The closing on a thing (of a SO-100 arm) whose width the jaws still have at row f, also where the command already opens them; None where they have opened, or hold nothing."""
    c = next((c for c in reversed(j.cs) if c["a"] <= f), None)
    if c is None or c["a"] == 0 or c["held"] is not True or f < (shut := min(c["settle"], c["z"] - 1)):
        return None
    width = float(np.median(j.o[shut:max(shut + 1, min(c["z"], f + 1))]))
    return c if np.abs(j.o[shut:f + 1] - width).max() < GAP and width >= EMPTY else None


def gone_to_rest(S: np.ndarray, r: int, z: int | None) -> bool:
    """Is a SO-100 arm at row r where it stays to the end, far from where it last let go (row z), and turned away from it or back at the pose it began in? It is above nothing there."""
    return (z is not None and r >= z and far(S[r], S[z], "joint") >= NEAR["joint"] and max(far(S[k], S[-1], "joint") for k in range(r, len(S))) <= AT["joint"]
            and (abs(S[r, 0] - S[z, 0]) >= SIDEWAYS["joint"] or far(S[r], S[0], "joint") <= AT["joint"]))


_IS_CLEAR = re.compile(rf"{_ME}\s+(?:(?:is|are|stays?|remains?|now|still|open|empty|fully|and|closed|partly|high)\s+)*clear\b|\bclear\s+(?:above|of)\b|\bno\s+longer\s+(?:hold|touch|grip|grasp)\w*|"
                       r"\breleased\b|\blet\s+go\s+of\b|\b(?:has|have)\s+let\s+go\b", re.I)
_TO_CLEAR = re.compile(r"\b(?:mov(?:e|es|ing)|goal|stay|keep|get|back|lift|retreat|withdraw|raise|pull|retract|swing)\b[^.;,]*\bclear\b|^\W*(?:now\s+)?(?:let\s+go|release)\b|\b(?:partly|partially|not|being|before|until|yet|never)\b|"
                       r"\blifted\s+clear\b|\b(?:be\s+(?:let\s+go|released)|to\s+(?:let\s+go|release))\b|\b(?:path|way|route)\b[^.;,]*\bclear\b", re.I)


def clear_early(text: str | None) -> str | None:
    """The first sentence that says the gripper has let go, or is clear of the thing: for an arm that has not left the place yet (OFF_IT)."""
    for x in sentences(text):
        for p in re.split(r",\s+|\s+(?:and|so|but|while)\s+", x):
            if _IS_CLEAR.search(p) and not _TO_CLEAR.search(p):
                return x
    return None


_LET_ALL = re.compile(r"\brelease\s+(?:is|was)\s+(?:now\s+)?(?:complete\w*|done|finished)\b", re.I)


def freed_early(text: str | None) -> str | None:
    """The first sentence that says the thing is released or no longer held, for jaws that are still on their way open around it (Jaws.opens)."""
    return clear_early(text) or next((x for x in sentences(text) if _LET_ALL.search(x) and not _MAYBE.search(x)), None)


_AGAIN = r"^\W*(?:(?:now|next|then|first|so|and|goal:|prepare\s+to|ready\s+to|continue\s+to|finally)\s+)*"
_REPORT = r"(?!\s+(?:is|was|has|succe\w+|worked|confirm\w+|done|complete\w*)\b)"          # "Place is done."
_TAKE = re.compile(_AGAIN + r"(?:grasp|grab|pick(?:\s+up)?|reach\s+for(?!\s+(?:the\s+|its\s+)?(?:start\w*|rest\w*|home)\b)|lift\s+(?:up\s+)?(?!the\s+(?:arm|gripper)|up\b|and\b|away\b|shoulder|elbow|clear)(?=the\b|a\b|it\b))\b" + _REPORT, re.I)
_GIVE = re.compile(_AGAIN + r"(?:let\s+go|release|drop|place|put|insert|stack|open\s+the\s+(?:gripper|fingers|jaws)|open\s+(?:gripper|fingers|jaws)|lower\s+(?=the\b|it\b)(?!the\s+(?:arm|gripper|elbow|shoulder|wrist))|carry)\b" + _REPORT, re.I)


def done_already(text: str | None, off: bool) -> str | None:
    """The first sentence whose next act was done with the last release: to take the thing, or (off: the arm has left, or the jaws are shut) to put it down or let go of it."""
    return next((x for x in sentences(text) if _TAKE.search(x) or off and _GIVE.search(x)), None)


def far_off(j, S: np.ndarray, r: int) -> bool:
    """Is a SO-100 arm still far from the first thing that it takes, and much nearer to the pose it began in (so100_v2 7802: "above the tape", a third of the way there)?"""
    c = next((c for c in j.cs if c["a"] > 0 and c["held"] is not False), None) if j.kind == "joint" and j.known and not j.fixed else None
    if c is None or r >= c["a"]:
        return False
    at = S[min(c["settle"], c["z"] - 1)]
    return (left := far(S[r], at, "joint")) > NEAR["joint"] and left > 2 * far(S[r], S[0], "joint")


def early_place(j, S: np.ndarray, r: int) -> bool:
    """Is what the jaws of an end-effector robot hold on its way, with the hand still to go down by LOWER or more until they are open?"""
    c = j.now(r) if j.known else None
    if c is None or c["a"] == 0 or c["z"] >= len(S) or r < (shut := min(c["settle"], c["z"] - 1)):
        return False
    return S[r, 2] - S[r:j.free(c) + 1, 2].min() >= LOWER and far(S[r], S[shut], "eef") >= HIGH


_AIR = r"(?!\s+(?:the\s+|its\s+)?(?:\w+\s+)?(?:gripper|fingers|jaws|hand|air|way|mid\w*|transit|motion|place|position|contact|route|grasp|grip|left|right|side)\b)"       # "held in mid-air", "on the left"
_THERE_NOW = r"(?:(?:is|are|now|still|already|held|fully|completely|rests?|sits?|stands?|lies|placed|stationary|resting|upright)\s+)+(?:in|inside|on)\b" + _AIR
_ON_ITS_WAY = re.compile(r"\b(?:being|toward|towards|above|over|near|lower\w*|mov\w+)\b", re.I)


def placed_early(text: str | None, held, state: bool = False) -> str | None:
    """The first sentence that has a thing in the gripper (held: their names) in or on its place already, for a gripper high above it (early_place): "The held can is inside the drawer.";
    state: the text is an object's own line, "can: in the drawer, held"."""
    for x in sentences(text):
        if _MAYBE.search(x) or _ON_ITS_WAY.search(x):
            continue
        for n in held:
            last = re.escape(n.split()[-1])
            if state and (re.match(rf"{re.escape(n)}:\s*(?:is\s+)?(?:{_THERE_NOW}|(?:in|inside|on)\b{_AIR})", x, re.I) or re.match(rf"(?!{_G})[^:]+:\s*(?:now\s+)?holds\s+(?:the\s+)?(?:[\w-]+\s+)*?{last}\b", x, re.I)):
                return x                                                  # also the place's own line, "counter: holds the bag"
            if not state and re.search(rf"(?:\b{last}|\bit)\s+(?:{_THERE_NOW}|(?:now\s+)?touches\s+(?!(?:the\s+)?(?:[\w-]+\s+)?{_G}))|\bholds\s+(?:the\s+)?(?:[\w-]+\s+)*?{last}\s+(?:in|inside|on)\b{_AIR}", x, re.I):
                return x
    return None


_OBJECT_PART = re.compile(r"\babove\s+(?:the\s+)?(?:\w+\s+){0,2}(?:drawer|fridge|shelf|cabinet)\b", re.I)


_TOUCHES = re.compile(rf"{_ME}\s+(?:(?:now|already)\s+)?(?:touches|is\s+touching)\b", re.I)
_BESIDE = re.compile(rf"{_ME}[^.;,]*?\b(?:beside|next\s+to)\s+(?!(?:the\s+)?(?:table|counter|desk|surface|floor|mat|robot)\b)", re.I)


def at_it_early(text: str | None, away: float, aside: float) -> str | None:
    """The first sentence that has the gripper of an end-effector robot at the thing it is to take, too early: the thing between the fingers or reached with the hand `away` metres from
    where the jaws begin to shut, "just above" it with the hand `aside` metres to the side, "above" or "beside" it. The limits are from the two reads of 27 December: "just above" was
    wrong at 8 to 15 cm (6 of 9) and right below that, "between the fingers" and "surrounds" wrong from 10 on (5 of 6)."""
    for x in sentences(text):
        if _MAYBE.search(x) or _NOT_THERE.search(x) or _NONE_REACHED.search(x) or _NONE_THERE.search(x) or re.search(r"\balign\b|\babove\s+and\b", x, re.I):
            continue                                                      # "Align the fingers around it." is an order
        if away >= 0.095 and (_THERE.search(x) or _TOUCHES.search(x) or re.search(r"\breach worked\b", x, re.I)) and not _OWN_PLACE.search(x) and not re.match(r"\W*(?:now\s+)?(?:move|bring|put|place|get)\b", x, re.I):
            return x
        if aside >= 0.115 and _BESIDE.search(x):
            return x
        if (above := _ABOVE.search(x)) and not _OBJECT_PART.search(x) and aside >= (0.075 if above["just"] else 0.16):
            return x
    return None


_DOOR_SHUT = re.compile(r"\b(?:door|fridge)\b[^.;,]*?(?:\b(?:is|are|now|stays?|remains?)\s+)+(?:\w+\s+)?(?:closed|shut)\b|\b(?:door|fridge):\s+(?:(?:now|fully|nearly|almost)\s+)*(?:closed|shut)\b", re.I)


def door_shut(text: str | None) -> str | None:
    """The first sentence that has a door shut, or nearly so."""
    return next((x for x in sentences(text) if _DOOR_SHUT.search(x) and not _MAYBE.search(x) and not re.search(r"\b(?:not|being|closing)\b", x, re.I)), None)


def arm_still(S: np.ndarray, o: np.ndarray, a: int, b: int) -> bool:
    """Do the arm and the jaws of an end-effector robot stay where they are from row a to row b?"""
    return max(far(S[k], S[a], "eef") for k in range(a, b + 1)) < 0.01 and np.ptp(o[a:b + 1]) < STEADY


def view_change(a: bytes, b: bytes) -> float:
    """How much two camera pictures differ: the mean step in brightness (0 ... 255) of small grey copies, without what both have in common. An arm that moves makes 2 to 9, a robot that drives 10 to 50."""
    import io
    from PIL import Image
    x, y = (np.asarray(Image.open(io.BytesIO(k)).convert("L").resize((64, 48), Image.BOX), float) for k in (a, b))
    return float(np.abs((x - x.mean()) - (y - y.mean())).mean())


def done_holding(j, S: np.ndarray, back: int | None) -> int | None:
    """The row from which SO-100 jaws hold nothing for good: they shut for the last time, fully, on nothing. That is so where the arm is at the pose it began in and stays there (so100_v2
    9357), and where it let go of something and sweeps home while they shut (10297). Else from when it is home (back: reason_ask.way_back), since it may carry a pen there. None: not known."""
    c = j.cs[-1] if j.kind == "joint" and j.known and not j.fixed and j.cs else None
    if c is None or c["a"] == 0 or c["held"] or c["z"] < len(S) or c["settle"] >= len(S) or np.median(j.c[-3:]) >= EMPTY:
        return None
    top = c["a"]                                           # the row they begin to shut from
    while top > 0 and j.c[top - 1] > j.c[top] + STEADY / 3:
        top -= 1
    if max(far(S[k], S[0], "joint") for k in range(top, len(S))) <= AT["joint"]:
        return top
    return top if back is not None and far(S[top], S[c["settle"]], "joint") > NEAR["joint"] else back


_UNDER = re.compile(r"\b(?:under|beneath|below|between)\s+(?:the\s+|its\s+)?(?:(?:open|partly|two|wide|raised)\s+)*\{?(?:gripper|fingers|jaws)\b", re.I)


def _thing_reached(text: str) -> bool:
    """"The green cube reached the sticker.": a thing that was pushed there, not the gripper."""
    who = re.split(r"\breached\b", text, maxsplit=1, flags=re.I)[0]
    who = re.sub(r"\b(?:the|a|an|it|has|have|had|now|just|already|finally|successfully|and|then)\b", " ", who, flags=re.I)
    return bool(re.search(r"[a-z]", who, re.I)) and not re.search(r"\b(?:gripper|fingers?|jaws|hand|arm|robot|is|was|been|are|were)\b", who, re.I)


# "Wait above the bin", "Gripper holds position above the stack": also as a subtask or a memory's event
_WAITS_ABOVE = re.compile(r"\b(?:wait(?:s|ing|ed)?|idl(?:e|es|ing)|hover(?:s|ing|ed)?|still|position|steady|stay(?:s|ing|ed)?|remain(?:s|ing|ed)?|pause[sd]?)\b[^.;,]*?\babove\s+"
                          r"(?!(?:the\s+)?(?:table|counter|desk|surface|floor|mat|scene|workspace|robot|base)\b)", re.I)


def at_object(text: str | None) -> str | None:
    """The first sentence that says the gripper is above something or has reached it, or has it under or between its fingers, for an arm at rest or far off (back_at_rest, far_off).
    "The goal is reached", "rest position reached" say no such thing."""
    for whole in sentences(text):
        x = re.sub(r"\bhold(s|ing)?\s+nothing\b", "is shut", re.sub(r"\bat\s+(?:its|the)\s+start(?:ing\s+(?:pose|position))?\b,?", "here", whole, flags=re.I), flags=re.I)
        if _WAITS_ABOVE.search(x) and not _MAYBE.search(x):
            return whole
        if _MAYBE.search(x) or _NOT_THERE.search(x) or _NONE_REACHED.search(x) or re.search(r"\bfar\s+from\b", x, re.I):
            continue
        above = _ABOVE.search(x)
        if above and not re.search(r"\b(?:nothing|none|no\s+\w+)\b", x[:above.end()], re.I) or re.search(r"\breached\b(?!\s+(?:closer|nearer|near|down|out|over)\b)", x, re.I) and not _OWN_PLACE.search(x) and not _thing_reached(x) or _UNDER.search(x) and not _NONE_THERE.search(x):
            return whole
    return None


_BEING = re.compile(r"\b(?:being|begin\w*|start\w*|clos\w+\s+(?:on|around|onto|over)|to\s+(?:be\s+)?(?:held|grasp\w*|grip\w*))\b", re.I)


_SHUT_ON = re.compile(rf"{_G}\s+(?:(?:is|are|has|have|now|still|fully)\s+)*(?:closed\b|shut\s+(?:on|around|onto|over)\b)", re.I)            # not "wait while the jaws shut"; also "closed around the can", which _BEING takes for closing


def held_early(text: str | None, closes: str, held_claims, half: bool = False) -> str | None:
    """The first sentence that says something is held, or (STILL_OPEN) that the jaws are closed, while they are still on their way shut (Jaws.closes). A motion is about what comes: only
    its part before the goal is read. half: jaws that are HALF_WAY are not closed either (Fractal, at HALF_OPEN or more)."""
    for x in sentences(re.split(r"\bGoal\s*:", text or "", flags=re.I)[0]):
        if not _MAYBE.search(x) and not _BEING.search(x) and (held_claims(x) and not _STAYS.search(x) or closes == STILL_OPEN and _CLOSED.search(x) and not _OPEN.search(x)):
            return x
        if half and (_CLOSED.search(x) or _SHUT_ON.search(x)) and not _MAYBE.search(x) and not _OPEN.search(x) and not re.search(r"\b(?:partly|partially|part-way|half|halfway|nearly|almost|not|closing)\b", x, re.I):
            return x
    return None


def untouched(S: np.ndarray, r: int, kind: str, wide: float = 1.0) -> bool:
    """Has this arm done nothing at all up to row r: not moved, not turned, its jaws as they were? S: its seven slots of the state."""
    d = S[:r + 1, :6] - S[0, :6]
    if np.ptp(S[:r + 1, 6] / wide) >= JAW:
        return False
    if kind != "eef":
        return bool(np.abs(d).max() <= RESTS["joint"])
    turn = np.abs((d[:, 3:] + np.pi) % (2 * np.pi) - np.pi).max()
    return bool(np.linalg.norm(d[:, :3], axis=1).max() <= RESTS["eef"] and turn <= TURNS)


def not_begun(parts, r: int, kind: str, wide: float = 1.0) -> bool:
    """Has no arm (parts: each one's seven slots) done anything yet at row r? Not where none ever does: a press may move the arm less than that."""
    return all(untouched(S, r, kind, wide) for S in parts) and not all(untouched(S, len(S) - 1, kind, wide) for S in parts)


# "Opened the cabinet door."; not "A closed drawer sits on the left", nor "Placed on the counter are two cups", nor "Moved the gripper toward the pot"
_DID = re.compile(r"^\W*(?:(?:just|already|now|successfully|the\s+(?:robot|gripper|arm)|it|has|have)\s+)*(?:(?:placed|put|moved|picked\s+up|grasped|lifted|released|dropped|removed|turned|pushed|pulled|poured|wiped|inserted|pressed|flipped|hung|took)|"
                  # "Closed box on the table.", "Stacked bowls": how a thing is, unless an article follows
                  r"(?:opened|closed|shut|folded|unfolded|stacked)(?=\s+(?:the|a|an|it|its|them|one|both)\b))\s+(?!(?:the\s+)?(?:open\s+|closed\s+)?(?:gripper|arm|hand|fingers|jaws)\b)(?!(?:on|in|at|by|near|next|under|above|between|beside)\b)(?![^.;,]*\b(?:is|are|sits?|lies?|stands?|rests?|remains?)\b)", re.I)
_IS_OPEN = re.compile(r"^\s*(?:(?:now|already|fully|wide|is)\s+)*open(?:ed)?\b(?!\s+(?:slightly|partly|partway|a\s+(?:little|bit|crack)))", re.I)
_OPENS = re.compile(r"^\W*(?:fully\s+)?open\s+(?P<what>.+)$", re.I)


# "Moved closer to the counter.", "move to the counter": the robot itself, and not a thing
_ITSELF_GOES = re.compile(r"^\W*(?:(?:the\s+)?(?:robot|gripper|arm)\s+)?(?:(?:has|have|just|now)\s+)*(?:mov(?:e|ed)|dr(?:ive|ove|iven)|go|went|turn(?:ed)?|navigated?|approach(?:ed)?|walk(?:ed)?|roll(?:ed)?|come|came|reposition(?:ed)?)"
                          r"(?:\s+(?:(?:the\s+)?(?:robot|gripper|arm)|(?:up|down|back|closer|nearer|forwards?|backwards?|away|around|left|right|over)\b(?!\s+(?:the|a|an|this|that|its|his|one|both|all)\b)|to|toward|towards|near|in\s+front|past|along|slightly)\b|\s*[.;,]|\s*$|(?<=approach)\s|(?<=approached)\s)", re.I)


def itself_goes(text: str, order: bool = False) -> bool:
    """Is all that a sentence (order: a plan step) tells of the robot going somewhere? "Moved to the counter and picked up the can." is not."""
    first, *more = re.split(r"[,;]|\b(?:and|then)\b", text)
    return bool(_ITSELF_GOES.search(first)) and not any(x.strip(" .") and not _ITSELF_GOES.search(x) and (order or _DID.search(x)) for x in more)


def progress_early(plan, done, event: str | None, states: dict[str, str], drives: bool = False) -> str | None:
    """What a memory says is done at a keyframe where no arm has done anything (untouched()): a ticked plan step, an event that tells of an act, or the state "open" of the thing that a plan
    step is to open (droid 38111: "open the cabinet" ticked in the first frame, with the cabinet shut, and in the 20 steps after it). "Close the drawer" with the drawer shut is no sign: the
    video may open it first. drives: its base may have moved, which the arm's pose does not show."""
    for t, d in zip(plan, done):
        if d and not (drives and itself_goes(t, True)):
            return f"[x] {t}"
    if x := next((x for x in sentences(event) if _DID.search(x) and not (drives and itself_goes(x))), None):
        return x
    words = lambda t: set(re.findall(r"[a-z]+", t.lower())) - {"the", "a", "an", "of", "and"}
    for t in plan:
        if m := _OPENS.match(t):
            for n, x in states.items():
                if words(n) and words(n) <= words(m["what"]) and _IS_OPEN.search(x):
                    return f"{n}: {x}"
    return None


_LET = re.compile(r"\b(?:released|dropped|(?:has|have|is|was)\s+let\s+go|placed)\b", re.I)
# no claim of now, or the gripper itself is what is "placed"
_LET_NOT = re.compile(rf"\b(?:being|not|never|yet|will|before|until|unless|ready|prepare\w*|about\s+to|to\s+(?:be\s+)?(?:release|place|drop|let)\w*|must|should|when|once|if|almost|nearly|partly)\b|n't|"
                      rf"{_ME}\s+(?:(?:is|are|now|still)\s+)*placed\b|\bplaced\s+(?:around|between|over|above)\b|\b(?:still|while)\s+(?:(?:is|in|inside|held|between)\s+)*(?:the\s+)?(?:closed\s+)?(?:held|{_ME})", re.I)
_HAND = re.compile(rf"\b(?:held|grasped|gripped|carried|lifted|clamped)\b(?!\s+(?:by|in|inside)\s+(?!(?:the\s+)?(?:\w+\s+)?{_ME}))|\bin(?:side)?\s+(?:the\s+)?(?:closed\s+)?{_ME}", re.I)
_LETS = re.compile(r"\b(?:release|let\s+go|drop|open\s+the\s+(?:gripper|fingers|jaws))\b", re.I)
_PUT = re.compile(r"^\W*(?:put|place|drop|return|set|insert|stack|throw|hang)\b", re.I)                 # "move the cup off the plate", "pour": done while it is held


def _states(memory: str | None) -> dict[str, str]:
    return dict(x.split(": ", 1) for x in (memory or "").removesuffix("</memory>").partition("</plan>")[2].strip().split("\n") if ": " in x)


def _in_hand(r: dict, names, held_claims) -> tuple[list[str], bool]:
    """(the objects that a step has in the gripper, by their state in the memory it reads or writes, or by its motion; does the motion say that something is held?)"""
    got = [n for m in (r.get("memory_in"), r.get("memory_out")) for n, x in _states(m).items() if _HAND.search(x) and not re.search(r"\b(?:not|never|no\s+longer|released)\b", x, re.I)]
    said = held_claims(re.split(r"\bGoal\s*:", r.get("motion") or "", flags=re.I)[0])
    return got + [n for n in names for x in said if re.search(rf"\b{re.escape(n)}\b", x, re.I)], bool(said)


# {source: {episode: (first frame, last frame, a text of its memory)}}: steps read against the frames and found wrong (27 December). A plan step that names two objects, ticked at the first:
# droid 42323: "pink and peach shirt" is two shirts, the peach one is called "green towel" after it; 70937: several rings; 43432: the toy moose is still in the basket. A wait
# that is none: 40389, eight steps of waiting, checking and grasping again after the turn; 69678, a moving arm in an episode told as "wait in place" to the end; 7000: it holds and tilts the cup
READ_WRONG = {"droid": {42323: (0, 1 << 30, "move the pink and peach shirt to the top of the box"), 70937: (0, 1 << 30, "pick up the yellow and orange rings"),
                        43432: (112, 136, "[x] remove the duster and toy moose from the white basket"), 69678: (0, 1 << 30, "wait in place"),
                        7000: (88, 88, "Staying near the upside-down cup"), 40389: (0, 1 << 30, "turn the knob on the right")}}


# "The first piece is placed on the plate.", "The cup was released earlier.": of another piece, or of an earlier step. "The held towel is placed for the second fold" is about now
_RECAP = re.compile(r"\b(?:(?:first|second|third|fourth|fifth|other|another|last|next(?!\s+to\b)|previous|former|remaining|rest|ones?)\b(?!\s+(?:fold|time|corner|edge|side|half)\b))", re.I)
_EARLIER = re.compile(r"\b(?:earlier|previously|before)\b", re.I)
_PIECES = re.compile(r"\b(?:first|second|third|other|another|last|previous|remaining|rest|ones?)\s+(?:piece\s+)?(?:is|are|on|in|at|held|still|already|placed|now)\b", re.I)          # a state: "one on the plate, one held"; not "on the second shelf"
_SMALL = {"the", "a", "an", "its", "it", "of", "and", "in", "into", "inside", "on", "onto", "to", "under", "near", "next", "back", "down", "top", "side", "left", "right"}
_CARRIES = re.compile(r"^\W*(?:put|place|drop|return|set|insert|stack|throw|hang|move|transfer|bring|relocate|deposit|store|load|pack)\b", re.I)
_CLAUSE_ENDS = re.compile(r"[,;:]|\b(?:and|but|then)\s+(?:then\s+)?(?:\w+ed|\w+ing|took|went|got|now|the)\b", re.I)
_ONTO = r"\b(?:in|into|inside|on|onto|to|under|next|beside|near|at|by|from|with|down|back|above|over|between|behind|against|as|for|after|so|of)\b"
_PLAIN = {"the", "a", "an", "it", "them", "this", "that", "object", "objects", "item", "items", "thing", "held", "gripped", "carried", "has", "have", "is", "are", "was", "were", "been", "just", "now", "then",
          "correctly", "successfully", "fully", "slightly", "gently", "briefly", "still", "and", "but",
          "folded", "edge", "corner", "side", "end", "handle", "knob", "lever"}                    # a part of the thing: "Released the handle."


def _put_away(step: str, names) -> list[str]:
    """The objects (of names) that a plan step puts somewhere; not the place."""
    return [n for n in names if re.search(rf"\b{re.escape(n)}\b", re.split(r"\b(?:in|into|on|onto|to|under|near|next)\b", step)[0], re.I)]


def _place(text: str) -> set[str]:
    """The words for a place, without the small ones."""
    return set(re.findall(r"[a-z]+", text.lower())) - _SMALL


def of_held(x: str, held) -> bool:
    """Is a release that names no listed object (let_go_of: "") one of the thing in the jaws? Yes with "it", with a word of the held object's name ("the shirt" for "white shirt"), or where
    it names nothing at all ("Released.", "The closed gripper has released the object."); no for "Placed the toy", a thing that the memory does not list."""
    said = _LET.search(x)
    end = _CLAUSE_ENDS.search(x, said.end())
    named = f"{x[:said.start()]} {re.split(_ONTO, x[said.end():end.start() if end else len(x)], maxsplit=1, flags=re.I)[0]}"       # not the place
    named = set(re.findall(r"[a-z]+", re.sub(rf"\b{_ME}(?!\w)", " ", named, flags=re.I).lower()))
    return bool(named & {"it", "them", *(w for n in held for w in (n.lower().split()[-1], n.lower().split()[-1] + "s"))}) or not named - _PLAIN


def let_go_of(x: str, names) -> str | None:
    """The object (of names) that a sentence says was let go: the first one after "released ..." in that clause, or the one before "... is placed"; "" where it names none; None where
    it says no such thing."""
    if not (m := _LET.search(x)) or _LET_NOT.search(x):
        return None
    at = sorted((k.start(), -len(n), n) for n in set(names) for k in re.finditer(rf"\b{re.escape(n)}\b", x, re.I))
    end = _CLAUSE_ENDS.search(x, m.end())                            # "Placed the toy, took the cup"
    before, after = [n for i, _, n in reversed(at) if i < m.start()], [n for i, _, n in at if m.start() < i < (end.start() if end else len(x))]
    if re.search(r"\b(?:is|are|was|were|been|be)\s+(?:\w+ly\s+)?$", x[:m.start()], re.I) and not before:
        return ""                                                   # "It is placed on the tray", "The lid is placed on the cup": not the tray, not the cup
    passive = re.search(r"\b(?:is|are|was|were|been|be|now|and|still)\s+(?:\w+ly\s+)?$", x[:m.start()], re.I) and before
    if passive:                                                     # "the red cup" and not the "cup" in it, the nearest to the verb
        i = max(i for i, _, n in at if i < m.start())
        return next(n for j, _, n in at if j <= i < j + len(n))
    return after[0] if after else ""


def shut_since(j, before: int, f: int, soon: float) -> bool:
    """Are one arm's jaws shut on something (or shut at all) at row f and for `soon` rows more, and have they let go of nothing since the task step before? They may have closed in between."""
    now = j.now(f)
    return bool(now and f > now["a"] and (now["z"] - f > soon or now["z"] == len(j.o)) and now["held"] is not False and j.o[f] < WIDEST and not any(before - 2 < c["z"] <= f for c in j.cs))


def released_early(r: dict, slim: bool, unsure: bool, there: bool, held_claims, wrong_ticks=()) -> list[tuple[str, str]]:
    """[(column, sentence)] of a task step whose jaws let go of nothing since the step before (shut_since), where it says that the thing in them was let go: in its think, the
    memory's event, an object's line that is new, or a plan step ticked now. An object let go earlier, while another is held, is not meant, nor another piece of the same name: no think and no event with a
    word of _RECAP for the object, none of an object that the memory before has as put away in the place that is named (a ticked step, not one of wrong_ticks: ticks that were flagged themselves) or in several pieces ("one on the plate, one held"). slim: the jaws are as good as shut, so it may have slipped: "dropped" says nothing. unsure: nothing shows that they hold something (a hand that pushes, or
    has slid off a door or a strap: DROID 7539, 46818), so the step's own motion must say it. there: the gripper is near where it
    opens next (AT_REST), so the object may stand in its place already: "placed" and the tick can be true, "released" not. The same where the step goes on to let go of it."""
    was, now = r.get("memory_in"), r.get("memory_out")
    names, out = [*_states(was), *_states(now)], []
    held, said = _in_hand(r, names, held_claims)
    if not said and (unsure or not held):
        return out
    there = there or bool(_LETS.search(r.get("subtask") or ""))
    old, ticked = _states(was), {m[1] for m in re.finditer(r"^\[x\] (.*)$", was or "", re.M)}
    away = [(n, _place(" ".join(re.split(r"\b(?:in|into|on|onto|to|under|near|next)\b", t)[1:]))) for t in ticked if _CARRIES.search(t) and f"[x] {t}" not in wrong_ticks for n in _put_away(t, held)]
    away += [(n, set()) for n in held if _PIECES.search(old.get(n, ""))]

    def wrong(x, line=False):
        n = let_go_of(x, names)
        if n is None:
            return False
        own = re.sub("|".join(rf"\b{re.escape(h)}\b" for h in sorted(held, key=len, reverse=True)) or r"(?!)", "it", x, flags=re.I)          # "second bottle", "first piece of bread" are names in the memory
        if not (said_ := _LET.search(own)):
            return False
        end = _CLAUSE_ENDS.search(own, said_.end())
        thing = re.split(_ONTO, own[said_.end():end.start() if end else len(own)], maxsplit=1, flags=re.I)[0]       # "placed the other cup | on the second shelf"
        own = own[:said_.start()] + " " + thing
        whole = _LET.search(x)                                        # the place as it was written: the motion may name it beside the held thing (droid 22396, "the held wrench is on the black stand")
        end = _CLAUSE_ENDS.search(x, whole.end())
        there_ = _place(" ".join(re.split(_ONTO, x[whole.end():end.start() if end else len(x)], maxsplit=1, flags=re.I)[1:]))
        if _RECAP.search(own) or _EARLIER.search(x) or not line and any(n in (a, "") and (not at or not there_ or at & there_) for a, at in away):
            return False
        return (n in held or n == "" and of_held(x, held)) and not (slim and re.search(r"\bdropped\b", x, re.I)) and not (there and not re.search(r"\b(?:released|dropped|let\s+go)\b", x, re.I))
    body, _, _ = (now or "").removeprefix("<memory>").partition("<plan>")
    out += [("think", x) for x in sentences(r.get("think")) if wrong(x)][:1] + [("memory_out", x) for x in sentences(body.strip()) if wrong(x)][:1]
    out += [("memory state", f"{n}: {x}") for n, x in _states(now).items() if n in held and x != old.get(n) and wrong(f"{n} is {x}", True)]
    for m in re.finditer(r"^\[x\] (.*)$", now or "", re.M) if not there else ():
        if m[1] not in ticked and _PUT.search(m[1]) and _put_away(m[1], held):
            out.append(("memory_out", m[0]))
    return out


_WAITS = re.compile(r"^\W*(?:wait|stay|remain|pause|(?:hold|keep|stand)\s+(?:still|position|steady(?=\W*$)))\b", re.I)
WAITED, CREEPS = 0.05, 0.01                    # metres: an arm that goes farther than this in a step does not wait; nor one that goes so far over several steps of waiting, in those where it moves this much
SOON_S = 0.5                                   # jaws that open within this are letting go already
AT_REST = dict(joint=12.0, eef=0.05)            # "placed" this near to where the jaws open was called right by the reader of the fourth audit (3 of 3)


def waits(S: np.ndarray, spans: list[tuple[int, int]]) -> list[int]:
    """The first rows of those steps of one wait (its (first, last) rows, one step after the other) in which the gripper goes somewhere (droid 69678: 29 cm in 21 steps of "wait in place")."""
    way = lambda a, z: float(np.linalg.norm(S[a:z + 1, :3] - S[a, :3], axis=1).max())
    whole = way(spans[0][0], spans[-1][1]) > WAITED
    return [a for a, z in spans if way(a, z) > (CREEPS if whole else WAITED)]


class ArmJaws:
    """One YAM gripper over an episode. Its operators set the jaws to any opening, so reason_v2.aperture_text reads them: "open", "held" (stopped
    wider than the command), "shut", or None in between and near a change."""

    def __init__(self, V, S, A):
        self.o, self.rows = S[:, 6], []
        for r in range(len(S)):
            t = V.aperture_text(S, A, r)
            self.rows.append("open" if t == "open" else "held" if V.PART_WAY in t else "shut" if t == "closed" else None)

    def at(self, r: int) -> str | None:
        got = {self.rows[i] for i in (r - 1, r, r + 1) if 0 <= i < len(self.rows)}
        return got.pop() if len(got) == 1 else None

    def opened(self, a: int, b: int) -> bool:
        """Did the jaws open by a tenth or more anywhere in the rows a ... b?"""
        x = self.o[max(a, 0):b + 1]
        return bool(len(x) > 1 and (x - np.minimum.accumulate(x)).max() >= 0.1)


_LET_GO = re.compile(r"\b(?:released|dropped|let go|has let go|lets go|placed|no longer holds)\b", re.I)
_WISH = re.compile(r"\b(?:being|to|not|never|yet|will|before|until|ready|prepare|about|must|should|next|now|then|once|when|if)\b|n't", re.I)


def against_arm(text: str | None, side: str, jaws: str | None, opened: bool, arm_claims) -> list[tuple[str, str]]:
    """against() for one of two arms: only the sentences that name it. opened: its jaws opened since the task step before."""
    out, me = [], rf"\{{?{side}\s+(?:gripper|hand|arm|fingers|jaws)\}}?"
    is_open = re.compile(rf"{me}\s+(?:(?:is|are|remains?|stays?|now|still|fully|wide)\s+)+open\b|\bopen\s+{me}", re.I)
    let_go = re.compile(rf"{me}\s+(?:(?:has|have|just|already|now)\s+)*(?:released|dropped|let go|lets go)\b|\b(?:released|dropped)\s+(?:by|from)\s+(?:the\s+)?{me}", re.I)
    for x in sentences(text):
        if jaws is None or _MAYBE.search(x):
            continue
        if jaws == "open" and arm_claims(x, side) and not _STAYS.search(x):
            out.append(("held, jaws open", x))
        elif jaws in ("held", "shut") and is_open.search(x) and not re.search(r"\b(?:partly|half|slightly)\b", x, re.I):
            out.append(("shut, said open", x))
        elif jaws == "held" and not opened and let_go.search(x) and not _WISH.search(x):
            out.append(("released, not opened", x))
    return out


def against(text: str | None, jaws: str, moved: float | None, open_s: float | None, kind: str, held_claims, rise: float | None = None) -> list[tuple[str, str]]:
    """[(the kind of contradiction, the sentence)] of one text. moved: how far the arm is from where the jaws shut, on "held" rows.
    rise: how far the gripper rose since it was told to close (risen()), on rows with shut or "closing" jaws.
    open_s: for how long the jaws have been open (or shut on nothing) since they let go of something, or None."""
    out = []
    for x in sentences(text):
        up = _ITSELF.sub(" ", x)
        if _MAYBE.search(x):
            hold = bare = said = False
        else:
            hold, bare, said = bool(held_claims(x)) and not _STAYS.search(x), bool(_BARE.search(x)), True
        if jaws in ("open", "empty") and hold:
            out.append((f"held, jaws {jaws}", x))
        elif jaws == "held" and bare:
            out.append(("empty, jaws hold", x))
        elif said and jaws in ("held", "empty", "shut") and _OPEN.search(x) and not _CLOSED.search(x):
            out.append(("shut, said open", x))
        elif said and jaws == "open" and _CLOSED.search(x) and not _OPEN.search(x):
            out.append(("open, said shut", x))
        elif said and jaws == "held" and moved is not None and moved <= AT[kind] and _LIFTED.search(up) and not _NOT_YET.search(x):
            out.append(("lifted too early", x))
        elif said and jaws in ("held", "shut", "closing") and rise is not None and rise < RISE and _RAISED.search(up) and not _NOT_YET.search(x):
            out.append(("lifted too early", x))
        elif jaws in ("open", "empty") and open_s is not None and open_s >= LATE_S and _RELEASE.search(x):
            out.append(("let go too late" + (", cleaner's words" if _CLEANERS.search(x) else ""), x))
    return out


def loaded(V, source: str, root, want, shards, more=()):
    """(episode, its row of episodes.parquet, rate, state, action, wide, the columns `more` of its rows) of the wanted episodes, from the packed
    store's numbers (no pictures). The gripper as reason_v2.scaled makes it."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from reason_motion import gripper_low_open
    src = V.store(source, root)
    prof = V.profile_for(json.load(open(src / "meta" / "info.json"))["embodiment"])
    meta = {e["episode"]: e for e in pq.read_table(src / "meta" / "episodes.parquet").to_pylist() if e["episode"] in want}
    scales, wide = V.gripper_scales(src), 0.5 / prof["open_at"] if prof.get("open_at") else 1.0
    for shard in sorted(shards):
        t = pq.read_table(src / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "row", "state", "action", *more])
        t = t.filter(pc.is_in(t["episode"], pa.array(sorted(want), t["episode"].type))).sort_by([("episode", "ascending"), ("row", "ascending")])
        ep = t["episode"].to_numpy()
        S, A = (t[k].combine_chunks().flatten().to_numpy().reshape(len(t), -1).astype(np.float64) for k in ("state", "action"))
        rest = {k: t[k].to_numpy() for k in more}
        for e in np.unique(ep).tolist():
            i, m = np.flatnonzero(ep == e), meta[e]
            key = m.get("stats_key") or source
            s, a = V.scaled(S[i], A[i], prof, scales.get(key), gripper_low_open(key))      # not stats.json's list: it may be an old one
            yield e, m, m["fps"] / m["step"], s, a, wide, {k: x[i] for k, x in rest.items()}


def in_force(a: np.ndarray) -> np.ndarray:
    """The gripper command in force at each row: the action of the row before."""
    return np.r_[a[0, 6], a[:-1, 6]]


def episodes(V, source: str, root, want: dict[int, set], shards):
    """(episode, rate, state, jaw opening, command in force, wide) of the wanted episodes of a one-arm source."""
    for e, _, rate, s, a, wide, _ in loaded(V, source, root, want, shards):
        yield e, rate, s, s[:, 6] / wide, in_force(a), wide


def check(V, source: str, root, path: Path, count: collections.Counter, steps: dict | None = None) -> list[dict]:
    """The flags of one source's labels: episode, frame, column, kind, the sentence, what the jaws do. steps: gets {episode: {frame of a task step:
    its think}}, for drop_list."""
    import pyarrow.parquet as pq
    import reason_ends as ends
    import reason_repair as repair
    keep = ["episode_index", "frame", "image_shard", "image_offset", "image_size", "is_task", "instruction", "subtask", "think", "memory_out", "motion"]
    rows, by, steps = ends.load_clean(path, keep, ("memory_in", "plan", "moves")), collections.defaultdict(list), {} if steps is None else steps
    for r in rows:
        by[r["episode_index"]].append(r)
        if r["is_task"]:
            steps.setdefault(r["episode_index"], {})[r["frame"]] = r["think"] or ""
    robot, out = json.load(open(V.store(source, root) / "meta" / "info.json"))["embodiment"], []
    two = V.profile_for(robot)["moves"] == "two_arms"

    def flag(r, col, what, x, jaws, opening):
        count[f"{col}: {what}"] += 1
        out.append(dict(source=source, episode=r["episode_index"], frame=r["frame"], column=col, kind=what, sentence=x, jaws=jaws, opening=round(float(opening), 3),
                        task=bool(r["is_task"])))

    def texts(r):
        """(column, text): the memory gives its event, and each object's state ("red cup: held above the tray")."""
        if r["is_task"]:
            yield "think", r["think"]
            yield "subtask", r["subtask"]
        yield "motion", r["motion"]
        if r["is_task"]:
            event, _, states = (r["memory_out"] or "").removeprefix("<memory>").removesuffix("</memory>").partition("</plan>")
            yield "memory_out", event.partition("<plan>")[0].strip()
            for x in states.strip().split("\n"):
                yield "memory state", x

    def agrees(col, found):
        """A subtask is an order ("open the left gripper", "turn off the table lamp"): only what it says about a held thing counts."""
        return [x for x in found if col != "subtask" or x[0].startswith(("held", "empty"))][:1]

    def by_hand(rs):
        """The steps of READ_WRONG whose memory still has that text."""
        for r in rs:
            a, z, step = READ_WRONG.get(source, {}).get(r["episode_index"], (0, -1, ""))
            if r["is_task"] and a <= r["frame"] <= z and step in (r["memory_out"] or ""):
                flag(r, "memory_out", BY_HAND, step, "", 0)

    def undone(r, at_home, drives=False):
        """A memory that has something done before any arm has moved: it is wrong from there on, so drop_list takes the whole episode."""
        if r["is_task"] and at_home and r["memory_out"]:
            event, _, rest = r["memory_out"].removeprefix("<memory>").partition("<plan>")
            steps = re.findall(r"^\[([ x])\] (.*)$", rest.partition("</plan>")[0], re.M)
            if x := progress_early([t for _, t in steps], [d == "x" for d, _ in steps], event.strip(), _states(r["memory_out"]), drives):
                flag(r, "memory_out", UNDONE, x, "", 0)

    def early(r, rests, shut=()):
        """What a task step says too early of the gripper at the object (reached_early). A motion's goal and move are of what comes."""
        for col, text in texts(r) if r["is_task"] else ():
            if x := reached_early(re.split(r"\bGoal\s*:", text or "", flags=re.I)[0] if col == "motion" else text, rests, r["frame"] == 0, shut):
                flag(r, col, EARLY, x, "", 0)
                break

    def rested(r):
        """What a task step of an arm at rest says of the gripper at an object (at_object)."""
        for col, text in texts(r) if r["is_task"] else ():
            if x := at_object(re.split(r"\bGoal\s*:", text or "", flags=re.I)[0] if col == "motion" else text):
                flag(r, col, RESTED, x, "", 0)
                break

    def after_release(r, S, j, f, z, rate):
        """SO-100, from the row z where the jaws let go for the last time: that they have, while the fingers are still around the thing; and to take, place or let go of it as what comes next."""
        moved = far(S[f], S[z], "joint") >= OFF_IT
        off = f > z and (moved or j.o[f] < EMPTY or f - z > LONG_OPEN * rate or j.o[z:f + 1].max() - j.o[f] > OPENED)          # also an arm that stays, long after, or whose jaws close again
        plan = r.get("plan") or [] if off else []
        for what, reads in ((STILL_THERE, clear_early if not moved else None), (AGAIN, lambda t: done_already(t, off)), (REPEATS, lambda t: plan_again(t, plan))):
            for col, text in texts(r) if reads else ():
                if col not in (("think", "memory_out", "motion", "memory state") if what == STILL_THERE else ("think", "subtask", "motion") if what == AGAIN else ("subtask", "motion")):
                    continue
                if col == "motion":                          # its state, or its goal; the moves after the goal are the hints' own
                    state, _, goal = re.sub(r"\bgoal\s*:", "\0", text or "", count=1, flags=re.I).partition("\0")
                    text = state if what == STILL_THERE else goal.strip().partition(".")[0]
                if x := reads(text):
                    flag(r, col, what, x.strip(), "", j.o[f])
                    break

    def by_hand_pose(r, j, S, f, last):
        """Fractal: what a task step says of the place of a held thing, of the gripper at the thing it goes for, and of a door, against where the hand is and what the camera sees (the audit of
        27 December). At most one flag of a kind."""
        said = [(col, re.split(r"\bGoal\s*:", t or "", flags=re.I)[0] if col == "motion" else t) for col, t in texts(r) if col != "subtask"]
        first = next((c["a"] for c in j.cs if c["a"] > 0), None)
        found = []
        if early_place(j, S, f):
            held = [n for m in (r["memory_in"], r["memory_out"]) for n, x in _states(m).items() if re.search(r"\b(?:held|gripped|grasped)\b", x, re.I) and not re.search(r"\b(?:not|never|no\s+longer)\b", x, re.I)]
            found.append((PLACED, lambda col, t: placed_early(t, held, col == "memory state") if col != "memory_out" else None))
        if first is not None and f < first:
            away, aside = float(np.linalg.norm(S[f, :3] - S[first, :3])), float(np.linalg.norm(S[f, :2] - S[first, :2]))
            found.append((THERE, lambda col, t: at_it_early(t, away, aside)))
        if r is not last and re.search(r"\b(?:close|shut)\b", r["instruction"] or "", re.I) and any(door_shut(t) for _, t in said):
            if view_change(*(frames.jpeg(x["image_shard"], x["image_offset"], x["image_size"]) for x in (r, last))) > SAME_VIEW:
                found.append((DOOR, lambda col, t: door_shut(t)))
        if j.partly(f, rate):
            found.append((CLOSES, lambda col, t: held_early(t, HALF_WAY, V.held_claims, True)))
        elif j.opens(f):
            found.append((OPENS, lambda col, t: freed_early(t)))
        for what, reads in found:
            if hit := next(((col, x) for col, t in said if (x := reads(col, t))), None):
                flag(r, hit[0], what, hit[1], "", 0)

    frames = V.Frames(V.store(source, root) / "frames")
    beside = path.with_name(repair.FLIPPED)              # the steps whose text a repair left wrong (reason_repair)
    flipped = json.loads(beside.read_text()) if beside.exists() else {}
    said_ = {(str(x["episode_index"]), str(x["frame"])): x["think_raw"] for x in pq.read_table(path, columns=["episode_index", "frame", "think_raw"]).to_pylist()} if flipped else {}
    for r in rows:
        at = str(r["episode_index"]), str(r["frame"])
        if r["is_task"] and r["think"] and said_.get(at) and flipped.get(at[0], {}).get(at[1]) == said_[at]:
            flag(r, "think", FLIPS, r["think"], "", 0)
    said = {e["episode"]: " ".join(e.get("instructions") or []) for e in pq.read_table(V.store(source, root) / "meta" / "episodes.parquet").to_pylist() if e["episode"] in by}
    sets = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        allowed = f"{r['instruction']} {said.get(r['episode_index'], '')}"           # every phrasing, as the request's check does
        for col in ("think", "motion", "memory_out", "subtask") if r["is_task"] else ("motion",):
            if x := V.odd_words(r[col], allowed):
                flag(r, col, "not plain words", x, "", 0)
    for rs in by.values():
        by_hand(rs)
    for e, m, rate, S, A, wide, _ in loaded(V, source, root, by, {r["image_shard"] for r in rows}):
        rs = sorted((r for r in by[e] if r["frame"] < len(S)), key=lambda r: r["frame"])
        if two:
            arms = {side: ArmJaws(V, S[:, k:k + 7], A[:, k:k + 7]) for side, k in zip(V.SIDES, (0, 7))}
            tasks = [r["frame"] for r in rs if r["is_task"]]
            closes, full = ({side: f(arm) for side, arm in arms.items()} for f in (first_close, full_until))
            for r in rs:
                f = r["frame"]
                jaws = {side: arm.at(f) for side, arm in arms.items()}
                undone(r, not_begun([S[:, k:k + 7] for k in (0, 7)], f, "joint"))
                early(r, {side: at_start(S[:, k:k + 7], "joint", closes[side], f, full=full[side]) for side, k in zip(V.SIDES, (0, 7))}, [side for side in V.SIDES if f < shut_until(arms[side])])
                count["rows"] += 1
                count["steps"] += bool(r["is_task"])
                count["steps checked"] += bool(r["is_task"]) and any(jaws.values())
                before = max((x for x in tasks if x < f), default=0)
                for col, text in texts(r):
                    for side, arm in arms.items():
                        for what, x in agrees(col, against_arm(text, side, jaws[side], arm.opened(before - 2, f), V.arm_claims)):
                            flag(r, col, what, x, f"{side}: {jaws[side]}", arm.o[f])
                    # "Dropped the marker in the box.", with no arm named: one of them must have opened since the step before
                    said = next((x for x in sentences(text) if _LET_GO.search(x) and not _WISH.search(x)), None) if col == "memory_out" else None
                    if said and "held" in jaws.values() and not any(arm.opened(before - 2, f) for arm in arms.values()):
                        flag(r, col, "released, not opened", said, " | ".join(f"{s}: {j}" for s, j in jaws.items()), 0)
            continue
        j = Jaws(V, S, S[:, 6] / wide, in_force(A), wide, robot)
        kind, o = j.kind, j.o
        if not j.known:
            count["rows of episodes with unknown jaw units"] += len(by[e])
            continue
        if kind == "joint":
            for k, x in enumerate((*j.gaps(), len(o))):
                sets[m.get("stats_key") or source][k] += x
        close, mine, stays = first_close(j), [r for r in rs if r["is_task"]], []
        from reason_ask import way_back
        back = way_back(j, S) if kind == "joint" else None
        over, let = done_holding(j, S, back), last_release(j, S)
        tasks = [r["frame"] for r in mine]
        for f, x in called_shut(mine, let).items() if kind == "joint" else ():
            flag(mine[tasks.index(f)], "memory state", SHUT_IN, x, "", o[f])
        if kind == "joint" and (over_at := goes_on(j, mine, rate)):
            flag(over_at, "subtask", GOES_ON, over_at["subtask"], "held later", o[over_at["frame"]])
        for waiting, k in itertools.groupby(range(len(mine)), key=lambda k: kind == "eef" and bool(_WAITS.search(mine[k]["subtask"] or ""))):
            k = list(k)
            for a in waits(S, [(tasks[i], tasks[i + 1] if i + 1 < len(tasks) else len(S) - 1) for i in k]) if waiting else ():
                r = mine[tasks.index(a)]
                flag(r, "subtask", WAITS, r["subtask"], "", 0)
        for r in rs:
            f = r["frame"]
            if r["is_task"]:
                before = max((x for x in tasks if x < f), default=None)
                still = before is not None and shut_since(j, before, f, SOON_S * rate)
                opens, slim = j.now(f)["z"] if still else 0, bool(o[f] < EMPTY)
                near = j.at(f) != "held" if opens == len(S) else far(S[opens], S[f], kind) < AT_REST[kind]     # they never open: only sure where they hold
                new = released_early(r, slim, slim and robot not in ONLY_OPEN_OR_SHUT, near, V.held_claims, [t for _, t in stays]) if still else []
                stays = [x for x in stays if still and x[1] in (r["memory_out"] or "")]         # wrong for as long as the jaws stay shut
                for x in new:
                    flag(r, x[0], RELEASED, x[1], j.at(f) or "closed", o[f])
                for x in stays:
                    if x not in new:
                        flag(r, x[0], CARRIED, x[1], j.at(f) or "closed", o[f])
                stays += [x for x in new if x[0] != "think" and x not in stays]
            early(r, {"": at_start(S, kind, close, f, robot in DRIVES, full_until(j))}, [""] if f < shut_until(j) else [])
            undone(r, not_begun([S], f, kind, wide), robot in DRIVES)
            if back_at_rest(j, S, f, back) or far_off(j, S, f) or gone_to_rest(S, f, let):
                rested(r)
            if kind == "joint" and r["is_task"]:
                if np.ptp(o) < NO_MOVE:
                    flag(r, "think", STILL_JAWS, r["think"], "", o[f])
                then_ = next((x for x in tasks if x > f), len(S) - 1)
                if _MOVE_CLEAR.search(r["subtask"] or "") and r.get("moves") and (all(x in ("stop", "end") for x in r["moves"]) or max(far(S[k], S[f], "joint") for k in range(f, then_ + 1)) < NO_WAY):
                    flag(r, "subtask", CLEAR_STILL, r["subtask"], "", o[f])
                before = max((x for x in tasks if x < f), default=None)
                if before is not None and opened_by(j, before, f) <= OPENED < o[f:].max() - o[f] and not _TAKES.search(r["subtask"] or "") and (x := put_down(r["memory_in"], r["memory_out"])):
                    flag(r, "memory state", UNOPENED, x, "", o[f])
                if c := holds_on(j, f):
                    was = next((x for x in reversed(mine) if x["frame"] < c["a"]), None)
                    then = put_in(was["memory_out"]) if was else {}
                    apart = was is None or any(was["frame"] <= x["z"] <= c["a"] for x in j.cs if x["held"] is not False and x is not c)      # something was let go in between, and may be there
                    if not apart and (new := [x for n, x in put_in(r["memory_out"]).items() if n not in then]):
                        flag(r, "memory state", IN_HELD, new[0], "held", o[f])
            if let is not None and f >= let and r["is_task"]:
                after_release(r, S, j, f, let, rate)
            if over is not None and f >= over and j.at(f) not in ("open", "empty"):            # those are read below
                for col, text in texts(r):
                    if col != "memory_out" and (x := next((x for x in sentences(text) if V.held_claims(x) and not not_the_hand(x, col == "memory state") and not _MAYBE.search(x)), None)):
                        flag(r, col, AFTER, x, j.at(f) or "closing", o[f])
            jaws, now = j.at(f), j.now(f)
            if robot in DRIVES and r["is_task"]:
                by_hand_pose(r, j, S, f, rs[-1])
            if (way := j.closes(f, rate)) and not (j.slow and o[f] < HALF_OPEN):
                for col, text in texts(r):
                    if col != "subtask" and (x := held_early(text, way, V.held_claims, j.slow)):
                        flag(r, col, CLOSES, x, way, o[f])
            if jaws is None and kind == "eef" and now and now["a"] and f <= now["settle"] + 1 and o[now["a"] - 1] >= j.wide:
                jaws = "closing"                             # nothing can be lifted yet, whatever they close on
            count["rows"] += 1
            count["steps"] += bool(r["is_task"])
            count[f"jaws {jaws or 'not sure'}"] += 1
            # the label prompt said "open (nothing held in this frame)" here until 26 December
            count["called open, but stopped on something wide"] += bool(j.on is not None and j.on[f] and in_force(A)[f] >= 0.5)
            if jaws is None:
                continue
            count["steps checked"] += bool(r["is_task"])
            gone = [c for c in j.cs if c["z"] <= f and c["held"] is not False]
            moved = max(far(S[k], S[now["settle"]], kind) for k in range(now["settle"], f + 1)) if jaws == "held" else None
            rise = risen(S, now, f) if kind == "eef" else None
            since = (f - gone[-1]["z"]) / rate if gone else None
            for col, text in texts(r):
                for what, x in agrees(col, against(text, jaws, moved, since if col == "think" else None, kind, V.held_claims, rise)):
                    flag(r, col, what, x, jaws, o[f])
    # A wrong sentence of the memory is read by every step that still has it, also where the jaws no longer speak against it
    for x in [x for x in out if x["column"].startswith("memory") and x["kind"] not in (ODD, EARLY, RESTED, PLACED, THERE, DOOR, RELEASED, CARRIED, BY_HAND, CLOSES, UNDONE, STILL_THERE, AGAIN, OPENS, IN_HELD, SHUT_IN, UNOPENED) and serious(x)]:
        for r in sorted((r for r in by[x["episode"]] if r["is_task"] and r["frame"] > x["frame"]), key=lambda r: r["frame"]):
            if x["sentence"] not in (r["memory_out"] or ""):
                break
            flag(r, x["column"], CARRIED, x["sentence"], "", 0)
    flagged = {(x["episode"], x["frame"]) for x in out if x["column"] == "think" and not x["kind"].endswith("cleaner's words")}
    count["steps with a flagged think"] = len(flagged)
    for key, x in sorted(sets.items()):
        if upside_down(key, *x):
            count[f"UPSIDE DOWN? look at {key}: rows narrower than the command"] = x[0]
    count["episodes"], count["episodes with a flagged think"] = len(by), len({e for e, _ in flagged})
    return out


ODD = "not plain words"
CARRIED = "memory of a wrong step"
FLIPS = "left wrong by a repair"
EARLY = "reached, arm at its start"             # the arm may be there a moment later, so the memories after it are not wrong, and it says nothing of the episode's other steps
RESTED = "above or reached, arm at rest"        # or still far from it (far_off)
AFTER = "held, after the last release"
PLACED = "in its place, hand still high above"
THERE = "at the object, hand still far off"
DOOR = "door shut, view not as at the end"
RELEASED = "released, jaws still shut"
WAITS = "waits, but the arm moves"              # like EARLY, it says nothing of the other steps
BY_HAND = "read by a person"
STILL_THERE = "let go or clear, arm still there"  # true once the arm moves off, so it says nothing of the other steps
AGAIN = "to take, place or let go, after the last release"
REPEATS = "a plan step again, after the last release"
STILL_JAWS = "jaws that never move"             # the readings say nothing in the whole episode
CLEAR_STILL = "to move clear, and the arm stays still"
UNOPENED = "put down, jaws have not opened"
GOES_ON = "called over, and the jaws take more"
SHUT_IN = "drawer shut, and a thing goes in"
IN_HELD = "in its place, jaws still at its width"
CLOSES = "held, jaws still closing"             # a moment later it is true, so it says nothing of the other steps
OPENS = "released, jaws still opening"           # nor this
UNDONE = "progress, arm at its start"
ALONE = (CLOSES, ODD, CARRIED, FLIPS, EARLY, RESTED, WAITS, BY_HAND, PLACED, THERE, DOOR, STILL_THERE, AGAIN, OPENS, REPEATS, STILL_JAWS, CLEAR_STILL, IN_HELD, SHUT_IN, UNOPENED)              # kinds that do not count toward dropping an episode whole
SERIOUS = (CLOSES, UNDONE, CARRIED, EARLY, RESTED, AFTER, PLACED, THERE, DOOR, RELEASED, WAITS, BY_HAND, STILL_THERE, AGAIN, OPENS, REPEATS, STILL_JAWS, CLEAR_STILL, IN_HELD, SHUT_IN, UNOPENED, GOES_ON, "lifted too early", "held, jaws empty", "empty, jaws hold", "shut, said open", "open, said shut", "released, not opened")


def serious(x: dict) -> bool:
    """A flag whose step loses its reasoning: a text of a task step (its think, subtask, memory or motion) of the SERIOUS kinds, or of one YAM arm that
    holds something while its jaws are open; or words that no label may have."""
    return x["task"] and (x["kind"] in (ODD, FLIPS) or x["kind"] in SERIOUS or x["kind"] == "held, jaws open" and ": " in x["jaws"])


def too_many(listed: dict, steps: dict) -> str | None:
    """Why a drop list is not to be written without a look at it: more than ALARM of the labelled episodes would go whole."""
    whole = sum(len(fs) == len(steps[int(e)]) and not any(x.get("kind") == STILL_JAWS for x in fs.values()) for e, fs in listed.items())            # those are left out by choice
    return f"{whole} of {len(steps)} episodes would lose all their reasoning" if whole > ALARM * len(steps) else None


def gone_whole(wrong: int, steps: int) -> bool:
    """Does an episode with so many contradicted steps lose all its reasoning?"""
    if steps > LONG:
        return wrong >= MANY and wrong >= SHARE * steps
    return wrong >= MANY or wrong > 0 and wrong >= MOST * steps


def drop_list(flags: list[dict], steps: dict | None = None) -> dict:
    """The flags as the DROPPED file of reason_ends: {episode: {frame: {"kind", "says"}}}. steps (check's): with them, an episode whose texts go
    against the sensors on too many steps (gone_whole) is listed whole."""
    out, hit, never = {}, collections.defaultdict(set), {x["episode"] for x in flags if x["kind"] in (UNDONE, GOES_ON)}
    for x in sorted(filter(serious, flags), key=lambda x: (x["episode"], x["frame"], x["kind"] in ALONE)):
        kind = "open, jaws hold" if x["kind"] == "shut, said open" and x["jaws"].endswith("held") else x["kind"]
        out.setdefault(str(x["episode"]), {}).setdefault(str(x["frame"]), {"kind": kind, "says": x["sentence"]})
        if x["kind"] not in ALONE:
            hit[x["episode"]].add(x["frame"])
    for e, frames in hit.items():
        thinks = (steps or {}).get(e) or {}
        if gone_whole(len(frames), len(thinks)) or e in never:
            for f, think in thinks.items():
                out[str(e)].setdefault(str(f), {"kind": "episode with other wrong steps", "says": think})
            out[str(e)] = dict(sorted(out[str(e)].items(), key=lambda x: int(x[0])))
    return out


CLOTH = "cloth task"


def cloth_steps(V, source: str, root, path: Path, ask: bool, write: bool) -> dict:
    """{episode: {frame: {"kind": CLOTH}}} of every task step of a two-arm source's cloth tasks, {} where they are used. Once asked for with --drops, the
    folder keeps the choice (reason_v2.held_out). They have no sentence (`says`): labels made anew are left out too."""
    import pyarrow.parquet as pq
    import reason_cloth as cloth
    if not (ask or (path.parent / cloth.HELD).exists()):
        return {}
    robot = json.load(open(V.store(source, root) / "meta" / "info.json"))["embodiment"]
    if not (V.held_out(path.parent, robot, ask and write) or ask and V.profile_for(robot)["moves"] == "two_arms"):
        return {}
    out = {}
    for r in pq.read_table(path, columns=["episode_index", "frame", "is_task", "instruction"]).to_pylist():
        if r["is_task"] and cloth.task(r["instruction"]):
            out.setdefault(str(r["episode_index"]), {})[str(r["frame"])] = {"kind": CLOTH}
    return out


def main():
    import reason_ends as ends
    import reason_v2 as V
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--run", default="off")
    ap.add_argument("--out", type=Path, help="the flags, as JSON")
    ap.add_argument("--drops", action="store_true", help="write dropped_steps.json beside each label file")
    ap.add_argument("--no-cloth", action="store_true", help="also list every step of the two-arm sources' cloth tasks (reason_cloth.py), so that they give no reasoning; with --drops it is kept for later lists")
    ap.add_argument("--allow-many", action="store_true", help=f"write the list even where more than {ALARM:.0%} of a source's episodes go whole")
    args = ap.parse_args()
    found, refused = [], []
    for s in args.sources.split(","):
        count = collections.Counter()
        path = V.out_root(args.root) / s / f"label-{args.run}" / "reasoning.parquet"
        steps = {}
        flags = check(V, s, args.root, path, count, steps)
        found, listed = found + flags, drop_list(flags, steps)
        count["steps to drop"] = sum(map(len, listed.values()))
        count["steps to drop for themselves"] = sum(map(len, drop_list(flags).values()))
        count["episodes dropped whole"] = sum(len(fs) == len(steps[int(e)]) for e, fs in listed.items())
        out = cloth_steps(V, s, args.root, path, args.no_cloth, args.drops)
        why = too_many({e: fs for e, fs in listed.items() if e not in out}, {e: x for e, x in steps.items() if str(e) not in out})       # of the tasks that stay
        if out:
            listed = {**listed, **out}
            count["episodes of cloth tasks left out"] = len(out)
        print(json.dumps({"source": s, **dict(sorted(count.items()))}), flush=True)
        if not args.drops:
            continue
        at = path.with_name(ends.DROPPED)
        if why and not args.allow_many:
            if at.exists() and not ends.refused(path):                      # made by other rules: it must not pass for this one
                at.replace(at.with_name(f"before-{ends.DROPPED}"))
            V.atomic_write_json(at, {"refused": why})                       # without a list the loader would take every step
            refused.append(f"{s}: {why}; no list written, an older one set aside, and the loader takes no reasoning of this source")
        else:
            V.atomic_write_json(at, {"rules": ends.DROP_RULES, "labels": ends.file_hash(path), **listed})
    if args.out:
        args.out.write_text(json.dumps(found))
    if refused:
        raise SystemExit("\n".join(refused) + "\nLook at the flags (--out), or add --allow-many")


if __name__ == "__main__":
    main()
