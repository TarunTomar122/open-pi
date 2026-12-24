"""Test-time action ensembling for the SimplerEnv client (sim_client.py --ensemble).

The policy predicts a chunk of 8 actions. Instead of executing the first few and asking again,
the client asks every step (or every k steps, --query-every) and keeps each chunk. Each chunk made
at step t0 holds a prediction for every step t0 ... t0 + 7, so at step t up to 8 chunks predict
the same action. The ensemble blends those candidates into the one action that is executed.

Candidates: the prediction for step t from each stored chunk that covers t, the newest `horizon`
chunks only, oldest first. The newest is the chunk of the latest query.

Arm (dims 0-5: x y z change in metres, roll pitch yaw change in radians, the units the server
returns as chunk_raw). The similarity of a candidate is its cosine to the newest candidate on
these 6 numbers. CogACT and VOTE put the whole 7-number action into the cosine. The gripper is
left out here, because its 0 ... 1 opening is about 100 times the size of a step's motion
(about 0.01) and would make every cosine about 1, whatever the arm does.

  adaptive  CogACT's adaptive ensemble (Li et al. 2024, arXiv 2411.19650, section 3.4, eq. 4-5;
            code: microsoft/CogACT sim_cogact/adaptive_ensemble.py, AdaptiveEnsembler):
                w_k = exp(alpha * cos(a_t|o_t, a_t|o_{t-k})),  a_t = sum_k w_k a_k / sum_k w_k
            The newest prediction is a candidate too (its cosine is 1). CogACT's defaults
            (sim_cogact/cogact_policy.py): alpha = 0.1 and, for WidowX/Bridge, a window of 7
            chunks counting the newest (action_ensemble_horizon = 7; 2 on the Google robot).
            At alpha = 0.1 the weights differ by at most a factor of exp(0.2) = 1.22, so this is
            close to a plain average over the window.
  vote      VOTE's ensemble voting (Lin et al. 2025, arXiv 2507.05116, section 3.3, eq. 8-10):
            split the candidates into M (cosine to the newest > tau) and N (cosine <= tau); each
            candidate is one vote; the action is the mean of M if |M| > |N|, else the mean of N.
            The newest is always in M. A tie goes to N, as eq. 8 writes it ("otherwise").
            VOTE's defaults: tau = 0.5, a window of 8 (K + 1 = 8, the newest counted).

Gripper (dim 6): a binary decision, never averaged. Each candidate votes open (> 0.5, as
sim_eval.actions_to_simpler thresholds it) or closed; the majority wins and a tie goes to the
newest candidate. The same rule for both methods. (CogACT averages the 0 ... 1 opening with the
weights above and thresholds the mean at 0.5; at alpha = 0.1 that is almost this vote.)

Hysteresis (sim_client.py --gripper-hysteresis LO HI, off by default; with or without an ensemble):
the gripper number is an opening, 0 closed ... 1 open, in the dataset, the policy's output and the
simulator's state alike. Without hysteresis every step thresholds it at 0.5, so a value that hovers
there opens and closes the gripper again and again. With it the gripper closes only below LO, opens
only above HI and otherwise keeps its last state. The value it reads is the executed prediction's
opening (no ensemble), the newest candidate's opening (gripper "newest"), or the share of the
candidates that vote open (gripper "vote"). An episode starts from the opening the simulator reports.

There is no "first action of each new chunk, unblended" mode: that is open-loop 1-step
replanning, the known-bad baseline. The ensembler needs at least 2 candidates per step to blend
(horizon >= 2 and query_every <= 4 for 8-action chunks).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

METHODS = ("none", "adaptive", "vote")
DEFAULTS = {  # method: (horizon, alpha, tau), from the papers' WidowX settings above
    "adaptive": dict(horizon=7, alpha=0.1, tau=None),
    "vote": dict(horizon=8, alpha=None, tau=0.5),
}
GRIPPER_RULE = "majority of the candidates (open if > 0.5), a tie goes to the newest"
GRIPPER_RULES = {"vote": GRIPPER_RULE, "newest": "the newest candidate's (open if > 0.5)"}
ARM = slice(0, 6)
EPS = 1e-7    # as CogACT's AdaptiveEnsembler


def check(method: str, query_every: int, horizon: int, chunk: int = 8):
    """Refuse settings that would blend fewer than 2 predictions per step."""
    if method not in METHODS:
        raise ValueError(f"ensemble {method!r}: one of {METHODS}")
    if method == "none":
        return
    if horizon < 2:
        raise ValueError(f"ensemble horizon {horizon}: at least 2 chunks, or nothing is blended")
    if not 1 <= query_every <= chunk // 2:
        raise ValueError(f"query every {query_every} steps: 1 to {chunk // 2}, so that at least 2 chunks of "
                         f"{chunk} cover every step")


def cosine_to_newest(arm: np.ndarray) -> np.ndarray:
    """Cosine of each row to the last row (CogACT's formula, eps in the denominator)."""
    ref = arm[-1]
    return (arm @ ref) / (np.linalg.norm(arm, axis=1) * np.linalg.norm(ref) + EPS)


def blend(cands: np.ndarray, method: str, alpha: float | None = None, tau: float | None = None,
          gripper: str = "vote"):
    """One action [7] from the candidates [n, 7] for one step (oldest first, newest last), and
    what was done: the arm weights over the candidates, the opening the gripper decision reads
    (gripper_value, for Hysteresis) and, for vote, whether M won."""
    cands = np.asarray(cands, np.float64)
    n = len(cands)
    cos = cosine_to_newest(cands[:, ARM])
    info = {"n": n}
    if method == "adaptive":
        w = np.exp(alpha * cos)
        w /= w.sum()
    elif method == "vote":
        m = cos > tau
        keep = m if m.sum() > n - m.sum() else ~m
        w = keep / keep.sum()
        info["newest_set_won"] = bool(keep[-1])
    else:
        raise ValueError(method)
    out = np.empty(7)
    out[ARM] = w @ cands[:, ARM]
    opens = cands[:, 6] > 0.5
    k = int(opens.sum())
    out[6] = 1.0 if 2 * k > n else 0.0 if 2 * k < n else float(opens[-1])
    info["gripper_value"] = k / n
    if gripper == "newest":      # no lag: a close or release acts on the step the newest chunk asks for it
        out[6] = float(opens[-1])
        info["gripper_value"] = float(cands[-1, 6])
    elif gripper != "vote":
        raise ValueError(gripper)
    info["weights"] = w
    return out, info


@dataclass
class Hysteresis:
    """The gripper's state over one episode: closes below lo, opens above hi, else stays as it is."""
    lo: float
    hi: float
    open: bool = True

    def __post_init__(self):
        if not 0 < self.lo <= self.hi < 1:
            raise ValueError(f"gripper hysteresis {self.lo:g} {self.hi:g}: needs 0 < LO <= HI < 1 (0 closed, 1 open)")

    def reset(self, opening: float):
        """Start from the measured opening (0 closed ... 1 open)."""
        self.open = bool(opening > 0.5)

    def step(self, value: float) -> float:
        """The opening to execute for this step, 1.0 open or 0.0 closed."""
        if value < self.lo:
            self.open = False
        elif value > self.hi:
            self.open = True
        return float(self.open)


@dataclass
class Ensembler:
    """The chunks of one episode, and the blended action for any step."""
    method: str
    horizon: int
    alpha: float | None = None
    tau: float | None = None
    chunk: int = 8
    gripper: str = "vote"         # vote (the default) or newest (GRIPPER_RULES)
    chunks: list = field(default_factory=list)      # (query step, chunk [8, 7]), oldest first

    def reset(self):
        self.chunks.clear()

    def add(self, step: int, chunk_raw: np.ndarray):
        if self.chunks and step <= self.chunks[-1][0]:
            raise ValueError(f"chunk at step {step} after one at step {self.chunks[-1][0]}")
        self.chunks.append((step, np.asarray(chunk_raw, np.float64)))
        # Older chunks that can no longer be a candidate for this or any later step.
        self.chunks = [(s, c) for s, c in self.chunks if step - s < self.chunk][-self.horizon:]

    def candidates(self, step: int) -> np.ndarray:
        got = [c[step - s] for s, c in self.chunks if 0 <= step - s < len(c)][-self.horizon:]
        if not got:
            raise ValueError(f"no chunk covers step {step}")
        return np.stack(got)

    def act(self, step: int):
        return blend(self.candidates(step), self.method, self.alpha, self.tau, self.gripper)
