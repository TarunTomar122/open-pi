"""Whose episodes these are. A policy server's /info says what it serves; run.py keeps that beside the episodes (run.json) and
worker.py stamps every line with it, so one model's score is never printed as another's. Standard library only: run.py and
every simulator's own Python read it.

A file name, a step and "raw" or "EMA" are the same for the two arms of an A/B test, so the run's name, the settings that change
a chunk, and a digest of the weights in the model's memory (suite_server.py) are compared too, and for each robot everything
the client and the scaling depend on.
"""
from __future__ import annotations

import hashlib
import json

FORMAT = 1                # run.json's "identity"; absent in a folder from before 26 December, whose lines have no stamp
SERVED = ("policy", "run_id", "step", "weights", "ckpt", "ckpt_bytes", "weights_digest", "flow_steps", "precision", "action_scale",
          "state_clip", "action_clip", "served_tags", "reasoning", "quality")


def of(info: dict) -> dict:
    """The part of /info that makes the policy. What a server does not say (a reference policy) is None."""
    return {k: info.get(k) for k in SERVED}


def stamp(info: dict, robot: str) -> str:
    """One word for the policy as this robot meets it. info: /info, or run.json's {**info, "robots": ...}."""
    return hashlib.sha256(json.dumps([of(info), info["robots"].get(robot)], sort_keys=True).encode()).hexdigest()[:16]


def differences(there: dict, here: dict) -> list[str]:
    """What two servers differ in, by name; of the robots, those that both have."""
    out = [f"{k}: {there.get(k)} there, {here.get(k)} here" for k in SERVED if there.get(k) != here.get(k)]
    for r in sorted(set(there["robots"]) & set(here["robots"])):
        a, b = there["robots"][r], here["robots"][r]
        out += [f"{r} {k}: {a.get(k)} there, {b.get(k)} here" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return out
