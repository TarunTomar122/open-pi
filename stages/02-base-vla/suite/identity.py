"""Whose episodes these are. A policy server's /info says what it serves; run.py keeps that beside the episodes (run.json) and
worker.py stamps every line with it, so one model's score is never printed as another's. Standard library only: run.py and
every simulator's own Python read it.

A file name, a step and "raw" or "EMA" are the same for the two arms of an A/B test, so the run's name, the settings that change
a chunk, and a digest of the weights in the model's memory (suite_server.py) are compared too, and for each robot everything
the client and the scaling depend on.

The code counts as well: the same weights behind other code are another policy. The server hashes the files that turn a call
into a chunk (server_files), the client those that turn a chunk into an episode (client_files; of the simulators, only a robot's
own). A comment counts like any other change: run.py go --force-code goes on all the same. run.json then keeps both versions
("code", the present one last), and the stamp of a line says which one played it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMAT = 2                # run.json's "identity"; 1 did not know the code, and a folder from before 26 December has none
SERVED = ("policy", "run_id", "step", "weights", "ckpt", "ckpt_bytes", "weights_digest", "flow_steps", "precision", "action_scale",
          "state_clip", "action_clip", "served_tags", "reasoning", "quality", "server_code")
# from the suite's folder and from --model-dir: the prompt, the pictures, the model, its sampling, the scaling and the way back
SUITE_FILES = ("suite_server.py", "serving.py", "suite_common.py")
MODEL_FILES = ("sim_server.py", "vla.py", "v2.py", "batches.py", "fast_lm.py", "video_encoder.py", "../00-set-the-table/pilot.py",
               "../00-set-the-table/data/common.py", "../00-set-the-table/data/loader.py", "../00-set-the-table/data/reason_format.py",
               "../01-noise-into-motion/policy/model.py", "../06-v2-data/v2_frames.py", "../06-v2-data/load_options.py", "../06-v2-data/so100_calib.py",
               "../06-v2-data/sources.py", "../06-v2-data/convert.py", "../00-set-the-table/data/reason_v2.py")
CLIENT_FILES = ("worker.py", "suite_common.py")
ROBOT_FILES = {"widowx": ("sim_widowx.py",), "google_robot": ("sim_google.py",), "franka": ("sim_franka.py", "franka_desk.py"), "yam": ("sim_yam.py",)}


def word(x) -> str:
    return hashlib.sha256(x if isinstance(x, bytes) else json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def server_files(model_dir) -> dict:
    """file -> hash, of those that are there (a v1 checkout has no v2.py). The server calls it once, when it starts."""
    fs = [HERE / f for f in SUITE_FILES] + [Path(model_dir) / f for f in MODEL_FILES]
    return {f.name: word(f.read_bytes()) for f in fs if f.exists()}


def client_files() -> dict:
    return {f: word((HERE / f).read_bytes()) for f in CLIENT_FILES + sum(ROBOT_FILES.values(), ())}


def of(info: dict) -> dict:
    """The part of /info that makes the policy. What a server does not say (a reference policy) is None."""
    return {k: info.get(k) for k in SERVED}


def version(info: dict, since: str = "") -> dict:
    """The code as it is now: the server's by its /info, the client's from this folder."""
    return dict(since=since, server_code=info.get("server_code"), server_files=info.get("server_files") or {}, client_files=client_files())


def stamp(info: dict, robot: str, client: dict) -> str:
    """One word for the policy as this robot meets it. info: /info, or run.json's {**info, "robots": ...}; client: client_files()."""
    mine = CLIENT_FILES + ROBOT_FILES.get(robot, ())
    return word([of(info), info["robots"].get(robot), {f: client.get(f) for f in mine}])


def stamps(meta: dict, robot: str) -> list[str]:
    """The stamps that run.json allows a line of this robot, one for each version of the code; the last is the present one's."""
    return [stamp({**meta["info"], "robots": meta["robots"], "server_code": v["server_code"]}, robot, v["client_files"]) for v in meta["code"]]


def differences(there: dict, here: dict) -> list[str]:
    """What two servers differ in, by name, other than their code; of the robots, those that both have."""
    out = [f"{k}: {there.get(k)} there, {here.get(k)} here" for k in SERVED if k != "server_code" and there.get(k) != here.get(k)]
    for r in sorted(set(there["robots"]) & set(here["robots"])):
        a, b = there["robots"][r], here["robots"][r]
        out += [f"{r} {k}: {a.get(k)} there, {b.get(k)} here" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return out


def code_differences(there: dict, here: dict, robots) -> list[str]:
    """The files that two versions of the code differ in, as far as they touch these robots."""
    unlike = lambda k, only=None: [f for f in sorted(set(there[k]) | set(here[k])) if there[k].get(f) != here[k].get(f) and (only is None or f in only)]
    out = []
    if robots and there["server_code"] != here["server_code"]:
        files = unlike("server_files") if there["server_files"] and here["server_files"] else []
        out.append(f"the server's {', '.join(files) or 'code'} ({there['server_code'] or 'not said'} there, {here['server_code'] or 'not said'} here)")
    mine = unlike("client_files", CLIENT_FILES + sum((ROBOT_FILES.get(r, ()) for r in robots), ())) if robots else []
    return out + ([f"the client's {', '.join(mine)}"] if mine else [])
