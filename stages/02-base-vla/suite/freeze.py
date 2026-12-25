"""Write episodes.json, the frozen episode list. Run once; test_suite.py checks that the lists the simulators
define still give the same file, and every report carries its hash.

  python freeze.py            # refuses if the file exists with other content
  python freeze.py --write
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODULES = [m for m in ("sim_widowx", "sim_google", "sim_franka", "sim_yam") if (HERE / f"{m}.py").exists()]


def build() -> dict:
    eps = [e for m in MODULES for e in importlib.import_module(m).episodes()]
    ids = [e["id"] for e in eps]
    assert len(ids) == len(set(ids)), "two episodes with one id"
    return dict(format="open-pi suite episodes 1", episodes=eps)


def text(d: dict) -> str:
    return '{"format": %s,\n"episodes": [\n' % json.dumps(d["format"]) + ",\n".join(json.dumps(e) for e in d["episodes"]) + "\n]}\n"


def digest(path: Path = HERE / "episodes.json") -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    t, f = text(build()), HERE / "episodes.json"
    if "--write" in sys.argv:
        f.write_text(t)
    elif not f.exists() or f.read_text() != t:
        sys.exit("episodes.json is not what the simulators' lists give (freeze.py --write to replace it)")
    from collections import Counter
    print(digest()[:12], dict(Counter((e["robot"], e["task"]) for e in build()["episodes"])))
