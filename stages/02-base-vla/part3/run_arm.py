"""One arm of the paired check of V2.md, section 5k: train.py as it is, but nothing is saved.

A short run needs no checkpoint, and the 36 GB file train.py writes at its end does not fit on a shared disk.
Everything else (draws, losses, validation, log) is train.py's own.
  python run_arm.py <train.py's flags>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train as T  # noqa: E402

if "--smoke" in sys.argv:
    raise SystemExit("no --smoke here: it writes made-up data into the data root")
T.save_checkpoint = lambda path, obj: print(f"not saved: {Path(path).name}", flush=True)
T.main()
