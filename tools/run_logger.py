"""Write a training run in the format of tools/RUN_FORMAT.md and publish it now and then.

Use it from one process only (rank 0). It needs nothing outside the standard library.

    from tools.run_logger import RunLogger

    log = RunLogger("outputs/run-page", run_id="s1-tiny-2026-12-22", total_steps=60000, info={
        "stage": 1, "stage_name": "Turning noise into motion", "title": "Tiny policy on Bridge",
        "model": "Tiny flow-matching policy", "params": "about 36M", "cards": 1, "card": "48 GB card",
        "batch_size": 256, "losses": [{"key": "flow", "label": "Flow matching"}],
        "architecture": "tiny", "highlight": ["image", "transformer"], "notes": "...",
    })
    log.log(step, loss={"flow": 0.42}, lr=3e-4)       # every few hundred steps
    log.log(step, val={"flow": 0.45})                  # after a validation pass
    folder = log.sample_dir(step)                      # save pictures and clips here
    log.add_checkpoint(step, examples=[...], rollouts=[...])
    log.close("done")                                  # or "failed"; publishes once more

Publishing runs tools/publish_run.sh in the background every few hours. Its output goes
to publish.log next to the runs/ folder. A failed publish never stops training.
"""
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

PUBLISH_SCRIPT = Path(__file__).resolve().parent / "publish_run.sh"


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def _iso(t):
    return t.isoformat().replace("+00:00", "Z")


def _write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


class RunLogger:
    def __init__(self, out, run_id, total_steps, info, publish_every_hours=3.0, publish=True):
        self.out = Path(out)
        self.run_id = run_id
        self.total_steps = int(total_steps)
        self.dir = self.out / "runs" / run_id
        (self.dir / "samples").mkdir(parents=True, exist_ok=True)
        self.publish_every = publish_every_hours * 3600
        self.publish_on = publish
        self._proc = None
        self._last_publish = time.time()  # the first publish waits one interval
        self._t0 = time.time()
        self._step0 = None

        run_path = self.dir / "run.json"
        resuming = run_path.exists()
        if resuming:  # keep the original start time
            run = json.loads(run_path.read_text())
        else:
            run = {"started": _iso(_now())}
        run.update(info)
        run.update({"id": run_id, "total_steps": self.total_steps, "fake": False})
        _write_json(run_path, run)

        idx = self.dir / "samples" / "index.json"
        self._samples = json.loads(idx.read_text()) if idx.exists() else {"checkpoints": []}
        metrics = self.dir / "metrics.jsonl"
        self._metrics = open(metrics, "a", buffering=1)
        if resuming and self._metrics.tell():
            with metrics.open("rb") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    self._metrics.write("\n")
        self.status(self._last_step() if resuming else 0, "training")

    def _last_step(self):
        last = 0
        try:
            with open(self.dir / "metrics.jsonl") as f:
                for line in f:
                    try:
                        last = max(last, int(json.loads(line)["step"]))
                    except (ValueError, KeyError):
                        pass
        except OSError:
            pass
        return last

    def log(self, step, loss=None, val=None, eval=None, lr=None, **extra):
        """Append one line to metrics.jsonl and update status.json."""
        row = {"step": int(step), "time": _iso(_now())}
        for key, value in (("loss", loss), ("val", val), ("eval", eval), ("lr", lr)):
            if value is not None:
                row[key] = value
        row.update(extra)
        self._metrics.write(json.dumps(row) + "\n")
        self.status(step, "training")
        self.maybe_publish()

    def status(self, step, status="training", message=None):
        """Write status.json. status is training, evaluating, done or failed."""
        step = int(step)
        if self._step0 is None:
            self._step0, self._t0 = step, time.time()
        now = _now()
        st = {"step": step, "total_steps": self.total_steps, "status": status, "updated": _iso(now)}
        done = step - self._step0
        if status in ("training", "evaluating") and done > 0:
            left = (self.total_steps - step) * (time.time() - self._t0) / done
            st["eta"] = _iso(datetime.fromtimestamp(time.time() + left, timezone.utc).replace(microsecond=0))
        if message:
            st["message"] = message
        _write_json(self.dir / "status.json", st)

    def sample_dir(self, step):
        """The folder for this checkpoint's pictures and clips, for example samples/step020000."""
        d = self.dir / "samples" / f"step{int(step):06d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def add_checkpoint(self, step, examples=(), rollouts=(), keep=3):
        """List a checkpoint's samples in samples/index.json. Paths are relative to samples/.
        Only the last `keep` checkpoints stay listed, so the snapshot stays small."""
        cps = [c for c in self._samples["checkpoints"] if c["step"] != int(step)]
        cps.append({"step": int(step), "examples": list(examples), "rollouts": list(rollouts)})
        cps.sort(key=lambda c: c["step"])
        for old in cps[:-keep]:
            folder = self.dir / "samples" / f"step{old['step']:06d}"
            for f in folder.glob("*"):
                f.unlink()
            if folder.exists():
                folder.rmdir()
        self._samples = {"checkpoints": cps[-keep:]}
        _write_json(self.dir / "samples" / "index.json", self._samples)

    def maybe_publish(self):
        if time.time() - self._last_publish >= self.publish_every:
            self.publish()

    def publish(self, force=False, wait=False, timeout=300):
        """Run publish_run.sh in the background. Skips if the last one is still running."""
        if not self.publish_on or (self._proc is not None and self._proc.poll() is None):
            return
        self._last_publish = time.time()
        cmd = ["bash", str(PUBLISH_SCRIPT)] + (["--force"] if force else []) + [str(self.dir), self.run_id]
        logf = open(self.out / "publish.log", "a")
        logf.write(f"--- {_iso(_now())}\n")
        logf.flush()
        try:
            self._proc = subprocess.Popen(cmd, stdout=logf, stderr=logf, stdin=subprocess.DEVNULL)
        except OSError as e:
            logf.write(f"could not start publish_run.sh: {e}\n")
            self._proc = None
        logf.close()
        if wait and self._proc is not None:
            try:
                self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def close(self, status="done", message=None):
        """Mark the run done or failed and publish one last time, waiting up to 5 minutes."""
        step = self._last_step()
        self.status(step, status, message)
        self._metrics.close()
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self.publish(force=True, wait=True)
