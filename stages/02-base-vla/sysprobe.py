"""Where do a run's long steps come from, and what does a speed flag save? A record of every step on every GPU, for
modal/v2_sysprobe.py. train.py loads it only when OPI_SYSPROBE names a folder; a normal run never does.

Each GPU's process writes <folder>/rank<r>.jsonl, a line a step:
  wall      from this step's start to the next one's; t0 is on the machine's clock, which all the processes share
  spans     the parts of the step on the CPU's clock: [name, start, how long, the thread's own CPU time in it], start from t0
  compile   torch.compile at work: [what started it, its place, start, how long]; also in a backward pass (LAZY_BACKWARD)
  gc        Python's garbage collector: [generation, start, how long, objects freed]
  mem       the CUDA allocator: this step's peak, what it holds, and since the start its retries and device calls
  stacks    a step past `SLOW` seconds: where the main thread stood, five times a second
Nothing here waits for the GPU, so the steps are as long as without it.

OPI_SYSPROBE_PLAN: arms on the running model, one after the other, so that they meet the same machine and the model is
loaded once: [["base", 100], ["skip8", 24], ...]. An arm is "base" or a sum of: skip<n>, vision, fused, gcfreeze, whole.
"base" is the launch as it was: without train.settle_garbage (gcfreeze) and fast_lm.whole (whole). "asis": nothing is switched at all.
Its flags do what train.py's do; they are switched between two steps, and the numbers a step computes stay the same up to rounding.
OPI_SYSPROBE_PAIR=1: every checkpoint of --async-save is first written on the spot as well, beside it, as ckpt/reference.
"""
from __future__ import annotations

import functools
import gc
import json
import os
import resource
import sys
import threading
import time
import traceback
from pathlib import Path

import torch

import fast_lm as FL
import multigpu as MG
import vla as V

SLOW = 3.8            # seconds; a step with an image-text batch takes 3.3 at the most
now = time.monotonic


class Probe:
    def __init__(self, folder, dist, vla, opt, shards, teacher, v2t, ema, feed, saver):
        self.dist, self.vla, self.opt, self.saver = dist, vla, opt, saver
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.f = open(self.folder / f"rank{dist.rank}.jsonl", "a")
        self.main_id, self.row, self.depth, self.gc_at, self.co_at, self.in_step = threading.get_ident(), None, 0, 0.0, None, 0.0
        self.plan = json.loads(os.environ.get("OPI_SYSPROBE_PLAN") or "[]")
        self.arm, self.k, self.peaks = "", 0, {}
        self.cuda = dist.dev.type == "cuda"
        self.skip = self.now_skip = sum(not l.gradient_checkpointing for l in vla.lm.hf.model.layers)
        gc.callbacks.append(self._gc)
        from torch._dynamo.callback import callback_handler as h
        h.register_start_callback(self._compile_start)
        h.register_end_callback(self._compile_end)
        for obj, name, label in (
                (feed, "next", "batch"), (v2t, "robot_loss", "robot loss"), (vla, "text_loss", "text loss"), (vla.lm, "forward", "LM fwd"),
                (vla.vision, "forward", "SigLIP fwd"), (vla.expert, "forward", "action fwd"), (vla.v2.value, "forward", "value fwd"),
                (getattr(v2t.ema, "value", None), "forward", "slow value fwd"), (getattr(teacher, "expert", None), "forward", "teacher fwd"),
                (V, "numbers", "read numbers"), (dist, "sum", "gloo sum"), (dist, "max", "gloo max"), (v2t, "gather", "gloo gather"), (torch.Tensor, "backward", "backward"),
                (shards, "finish_grads", "finish grads"), (shards, "clip", "clip"), (opt, "step", "adam"), (shards, "reshard", "reshard"),
                (teacher, "update", "teacher EMA"), (v2t, "after_step", "value EMA"), (ema, "update", "eval EMA")):
            if obj is not None:
                self._wrap(obj, name, label)
        if os.environ.get("OPI_SYSPROBE_PAIR") == "1" and saver is not None:
            self._pair()
        threading.Thread(target=self._watch, name="sysprobe", daemon=True).start()
        self.say(f"plan {self.plan or 'none'}; LM layers that keep their activations: {self.skip}; objects known to gc: {len(gc.get_objects()):,}")

    def say(self, *x):
        sys.stderr.write(f"SYSPROBE rank {self.dist.rank}: " + " ".join(map(str, x)) + "\n")      # in one piece: eight processes write
        sys.stderr.flush()

    # ---------- what is noted
    def _wrap(self, obj, name, label):
        f = getattr(obj, name)

        @functools.wraps(f)
        def g(*a, **k):
            if self.row is None or threading.get_ident() != self.main_id:
                return f(*a, **k)
            t, c = now(), time.thread_time()
            self.depth += 1
            try:
                return f(*a, **k)
            finally:
                self.depth -= 1
                if self.row is not None:
                    self.row["spans"].append([label, round(t - self.in_step, 4), round(now() - t, 4), round(time.thread_time() - c, 4), self.depth])
        setattr(obj, name, g) if isinstance(obj, type) else object.__setattr__(obj, name, g)

    def _gc(self, phase, info):
        if phase == "start":
            self.gc_at = now()
        elif self.row is not None and (info["generation"] == 2 or now() - self.gc_at > 0.01):
            self.row["gc"].append([info["generation"], round(self.gc_at - self.in_step, 4), round(now() - self.gc_at, 4), info["collected"]])

    def _compile_start(self, a):
        self.co_at = (now(), a.callback_trigger.name, a.compile_id, threading.current_thread().name)

    def _compile_end(self, a):
        if self.row is not None and self.co_at:
            t, why, which, thread = self.co_at
            self.row["compile"].append([f"{why} {which} {thread}", round(t - self.in_step, 4), round(now() - t, 4)])

    def _watch(self):
        """The main thread's own frames while a step is late. A hole in the times means that something held Python's lock."""
        while True:
            time.sleep(0.2)
            r, late = self.row, now() - self.in_step
            if r is None or late < SLOW or len(r["stacks"]) > 200:
                continue
            fr = sys._current_frames().get(self.main_id)
            own = [f"{Path(s.filename).name}:{s.lineno} {s.name}" for s in traceback.extract_stack(fr)][-14:]
            r["stacks"].append([round(late, 2), own if not r["stacks"] or r["stacks"][-1][1] != own else "same"])

    def _mem(self):
        if not self.cuda:
            return {}
        s = torch.cuda.memory_stats()
        g = lambda k: round(s.get(k, 0) / 2**30, 3)
        out = dict(peak=g("allocated_bytes.all.peak"), held=g("reserved_bytes.all.current"), held_peak=g("reserved_bytes.all.peak"),
                   split=g("inactive_split_bytes.all.current"), retries=s.get("num_alloc_retries", 0), ooms=s.get("num_ooms", 0),
                   mallocs=s.get("num_device_alloc", 0), frees=s.get("num_device_free", 0), segments=s.get("segment.all.current", 0))
        torch.cuda.reset_peak_memory_stats()
        return out

    # ---------- arms
    def _switch(self, arm):
        if arm == "asis":
            return
        parts = [] if arm == "base" else arm.split("+")
        FL.WHOLE[0] = "whole" in parts
        skip = next((int(p[4:]) for p in parts if p.startswith("skip")), self.skip)
        have = {n: self.dist.max([p])[0] for n, p in sorted(self.peaks.items())}
        if len(have) > 1 and skip > max(have):          # more layers than any arm so far: only if the last two arms' slope says it fits
            (a, pa), (b, pb) = sorted(have.items())[-2:]
            guess = pb + max(0.0, pb - pa) / (b - a) * (skip - b)
            if guess > 73:
                self.say(f"{skip} layers would need about {guess:.1f} GiB ({have}): {b} instead")
                skip = b
        self.now_skip = skip
        layers = self.vla.lm.hf.model.layers
        for i, l in enumerate(layers):
            l.gradient_checkpointing = i < len(layers) - skip
        FL.COMPILED.pop(FL.vision_layer, None)
        if "vision" in parts:
            FL.COMPILED[FL.vision_layer] = self.vision
        fused = "fused" in parts
        for g in self.opt.param_groups:                 # as torch's AdamW(fused=True) keeps them: the step counts beside the weights
            if bool(g.get("fused")) != fused:
                g.update(fused=fused, foreach=not fused)
                for p in g["params"]:
                    st = self.opt.state.get(p)
                    if st:
                        st["step"] = st["step"].to(V.local(p).device if fused else "cpu")
        if "gcfreeze" in parts:
            import __main__
            __main__.settle_garbage()
        else:
            gc.unfreeze()
            gc.set_threshold(*gc.get_threshold()[:2], 10)
        if self.cuda:
            torch.cuda.empty_cache()

    def _arm(self):
        left = self.k
        for name, n in self.plan:
            if left < n:
                return name, left
            left -= n
        return None, left

    # ---------- a step
    def step_begin(self, step, text=False):
        t = now()
        self._close(t)
        arm = "base", self.k
        if self.plan:
            if self.k == 0 and self.plan[0][0] != "asis":
                self.vision = FL.COMPILED.pop(FL.vision_layer, {}) if FL.attach_vision(self.vla.vision) else {}
            arm = self._arm()
            if arm[0] is None:
                arm = self.arm, arm[1]             # the last one goes on until a save has ended
                saving = self.saver is not None and self.saver.thread is not None and self.saver.thread.is_alive()
                if not self.dist.max([saving])[0] and self.dist.main:
                    self.say("DONE")
            if arm[0] != self.arm:
                self._switch(arm[0])
                self.arm = arm[0]
        self.k += 1
        ru = resource.getrusage(resource.RUSAGE_SELF)
        self.t = t
        self.ru = (ru.ru_minflt, ru.ru_majflt, ru.ru_nvcsw, ru.ru_nivcsw, ru.ru_utime + ru.ru_stime)
        self.cpu = time.thread_time()
        self.in_step = now()
        self.row = dict(step=step + 1, arm=arm[0], at=arm[1], t0=round(t, 4), text=bool(text), spans=[], gc=[], compile=[], stacks=[],
                        saving=bool(self.saver is not None and self.saver.thread is not None and self.saver.thread.is_alive()))

    def batch(self, bs, name="robot"):
        """The sizes of this step's micro-batches on this GPU."""
        if self.row is not None:
            self.row[name] = [dict(rows=int(b["ids"].shape[0]), tokens=int(b["attn"].sum()), longest=int(b["attn"].sum(1).max())) for b in bs]

    def _close(self, t):
        r, self.row = self.row, None
        if r is None:
            return
        ru = resource.getrusage(resource.RUSAGE_SELF)
        r.update(wall=round(t - self.t, 4), cpu=round(time.thread_time() - self.cpu, 4), mem=self._mem(),
                 rusage=[round(b - a, 3) for a, b in zip(self.ru, (ru.ru_minflt, ru.ru_majflt, ru.ru_nvcsw, ru.ru_nivcsw, ru.ru_utime + ru.ru_stime))],
                 skip=self.now_skip, graphs=sum(map(len, FL.COMPILED.values())), load=round(os.getloadavg()[0], 1))
        self.peaks[self.now_skip] = max(self.peaks.get(self.now_skip, 0.0), r["mem"].get("peak", 0.0))
        self.f.write(json.dumps(r) + "\n")
        self.f.flush()

    # ---------- the checkpoint, twice
    def _pair(self):
        plain = MG.save_steps

        def timed(name, f):
            def g():
                t = time.time()
                f()
                self.say(f"async save, {name}: {time.time() - t:.1f} s")
            return g

        def save_steps(folder, dist, state, meta, keep=1):
            if threading.get_ident() != self.main_id or folder.name != "sharded":
                return plain(folder, dist, state, meta, keep)
            dist.barrier()
            t = time.time()
            for s in plain(folder.with_name("reference"), dist, state, meta, 1):
                s()
                dist.barrier()
            self.say(f"the same state written on the spot in {time.time() - t:.1f} s")
            return [timed(n, s) for n, s in zip(("prepare", "write", "commit"), plain(folder, dist, state, meta, keep))]
        MG.save_steps = save_steps
        for obj, name in ((MG, "local_state"), (MG, "local_tree"), (MG, "snapshot"), (self.saver, "start")):
            self._time(obj, name)

    def _time(self, obj, name):
        f = getattr(obj, name)

        def g(*a, **k):
            top, t = threading.get_ident() == self.main_id and not getattr(self, "busy", False), time.time()
            if not top:
                return f(*a, **k)
            self.busy = True
            try:
                return f(*a, **k)
            finally:
                self.busy = False
                self.say(f"save on the main thread, {name}: {time.time() - t:.1f} s")
        setattr(obj, name, g)
