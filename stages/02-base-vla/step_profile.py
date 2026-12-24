"""Where a training step's time goes (train.py --profile-from N --profile-steps K; modal/V2_PREFLIGHT.md, "Part 2b").

Three measurements, none of them an estimate:
  spans   CUDA events around each part of steps N ... N + K - 1: the forward passes by wrapping the parts' methods, the
          backward passes by gradient hooks at the parts' outputs and inputs. A span's own time leaves out the spans
          inside it, so the rows of a step add up to the step. The CPU's time in each span is noted beside it.
  syncs   one step under torch.cuda.set_sync_debug_mode: every line that made the CPU wait for the GPU, with its count.
  trace   one step under torch.profiler: the GPU's busy time, the time in communication, the largest operators.
Rank 0 writes <out>/profile.json and prints the table; the other GPUs do the same work, so that nobody waits on them.
"""
from __future__ import annotations

import collections
import contextlib
import functools
import json
import re
import time
import warnings
from pathlib import Path

import torch


class StepProfile:
    def __init__(self, out, first, steps, device, main=True, world=1):
        self.out, self.first, self.last, self.main = Path(out), int(first), int(first) + int(steps), main
        self.on = False
        self.cuda = str(device).startswith("cuda")
        self.world = world
        self.phase = ""
        self.stack, self.done, self.rows = [], [], []
        self.syncs = collections.Counter()
        self.report = {}

    # -- marks
    def _mark(self):
        if not self.cuda:
            return time.perf_counter(), time.perf_counter()
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e, time.perf_counter()

    def begin(self, name):
        if self.on:
            self.stack.append([self.phase + name, self._mark(), len(self.stack)])

    def end(self, name):
        """Ends the innermost open span of that name (and any left open inside it)."""
        if not self.on:
            return
        full = self.phase + name
        if not any(s[0] == full for s in self.stack):
            return
        while True:
            n, start, depth = self.stack.pop()
            self.done.append((n, start, self._mark(), depth))
            if n == full:
                return

    @contextlib.contextmanager
    def span(self, name):
        self.begin(name)
        try:
            yield
        finally:
            self.end(name)

    def wrap(self, obj, method, name, after=None):
        """obj.method inside a span; after(args, result) may set gradient hooks."""
        f = getattr(obj, method)

        @functools.wraps(f)
        def g(*a, **k):
            if not self.on:
                return f(*a, **k)
            n = name(*a, **k) if callable(name) else name
            with self.span(n):
                r = f(*a, **k)
            if after is not None and torch.is_grad_enabled():
                after(a, k, r)
            return r
        object.__setattr__(obj, method, g) if not isinstance(obj, type) else setattr(obj, method, g)

    def bwd(self, name, outs, ins):
        """The backward pass of a part: from the first gradient at its outputs to the one at its input."""
        state = dict(open=False)

        def start(g):
            if not state["open"]:
                state["open"] = True
                self.begin(name)

        def stop(g):
            self.end(name)
        for t in outs:
            if torch.is_tensor(t) and t.requires_grad:
                t.register_hook(start)
        for t in ins:
            if torch.is_tensor(t) and t.requires_grad:
                t.register_hook(stop)

    def first_input(self, part, layer):
        """Keeps the input of a part's first layer, whose gradient ends the part's backward pass."""
        def pre(m, a):
            if self.on and torch.is_grad_enabled() and a and torch.is_tensor(a[0]):
                part.__dict__["_prof_in"] = a[0]
        layer.register_forward_pre_hook(pre)

    # -- the parts
    def attach(self, vla, v2t=None, venc=None, teacher=None):
        import v2 as W
        vis, lm = vla.vision, vla.lm
        self.first_input(vis, vis.vision_model.encoder.layers[0])
        take = lambda part: [part.__dict__.pop("_prof_in", None)]

        def eye(*a, **k):
            n = k["pixel_values"].shape[0]
            return "SigLIP, past frames" if not torch.is_grad_enabled() else f"SigLIP, current and wrist"
        self.wrap(vis, "forward", eye, lambda a, k, r: self.bwd("SigLIP backward", [r.last_hidden_state], take(vis)))
        self.wrap(lm, "forward", lambda *a, **k: "LM forward" if torch.is_grad_enabled() else "LM forward, value prefix",
                  lambda a, k, r: self.bwd("LM backward", [r[0]], [a[0]]))
        self.wrap(vla, "text_loss", "text step, rest")
        if vla.action_parts:
            ex = vla.expert
            self.first_input(ex, ex.layers[0])
            self.wrap(ex, "forward", "action expert forward", lambda a, k, r: self.bwd(
                "action expert backward", [r] if torch.is_tensor(r) else [r[0], r[1].get("video_h")], take(ex)))
            self.wrap(vla, "flow_terms", "flow and video terms")
            self.wrap(vla, "vit_terms", "ViT action head")
        if vla.v2 is not None and vla.v2.value is not None:
            va = vla.v2.value
            self.first_input(va, va.layers[0])
            self.wrap(va, "forward", "value expert forward",
                      lambda a, k, r: self.bwd("value expert backward", [r[0], r[1]], take(va)))
        if v2t is not None:
            if v2t.ema is not None:
                self.wrap(v2t.ema.value, "forward", "value expert, slow copy")
            if v2t.gather is not None:
                self.wrap(v2t, "gather", "value statistics, gathered")
            self.wrap(v2t, "robot_loss", "robot loss, rest")
            for f, n in (("negatives", "perturbed-action negatives"), ("value_loss", "value loss"),
                         ("image_tokens", "image tokens, rest"), ("lm_inputs", "LM input"),
                         ("policy_terms", "FAST and reasoning losses"), ("value_pass", "value pass, rest")):
                self.wrap(W, f, n)
            self.wrap(W, "encode_video", "Wan VAE encode")
        if teacher is not None:
            self.wrap(teacher.expert, "forward", "self-flow teacher")

    # -- a step
    def step_begin(self, step):
        self.at = step
        self.on = self.first <= step < self.last
        if step == self.last:
            self.on = False
            self._sync_begin()
        elif step == self.last + 1:
            self._trace_begin()
        elif self.on:
            if self.cuda:
                torch.cuda.synchronize()
            self.stack, self.done = [], []
            self.begin("everything else")

    def step_end(self, info=None):
        if self.on:
            while self.stack:
                n, start, depth = self.stack.pop()
                self.done.append((n, start, self._mark(), depth))
            if self.cuda:
                torch.cuda.synchronize()
            self.rows.append(dict(self._own(), info=info or {}))
            self.on = False
            if self.at == self.last - 1:
                self._table()
        elif self.at == self.last:
            self._sync_end()
        elif self.at == self.last + 1:
            self._trace_end()

    def _own(self):
        """{span: (GPU ms, CPU ms, calls)} with the time of the spans inside taken off."""
        gpu = (lambda a, b: a.elapsed_time(b)) if self.cuda else (lambda a, b: (b - a) * 1e3)
        out = {}
        inner = collections.defaultdict(lambda: [0.0, 0.0])        # depth -> what the spans just inside it took
        for n, (g0, c0), (g1, c1), depth in self.done:             # inner spans end first
            g, c = gpu(g0, g1), (c1 - c0) * 1e3
            ig, ic = inner.pop(depth + 1, [0.0, 0.0])
            inner[depth][0] += g
            inner[depth][1] += c
            r = out.setdefault(n, [0.0, 0.0, 0])
            r[0] += g - ig
            r[1] += c - ic
            r[2] += 1
        return dict(spans=out)

    def _table(self):
        names = {n for r in self.rows for n in r["spans"]}
        n = len(self.rows)
        mean = {k: [sum(r["spans"].get(k, [0, 0, 0])[j] for r in self.rows) / n for j in range(3)] for k in names}
        self.report["spans_ms"] = {k: [round(x, 2) for x in v] for k, v in sorted(mean.items(), key=lambda kv: -kv[1][0])}
        self.report["steps"] = [dict(total_ms=round(sum(v[0] for v in r["spans"].values()), 1), **r["info"]) for r in self.rows]
        if self.main:
            print(f"PROFILE {n} steps, mean {sum(v[0] for v in mean.values()):.0f} ms a step (GPU ms | CPU ms | calls)")
            for k, v in self.report["spans_ms"].items():
                print(f"PROFILE   {k:32s} {v[0]:9.1f} {v[1]:9.1f} {v[2]:6.1f}")
        self._save()

    # -- the lines that wait for the GPU
    def _sync_begin(self):
        if not self.cuda:
            return
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("always")
        torch.set_warn_always(True)

        def show(message, category, filename, lineno, file=None, line=None):
            if "synchroniz" in str(message):
                self.syncs[f"{re.sub(r'^.*/(stages|site-packages)/', '', filename)}:{lineno}"] += 1
        warnings.showwarning = show
        torch.cuda.set_sync_debug_mode("warn")

    def _sync_end(self):
        if not self.cuda:
            return
        torch.cuda.set_sync_debug_mode("default")
        torch.set_warn_always(False)
        self._w.__exit__(None, None, None)
        self.report["syncs"] = dict(self.syncs.most_common())
        if self.main:
            print(f"PROFILE {sum(self.syncs.values())} waits of the CPU for the GPU in step {self.at + 1}")
            for k, v in self.syncs.most_common(60):
                print(f"PROFILE   {v:5d}  {k}")
        self._save()

    # -- the profiler
    def _trace_begin(self):
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.cuda else [])
        self._p = profile(activities=acts, record_shapes=False, with_stack=False)
        if self.cuda:
            torch.cuda.synchronize()
        self._t = time.perf_counter()
        self._p.__enter__()

    def _trace_end(self):
        if self.cuda:
            torch.cuda.synchronize()
        wall = time.perf_counter() - self._t
        self._p.__exit__(None, None, None)
        if not self.main:
            return
        evs = self._p.events()
        kern = [(e.time_range.start, e.time_range.end, e.name) for e in evs if str(e.device_type).endswith("CUDA")
                and (not getattr(e, "is_user_annotation", False) or "nccl" in e.name.lower())]
        isc = lambda n: "nccl" in n.lower()

        def union(xs):
            tot, end = 0.0, -1.0
            for a, b in sorted(xs):
                if b > end:
                    tot += b - max(a, end)
                    end = b
            return tot / 1e3
        work = [(a, b) for a, b, n in kern if not isc(n)]
        comm = [(a, b) for a, b, n in kern if isc(n)]
        by = collections.Counter()
        for a, b, n in kern:
            if isc(n):
                by[n[:60]] += (b - a) / 1e3
        self.report["trace"] = dict(wall_ms=round(wall * 1e3, 1), gpu_busy_ms=round(union(work), 1), comm_ms=round(union(comm), 1),
                                    comm_alone_ms=round(union(work + comm) - union(work), 1),
                                    comm_by={k: round(v, 1) for k, v in by.most_common(12)})
        avg = self._p.key_averages()
        top = sorted(avg, key=lambda e: -getattr(e, "self_device_time_total", 0))[:40]
        self.report["operators_ms"] = {e.key[:80]: [round(e.self_device_time_total / 1e3, 1), e.count] for e in top}
        cpu = sorted(avg, key=lambda e: -e.self_cpu_time_total)[:15]
        self.report["cpu_operators_ms"] = {e.key[:80]: [round(e.self_cpu_time_total / 1e3, 1), e.count] for e in cpu}
        print("PROFILE trace of one step: " + json.dumps(self.report["trace"]))
        for k, v in self.report["operators_ms"].items():
            print(f"PROFILE   {k:80s} {v[0]:9.1f} ms {v[1]:6d}")
        print("PROFILE CPU: " + json.dumps(self.report["cpu_operators_ms"]))
        self._save()

    def _save(self):
        if self.main:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "profile.json").write_text(json.dumps(self.report, indent=1) + "\n")


class Off:
    """Stands in when no profile was asked for."""
    phase = ""

    def span(self, name):
        return contextlib.nullcontext()

    def __getattr__(self, name):
        return lambda *a, **k: None
