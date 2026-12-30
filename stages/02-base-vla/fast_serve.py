"""Faster calls for sim_server.py, all off by default (V2.md, "Serving run v2").

without_value   --skip-unused-value 1: v2.act_plan runs the value expert, and a second pass of the language model for it, after
                the chunk is made. With one chunk a call it only fills the answer's "value" and "scores". Without it the chunk
                is the same to the last bit.
CompiledFlow    --compile-flow 1: the action expert's step through torch.compile. The ten Euler steps then start Python and the
                GPU's kernels once a step and not once for every operation of every layer.
Latency         --profile-latency 1: where a call's time goes.

Nothing here changes a weight, a checkpoint or v2.py: both classes stand in front of methods of the served model alone.
"""
from __future__ import annotations

import contextlib
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

import vla as V

SPARE, BLOCK = 64, 64          # room for a longer instruction than the warm-up's, and the unit the length is rounded up to
# How far a chunk may be from the plain one at the start, in the model's units (1 is 58 to 98 degrees on an SO-100).
EXACT = 5e-4                   # the padding, in float32, where rounding is far smaller
FLOORS = 4                     # compiled, in the served precision: this many times what rounding alone does to the plain chunk ...
LEAST = dict(fp32=1e-4)        # ... but not less than this (a tiny model's measured rounding may be near 0) ...
MOST = dict(fp32=EXACT)        # ... and never more than this, whatever was measured
LEAST_AMP, MOST_AMP = 1e-3, 5e-3
ROUND = dict(fp32=torch.float32, bf16=torch.bfloat16, fp16=torch.float16)


@contextlib.contextmanager
def without_value(parts):
    """The served model's v2 parts with the value expert out of sight (None, as in a checkpoint without one), and back afterwards."""
    kept = parts.value
    parts.value = None
    try:
        yield
    finally:
        parts.value = kept


class CompiledFlow:
    """Stands in front of vla.action_velocity, which every Euler step of the server calls (v2.act_plan, VLA.sample_actions).

    One compiled function for one shape: the prefix's keys and values are padded to `room` tokens, which the actions never look
    at. So no instruction makes the server compile again while an arm waits. What does not fit (a longer prefix, another number of chunks)
    takes the plain step, as without the flag. The keys and values are normalised and rotated once a call and not at
    every step: ActionExpert takes them read already (rope None).

    It starts plain. arm() compiles it; close() gives the plain step back for the rest of the run, says so once and in /info. That
    happens after an error in the compiled step, numbers that are not finite (sure()), a change torch would compile again for, or a step
    that torch ran as plain Python: the arm never waits for a compiler, and never gets a slow step that /info calls compiled."""
    KEYS = ("state", "act_pos", "action_valid", "action_dim_mask", "latents", "has_clean", "has_video", "jepa_open", "jepa_bidir")

    def __init__(self, vla, device):
        self.vla, self.plain = vla, vla.action_velocity
        self.device = str(device).split(":")[0]
        self.mode = "reduce-overhead" if self.device == "cuda" else "default"      # CUDA graphs only exist there
        self.step, self.room, self.rows = None, 0, 0
        self.warm = False
        self.trial = None              # at the start: a step to check instead of the served one
        self.thread = None             # CUDA graphs belong to the thread that made them
        self.longest = 0               # the longest prefix seen
        self.compiled_steps = self.plain_steps = 0
        self.slipped = False           # torch ran the compiled step as plain Python
        self.why, self.told = "not compiled yet", False
        self.info = {}
        self.read = []                 # [(ctx, its padded form)] of this call; two with language guidance
        vla.action_velocity = self

    def arm(self, room, rows):
        self.room, self.rows, self.why, self.thread = int(room), int(rows), "", threading.get_ident()
        self.step = torch.compile(self.traced, mode=self.mode)

    def close(self, why):
        self.step, self.why = None, why
        self.info.pop("compiled_call_ms", None)
        self.forget()
        if self.warm:                  # at the start warm_up() says it
            print(f"WARNING --compile-flow is off from here on, the plain flow serves: {why}", flush=True)

    def report(self) -> dict:
        """What /info shows: whether compiled steps serve now, or why not, and how many steps of each kind ran."""
        return dict(self.info, on=self.step is not None, **({} if self.step is not None else dict(why=self.why)),
                    compiled_steps=self.compiled_steps, plain_steps=self.plain_steps)

    def forget(self):
        """After a call: its keys and values can go."""
        self.read = []

    def sure(self, ask, chunks):
        """ask() -> the output of one call, chunks(output) its chunks. If compiled steps made numbers that are not finite, the plain
        flow answers this call and all later ones."""
        was = self.compiled_steps
        out = ask()
        if self.compiled_steps == was or bool(torch.isfinite(chunks(out)).all()):
            return out
        if self.step is not None:      # an error later in the same call may have closed it
            self.close("the compiled step made numbers that are not finite")
        return ask()

    def traced(self, ctx, x, tau, b):
        if not torch.compiler.is_compiling():
            self.slipped = True
        return self.plain(ctx, x, tau, b)

    def padded(self, ctx, b):
        """ctx with its keys and values read and padded to self.room, and the parts of the batch that a step reads."""
        for was, got in self.read:
            if was is ctx:
                return got
        L = ctx["read_mask"].shape[1]
        more = self.room - L
        kv = [tuple(F.pad(t, (0, 0, 0, more)) for t in layer.read(k, v, *ctx["rope"]))
              for layer, (k, v) in zip(self.vla.expert.layers, ctx["kv"])]
        mask = F.pad(ctx["read_mask"].bool(), (0, more), value=False)
        small = {k: b[k] for k in self.KEYS if k in b}
        small.update(read_mask=mask, kind=F.pad(b["kind"], (0, more), value=V.KIND_PAD))      # for --video-blind-text
        c = dict(kv=kv, rope=None, read_mask=mask)
        if getattr(getattr(self.vla, "jepa", None), "look", None) is not None:      # --jepa-look 1 starts its rows from the raw values
            c["raw_v0"] = F.pad(ctx["kv"][0][1], (0, 0, 0, 0, 0, more))
        got = (c, small)
        self.read = [*self.read[-1:], (ctx, got)]
        return got

    def fits(self, ctx, x, b):
        return (self.step is not None and ctx.get("rope") is not None and ctx["read_mask"].shape[1] <= self.room
                and len(x) == self.rows and "video_frames" not in b and "jepa_given" not in b)

    def __call__(self, ctx, x, tau, b):
        self.longest = max(self.longest, ctx["read_mask"].shape[1])
        if self.trial is not None:
            return self.trial(ctx, x, tau, b)
        if not self.fits(ctx, x, b):
            self.plain_steps += 1
            if self.step is not None and self.longest > self.room and not self.told:
                self.told = True
                print(f"note: a prefix of {self.longest} tokens, the compiled flow has room for {self.room}: such a call takes the plain flow", flush=True)
            return self.plain(ctx, x, tau, b)
        self.slipped = False
        try:
            if self.device == "cuda" and threading.get_ident() != self.thread:
                raise RuntimeError("called from another thread than the one that compiled it")
            # once warm, never compile again: that takes many seconds. torch raises instead, and the plain step gives the same chunk
            with torch.compiler.set_stance("fail_on_recompile") if self.warm else contextlib.nullcontext():
                if self.device == "cuda":
                    torch.compiler.cudagraph_mark_step_begin()
                c, small = self.padded(ctx, b)
                v = self.step(c, x, tau, small).clone()         # the next step may write over it
        except Exception as e:  # noqa: BLE001 - an arm may be waiting: the plain step answers, and raises itself if the call is wrong
            v = self.plain(ctx, x, tau, b)
            said = (str(e).splitlines() or [""])[0][:300]
            self.close(("torch wanted to compile the step again after the start: " if "recompile" in str(e) else "") + f"{type(e).__name__}: {said}")
            self.plain_steps += 1
            return v
        if self.slipped:
            self.plain_steps += 1
            if self.warm:
                self.close("torch ran the compiled step as plain Python")
        else:
            self.compiled_steps += 1
        return v

    # ---------- the check at the start ----------
    def unpacked(self, ctx, x, tau, b):
        """The padded step without the compiler."""
        c, small = self.padded(ctx, b)
        return self.plain(c, x, tau, small)

    def nudged(self, dtype, seed):
        """The plain step, unpadded, with what it reads moved at random by at most one rounding step of dtype: how far that moves the chunk is
        what rounding alone can do. It shares no code with the padded step, so a mistake there cannot widen its own limit."""
        def step(ctx, x, tau, b):
            g = torch.Generator(x.device).manual_seed(seed)          # the same at every step of a call, as the prefix is
            move = lambda t: (t.float() * (1 + torch.finfo(dtype).eps * (2 * torch.rand(t.shape, generator=g, device=t.device) - 1))).to(t.dtype)
            return self.plain(dict(ctx, kv=[(move(k), move(v)) for k, v in ctx["kv"]]), move(x), tau, b)
        return step

    @contextlib.contextmanager
    def instead(self, step):
        self.trial = step
        try:
            yield
        finally:
            self.trial = None
            self.forget()

    def warm_up(self, calls, rows, written=0, precision="fp32", exactly=None) -> dict:
        """Compiles for the longest call the server expects and checks the result on every call of `calls` before it serves. Each is a function
        -> (all its normalised chunks, the chunk in the robot's units or None), the same every time; the first has every picture. written:
        the tokens of text a real call may add. exactly: a context in which the server computes in float32 (None if its weights
        are not). Two checks:
          the padding    the padded step without the compiler against the plain one, in float32: at most EXACT apart
          the compiler   the compiled chunks against the plain ones in the served precision: at most FLOORS times the measured rounding
                         (nudged()), between LEAST and MOST
        Returns what /info shows."""
        def run():
            out, ms = [], []
            for call in calls:
                t0 = time.perf_counter()
                out.append(call())
                ms.append(1000 * (time.perf_counter() - t0))
            return out, float(np.median(ms))

        def apart(xs, ys, k=0):
            d = [float(np.abs(np.asarray(x[k], np.float64) - np.asarray(y[k], np.float64)).max()) for x, y in zip(xs, ys, strict=True)]
            return max(d) if np.isfinite(d).all() else float("inf")
        r = lambda x: round(x, 1)
        self.longest, self.warm = 0, False
        calls[0]()
        self.room = -(-(self.longest + SPARE + written) // BLOCK) * BLOCK
        want, before = run()
        self.info.update(mode=self.mode, room=self.room, checked_calls=len(calls), plain_call_ms=r(before))
        off, took, said = "", 0.0, ""
        try:
            floor = 0.0
            for seed in range(2):
                with self.instead(self.nudged(ROUND[precision], seed)):
                    floor = max(floor, apart(want, run()[0]))
            most = min(max(FLOORS * floor, LEAST.get(precision, LEAST_AMP)), MOST.get(precision, MOST_AMP))
            with exactly() if exactly is not None else contextlib.nullcontext():
                one = want if exactly is None else run()[0]
                with self.instead(self.unpacked):
                    pad = apart(one, run()[0])
            pad_most = EXACT if exactly is not None or precision == "fp32" else most
            self.info.update(rounding=floor, limit=most, padding_difference=pad)
            if not pad <= pad_most:
                off = f"the padded chunk is {pad:.2g} away from the plain one (at most {pad_most:.2g})"
            else:
                self.arm(self.room, rows)
                t0 = time.perf_counter()
                for _ in range(2):             # the first compiles; on a GPU the next steps record the kernels
                    run()
                took = time.perf_counter() - t0
                at = self.compiled_steps, self.plain_steps
                if self.step is not None:
                    with torch.compiler.set_stance("fail_on_recompile"):      # as when it serves
                        got, after = run()
                    worst = apart(want, got)
                    if self.step is None:
                        pass
                    elif not worst <= most:
                        off = f"the compiled chunk is {worst:.2g} away from the plain one (at most {most:.2g})"
                    elif self.compiled_steps == at[0] or self.plain_steps > at[1]:
                        off = "torch did not keep the compiled step"
                    else:
                        self.info.update(compiled_call_ms=r(after), compile_seconds=r(took), max_difference=worst)
                        said = f", {after:.0f} ms after | chunks {worst:.1e} apart at most over {len(calls)} calls (limit {most:.1e}, rounding {floor:.1e})"
                        if want[0][1] is not None:
                            self.info["max_difference_robot_units"] = apart(want, got, 1)
                            said += f", {self.info['max_difference_robot_units']:.2g} in the robot's own units (degrees for an SO-100 in degrees)"
                off = off or self.why
        except Exception as e:  # noqa: BLE001 - the plain flow has answered these calls: serve it
            off = f"{type(e).__name__}: {(str(e).splitlines() or [''])[0][:300]}"
        if off:
            self.close(off)
        self.warm = True
        self.compiled_steps = self.plain_steps = 0
        print(f"{'WARNING' if off else '=='} compiled flow | {'OFF, the plain flow serves: ' + off if off else 'on'} | {self.mode} | a call {before:.0f} ms before"
              + said + ("" if off else f" | prefixes up to {self.room} tokens") + f" | compiled in {took:.0f} s", flush=True)
        return self.report()


class Latency:
    """The milliseconds of each stage of a call. A GPU works behind Python's back, so every stage waits for it at both ends: the
    total is a little longer than without --profile-latency.

    vision_ms  SigLIP and the projector (and the Wan encoder of an --action-latent checkpoint)
    lm_ms      the language model, with any text it writes
    flow_ms    the Euler steps of the action expert
    value_ms   the value expert, with its own pass of the language model
    other_ms   the rest: building the sample, moving it, the chunk's units"""
    STAGES = ("vision", "lm", "flow", "value")

    def __init__(self, vla, device):
        self.device, self.ms, self.inside, self.flowed = str(device).split(":")[0], {}, False, False
        self.put(vla.vision, "forward", "vision")
        self.put(vla.projector, "forward", "vision")
        self.put(vla.lm, "forward", "lm")
        self.put(vla.lm, "step", "lm")
        self.put(vla, "action_velocity", "flow")
        if getattr(vla, "latent_encoder", None) is not None:
            self.put(vla.latent_encoder, "encode", "vision")
        value = getattr(getattr(vla, "v2", None), "value", None)
        if value is not None:
            self.put(value, "forward", "value")

    def wait(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def put(self, owner, name, stage):
        plain = getattr(owner, name)

        def timed(*a, **k):
            if self.inside:                 # a stage inside another one counts once
                return plain(*a, **k)
            self.flowed |= stage == "flow"
            key = "value" if stage == "lm" and self.flowed else stage          # the language model after the flow works for the value expert
            self.inside = True
            self.wait()
            t0 = time.perf_counter()
            try:
                return plain(*a, **k)
            finally:
                self.wait()
                self.ms[key] = self.ms.get(key, 0.0) + 1000 * (time.perf_counter() - t0)
                self.inside = False
        setattr(owner, name, timed)

    def start(self):
        self.ms, self.flowed = {}, False

    def stages(self, total_ms) -> dict:
        out = {f"{k}_ms": round(self.ms.get(k, 0.0), 1) for k in self.STAGES}
        return dict(out, other_ms=round(total_ms - sum(self.ms.values()), 1))
