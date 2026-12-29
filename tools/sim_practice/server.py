"""sim_server.py for many simulators at once: the same policy, but the calls that wait at the same
moment go through the model as one batch (right-padded, as in training). It serves v1 and run-v2 checkpoints, 1.7B and 4B,
with 64 or 256 image tokens, as sim_server.py does and with its flags. stage5_driver.py and farm_worker.sh start it with the
training environment.

  <env python> tools/sim_practice/server.py --ckpt FILE [--ema] --stats FILE --port N

A run-v2 server batches the plain policy: no written reasoning, one chunk a call, no guidance. With any of those the calls run
one after the other. The value of the scene is not computed in a batch (nobody reads it here).
"""
import queue
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stages" / "02-base-vla"))
import sim_server as SS  # noqa: E402
from batches import collate, robot_example, to_device  # noqa: E402

MAX_BATCH = 32
calls: queue.Queue = queue.Queue()


@torch.no_grad()
def act_batch(self, items):
    """sim_server.Policy.act for several (image, state, instruction, noise) at once."""
    V = SS.V
    exs, t0 = [], time.time()
    for image, state_raw, instruction, _ in items:
        if image.shape != (V.IMAGE_SIDE, V.IMAGE_SIDE, 3) or image.dtype != np.uint8:
            raise ValueError(f"image {image.shape} {image.dtype}")
        ex = robot_example(self.p, SS.normalise_instruction(instruction), None)
        ex.update(image=image, state=self.norm.state7(np.asarray(state_raw, np.float32).reshape(V.STATE_DIM)),
                  actions=np.zeros((V.CHUNK, V.ACT_DIM), np.float32), action_mask=np.ones(V.CHUNK, bool), index=0,
                  pad_id=self.p.pad_id)
        exs.append(ex)
    x0 = torch.from_numpy(np.stack([np.asarray(i[3], np.float32) for i in items])).to(self.device)
    with self.amp:
        out = self.vla.sample_actions(to_device(collate(exs), self.device), x0, steps=self.flow_steps)
    out = out.float().cpu().numpy()
    dt = (time.time() - t0) / len(items)
    res = []
    for c, ex in zip(out, exs):
        bad = int((~np.isfinite(c)).sum())
        c = np.nan_to_num(c, nan=0.0, posinf=1.0, neginf=-1.0) if bad else c
        res.append(dict(chunk_norm=c, chunk_raw=self.norm.action_inverse(c), state_norm=ex["state"], seconds=np.float32(dt),
                        nonfinite=np.int32(bad)))
    return res


@torch.no_grad()
def act_batch_v2(self, items):
    """sim_server.Policy.act_v2 for several calls at once; items: its arguments."""
    if self.reasoning != "off" or self.best_of > 1 or self.cfg != 1.0:
        return [self._act_v2_one(*i) for i in items]
    t0 = time.time()
    raws, states, _ = zip(*(self.raw_v2(image, state, instruction, past_images, past_valid)
                            for image, state, instruction, _, past_images, past_valid, *_ in items))
    out = self.chunks_v2(raws, torch.stack([self.noises(i[3])[0] for i in items]))
    dt, res = (time.time() - t0) / len(items), []
    for c, raw, state_in in zip(out, raws, states):
        bad = int((~np.isfinite(c)).sum())
        c = np.nan_to_num(c, nan=0.0, posinf=1.0, neginf=-1.0) if bad else c
        res.append(dict(chunk_norm=c, chunk_raw=self.chunk_v2(c, state_in), state_norm=raw["state"], seconds=np.float32(dt), nonfinite=np.int32(bad),
                        text=np.array(""), role=np.array(""), best=np.int32(0), scores=np.zeros(0, np.float32), value=np.float32(np.nan),
                        cut=np.bool_(False), wrist=np.bool_(False)))
    return res


def serve_batches(policy):
    n = b = 0
    while True:
        got = [calls.get()]
        time.sleep(0.004)                       # the simulators that answer together are a moment apart
        while len(got) < MAX_BATCH and not calls.empty():
            got.append(calls.get())
        try:
            res = (act_batch if policy.v2 is None else act_batch_v2)(policy, [g[0] for g in got])
        except Exception as e:  # noqa: BLE001 - every waiting caller gets the error
            res = [e] * len(got)
        for (_, slot, ready), r in zip(got, res):
            slot.append(r)
            ready.set()
        n, b = n + len(got), b + 1
        if b % 500 == 0:
            print(f"server: {n} calls in {b} batches", flush=True)


def act(self, *a):
    slot, ready = [], threading.Event()
    calls.put((a, slot, ready))
    ready.wait()
    if isinstance(slot[0], Exception):
        raise slot[0]
    return slot[0]


def check(policy):
    """The batch gives the chunks the server gives one at a time (up to bf16 rounding)."""
    rng = np.random.default_rng(0)
    items = [(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8), np.array([0.3, 0.02, 0.07, 0.05, -0.1, 0.2, 1], np.float32),
              t, rng.standard_normal((8, 7)).astype(np.float32)) for t in
             ("pick up the strawberry", "put the strawberry in the purple cup", "put the golf ball in the blue cup")]
    if policy.v2 is None:
        one, many = [policy._act_one(*i) for i in items], act_batch(policy, items)
    else:                       # one with the whole past, one with a part of it, one at an episode's start
        items = [(*i, rng.integers(0, 256, (5, 256, 256, 3), dtype=np.uint8), np.arange(5) >= 5 - k, "check", 1) for i, k in zip(items, (5, 2, 0))]
        one, many = [policy._act_v2_one(*i) for i in items], act_batch_v2(policy, items)
    d = max(float(np.abs(a["chunk_norm"] - b["chunk_norm"]).max()) for a, b in zip(one, many))
    print(f"server: batch against single calls, largest difference {d:.4f} (of a range of 2)", flush=True)
    if d > 0.1:
        raise SystemExit("batched calls differ from single calls")


SS.Policy._act_one, SS.Policy._act_v2_one = SS.Policy.act, SS.Policy.act_v2
_self_test = SS.self_test


def self_test(policy, n=5):
    times = _self_test(policy, n)
    check(policy)
    threading.Thread(target=serve_batches, args=(policy,), daemon=True).start()
    SS.Policy.act = SS.Policy.act_v2 = act
    return times


SS.self_test = self_test
SS.HTTPServer = ThreadingHTTPServer
ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer.request_queue_size = 64

_load_model = SS.load_model


@torch.no_grad()
def apply_ema(vla, ema, filled=()):
    """vla.apply_ema in place, with its checks: that one builds a second float32 copy of the model first, too much for a farm job."""
    own, table = vla.state_dict(), getattr(getattr(vla, "lm", None), "word_table", None)
    unknown = [k for k in ema if k not in own or own[k].shape != ema[k].shape]
    missing = [n for n, q in vla.named_parameters() if q is not table and n not in ema and n not in set(filled)]
    if unknown or missing:
        raise ValueError(f"EMA weights that do not fit the model: unknown {unknown[:5]}, missing {missing[:5]}")
    for k, v in ema.items():
        own[k].copy_(v)
    return len(ema)


def load_model(args):
    """Without the random start values: every weight comes from the file (a strict load), and drawing 2.5 billion
    numbers first takes two minutes on an old CPU."""
    if args.random:
        return _load_model(args)
    names = ("normal_", "uniform_")
    old, scale = {n: getattr(torch.Tensor, n) for n in names}, SS.V.VLA.match_input_scale
    ema, SS.V.apply_ema = SS.V.apply_ema, apply_ema
    try:
        SS.V.VLA.match_input_scale = lambda self, *a, **k: None      # sizes of start values, which there are none of
        for n in names:
            setattr(torch.Tensor, n, lambda self, *a, **k: self)
        return _load_model(args)
    finally:
        SS.V.VLA.match_input_scale, SS.V.apply_ema = scale, ema
        for n, f in old.items():
            setattr(torch.Tensor, n, f)


SS.load_model = load_model

if __name__ == "__main__":
    SS.main()
