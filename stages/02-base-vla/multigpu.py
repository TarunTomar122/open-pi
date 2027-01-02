"""train.py on several GPUs of one machine (run v2: 8 x H100), with FSDP2 (torch's fully_shard).

  uv run stages/02-base-vla/train.py --gpus 8 ...     # starts 8 copies through torch.distributed.run

What each GPU holds:
  sharded     every LM decoder layer and every SigLIP encoder layer is its own unit, and so is the rest
              of those two parts (the LM's final norm, SigLIP's embeddings). The action expert and the
              value expert are one unit each: they are small, and gathering 36 little layers one by one
              kept the CPU busy while the GPU waited (V2_PREFLIGHT.md, part 2b). Each GPU keeps 1/N of their float32 weights, gradients and Adam moments. A unit's weights
              are gathered in bfloat16 just before it runs and stay gathered until its backward pass
              (--reshard-after-forward frees them after the forward pass instead: less memory, one
              more gather). The self-flow teacher's expert and the value expert's slow copy are
              sharded the same way, so their EMA updates are local.
  replicated  the small parts (projector, state token, FAST parts, ViT head, video parts, v2's pooling,
              time and quality inputs; about 40M weights at 4B): whole on every GPU, their gradients
              summed once per step.
  the word table and output head (one tensor) are whole on every GPU and never train (the 4B markers' own
              rows, LanguageModel.markers, are a replicated part and do).
Each GPU takes its slice of every step's draws (batches.RankSlice). Losses are sums over a GPU's
samples divided by the counts of the whole step, and gradients are summed over the GPUs, so a step is
the one-GPU step on the same draws (up to the flow noise, which each GPU draws from its own stream).
A frozen group (rate 0) still gets gradients, which are dropped before the clip and the step, as
v1's requires_grad switch would; every GPU therefore runs the same layers in the same order, which
FSDP needs (a GPU that skips a unit's gather waits for ever). For the same reason every robot sample
of a run with video runs the video tokens (VLA.uniform_video).
Validation and the gate run on GPU 0 alone, or with --parallel-val on every GPU, each on its share of the batches, with
every unit gathered beforehand (rank0).
Checkpoints (with --async-save written by a thread, BackgroundSave): <out>/ckpt/sharded/ holds one file per GPU (its shards, its Adam moments, its random
streams, its share of the evaluation EMA) and meta.pt; a resume needs the same number of GPUs. final.pt
is gathered whole, in the one-GPU format.
"""
from __future__ import annotations

import contextlib
import copy
import inspect
import os
import shutil
import sys
import threading
import traceback
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as tdist

import vla as V

SEED_STEP = 1000      # rank r's random streams start from seed + SEED_STEP * r (rank 0: as with one GPU)


# ---------- The job ----------
def relaunch(gpus, script, argv):
    """With --gpus N > 1 and no launcher: start N copies of this script on this machine through
    torch.distributed.run, in place of this process."""
    if gpus <= 1 or "LOCAL_RANK" in os.environ:
        return
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1",
           f"--nproc_per_node={gpus}", str(script),
           *map(str, argv)]
    # On SIGTERM torch.distributed.run gives the processes 30 s before it kills them; a sharded save of the 4B
    # run takes about 42 s, so a stop from outside would lose it. The save starts only once the step is over, and
    # after a validation if one is running (about 4.5 minutes): 10 minutes hold both.
    os.environ.setdefault("TORCH_ELASTIC_SHUTDOWN_TIMEOUT", "600")
    sys.stdout.flush()
    os.execv(sys.executable, cmd)


def world_size(gpus=1):
    return int(os.environ.get("WORLD_SIZE", gpus or 1))


class Dist:
    """This process's place in the job. With one process everything here is a no-op."""

    def __init__(self):
        self.world, self.rank = world_size(), int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.on, self.main = self.world > 1, self.rank == 0
        self.dev = torch.device("cpu")
        self.talk = None          # the group for numbers and objects from the CPU
        self.stepping = False     # train() is past its checks: a stop from here on is no refusal (train.refusals)

    def start(self, device, timeout_min):
        """nccl on GPUs, gloo on the CPU (the laptop test). The timeout covers GPU 0's validation and
        gate check, while the others wait."""
        if not self.on:
            return self
        if device not in ("cuda", "cpu"):
            raise SystemExit(f"several processes need CUDA or the CPU, not {device}")
        if device == "cuda":
            torch.cuda.set_device(self.local_rank)
            self.dev = torch.device("cuda", self.local_rank)
        kw = dict(device_id=self.dev) if device == "cuda" else {}
        tdist.init_process_group("nccl" if device == "cuda" else "gloo", timeout=timedelta(minutes=timeout_min), **kw)
        if device == "cuda":      # gloo, so that a few numbers from the CPU never wait for the GPU's queue
            os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")      # one machine (relaunch)
            self.talk = tdist.new_group(backend="gloo", timeout=timedelta(minutes=timeout_min))
        if not self.main:      # one log: the others print nothing (errors still go to stderr)
            sys.stdout = open(os.devnull, "w")
        return self

    def close(self):
        """The end of the job. After an error the group is left alone: destroying it waits for the other GPUs, which
        wait for this one, and the error itself would never be printed."""
        err = sys.exc_info()[1]
        if err is not None and not isinstance(err, SystemExit):
            traceback.print_exception(err)
            sys.stderr.flush()
            if self.on:
                os._exit(1)          # torch.distributed.run then ends the others
        elif self.on and tdist.is_initialized():
            tdist.destroy_process_group()

    def _reduce(self, xs, op):
        xs = [float(x) for x in xs]
        if not self.on or not xs:
            return xs
        t = torch.tensor(xs, dtype=torch.float64)
        tdist.all_reduce(t, op=op, group=self.talk)
        return t.tolist()

    def sum(self, xs):
        return self._reduce(xs, tdist.ReduceOp.SUM)

    def max(self, xs):
        return self._reduce(xs, tdist.ReduceOp.MAX)

    def add(self, t):
        """The tensor t added up over the GPUs, in place. On a GPU it goes over NCCL in the step's own stream, so the CPU does not wait for it, as sum() would."""
        if self.on:
            tdist.all_reduce(t)
        return t

    def gather(self, obj):
        """Every rank's obj, in rank order."""
        if not self.on:
            return [obj]
        out = [None] * self.world
        tdist.all_gather_object(out, obj, group=self.talk)
        return out

    def broadcast(self, obj):
        """Rank 0's obj, on every rank."""
        if not self.on:
            return obj
        box = [obj]
        tdist.broadcast_object_list(box, src=0)
        return box[0]

    def barrier(self):
        if self.on:
            tdist.barrier(**(dict(device_ids=[self.local_rank]) if self.dev.type == "cuda" else {}))


class Quiet:
    """Stands in for the run logger on ranks other than 0."""

    def __getattr__(self, name):
        return lambda *a, **k: None


# ---------- Sharding ----------
def parts_of(vla):
    """(part, those of its layers that are units of their own) for each sharded part of the model, in a fixed order."""
    out = [(vla.vision, list(vla.vision.vision_model.encoder.layers)), (vla.lm.hf.model, list(vla.lm.hf.model.layers))]
    if vla.action_parts:
        out.append((vla.expert, []))
    if vla.v2 is not None and vla.v2.value is not None:
        out.append((vla.v2.value, []))
    return out


def is_sharded(t):
    from torch.distributed.tensor import DTensor
    return isinstance(t, DTensor)


class Shards:
    """The model (and the self-flow teacher and the value expert's slow copy, if any) sharded over
    every rank. vla, teacher and value_ema come from vla.build(empty=True) and their deep copies:
    parameters on the meta device, buffers real. After this the parameters exist (uninitialised)
    on this rank's device; load_full or load_local fills them."""

    def __init__(self, vla, teacher, value_ema, dist, precision, reshard_after_forward=False, prefetch=False):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        self.dist, self.vla = dist, vla
        self.mesh = init_device_mesh(dist.dev.type, (dist.world,))
        # Weights gathered in bfloat16, gradients reduced in float32. Inputs are not cast: the LM's
        # residual stream and the rotary tables stay float32 under autocast, as with one GPU.
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if precision == "bf16" else None,
                                  reduce_dtype=torch.float32, cast_forward_inputs=False)
        mods = [m for m in (vla, teacher, value_ema) if m is not None]
        saved = [{n: b.detach().clone() for n, b in m.named_buffers()} for m in mods]
        hf = vla.lm.hf
        tied = hf.lm_head.weight is hf.model.embed_tokens.weight
        self.units, self.roots, self.model_units, self.raf = [], [], [], {}
        self.prefetch, self.early = False, []

        def shard(part, layers, raf, model, ignored=None):
            for m in layers + [part]:
                fully_shard(m, mesh=self.mesh, reshard_after_forward=raf, mp_policy=mp,
                            **(dict(ignored_params=ignored) if ignored and m is part else {}))
                self.units.append(m)
                self.raf[m] = raf
                if model:
                    self.model_units.append(m)
            self.roots.append(part)

        for part, layers in parts_of(vla):
            shard(part, layers, reshard_after_forward, True, {vla.lm.word_table} if part is vla.lm.hf.model else None)
        if teacher is not None:          # used once per step, without a graph: freed right after
            shard(teacher.expert, [], True, False)
        if value_ema is not None:
            shard(value_ema.value, [], True, False)
        for m in self.units:      # gradients summed over the ranks: the losses are divided by the step's counts
            m.set_gradient_divide_factor(1.0)
            m.set_force_sum_reduction_for_comms(True)       # a plain sum, which gloo (the laptop test) also has
        for m, buf in zip(mods, saved):
            m.to_empty(device=dist.dev)
            own = dict(m.named_buffers())
            with torch.no_grad():
                for n, b in buf.items():
                    own[n].copy_(b)
        if tied:      # to_empty makes new parameters, one per module: the output head is the word table again
            hf.lm_head.weight = hf.model.embed_tokens.weight
        table = vla.lm.word_table
        assert not tied or hf.lm_head.weight.data_ptr() == table.data_ptr(), "the output head is not the word table"
        # Each part is the root of its units on every rank, whichever runs first (rank 0 alone
        # runs the model during validation, possibly before the first training step).
        for r in self.roots:
            r._get_fsdp_state()._lazy_init()
        if prefetch:
            self.prefetch = self.prefetch_on([[part, *layers] for part, layers in parts_of(vla)])
        self.replicated = [p for p in vla.parameters() if not is_sharded(p) and p is not table]

    # -- weights
    @torch.no_grad()
    def load_full(self, module, full):
        """Rank 0's whole state dict (None on the others) into every rank's shards."""
        from torch.distributed.tensor import distribute_tensor
        for k, t in module.state_dict().items():
            src = full[k] if self.dist.main else None
            if is_sharded(t):
                buf = src.to(self.dist.dev, t.dtype) if src is not None else torch.empty(t.shape, dtype=t.dtype,
                                                                                         device=self.dist.dev)
                tdist.broadcast(buf, 0)
                t.to_local().copy_(distribute_tensor(buf, t.device_mesh, t.placements, src_data_rank=None).to_local())
            else:
                buf = src.to(self.dist.dev, t.dtype) if src is not None else torch.empty_like(t, device=self.dist.dev)
                tdist.broadcast(buf, 0)
                t.copy_(buf)

    def full(self, named):
        """Whole float tensors on rank 0's CPU ({} on the others) from a state dict of this rank's
        shards (every rank must call it)."""
        out = {}
        for k, t in named.items():
            w = t.full_tensor() if is_sharded(t) else t
            if self.dist.main:
                out[k] = w.detach().to("cpu", copy=True)
        return out

    def full_shadow(self, shadow):
        """The evaluation EMA (this rank's shards, train.EvalEma) whole, on rank 0's CPU."""
        from torch.distributed.tensor import DTensor
        params = dict(self.vla.named_parameters())
        out = {}
        for n, s in shadow.items():
            p = params[n]
            if is_sharded(p):
                w = DTensor.from_local(s.to(self.dist.dev), p.device_mesh, p.placements, run_check=False,
                                       shape=p.shape, stride=p.stride()).full_tensor()
            else:
                w = s
            if self.dist.main:
                out[n] = w.to("cpu", torch.float32, copy=True)
        return out

    # -- a step
    @torch.no_grad()
    def finish_grads(self, opt):
        """After the step's backward passes: the gradients of the groups at rate 0 are dropped (v1's
        requires_grad switch never makes them) and the replicated parts' gradients are summed over the
        ranks (FSDP has summed the sharded ones)."""
        for g in opt.param_groups:
            if g["lr"] == 0.0:
                for p in g["params"]:
                    p.grad = None
        self.sync_replicated()

    @torch.no_grad()
    def sync_replicated(self):
        """Sums the replicated parts' gradients over the ranks (one all-reduce). A weight with a
        gradient on any rank gets one on every rank."""
        ps = self.replicated
        has = self.dist.max([p.grad is not None for p in ps])
        grads = []
        for p, h in zip(ps, has):
            if h:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                grads.append(p.grad)
        if grads:
            from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
            flat = _flatten_dense_tensors(grads)
            tdist.all_reduce(flat)
            for g, s in zip(grads, _unflatten_dense_tensors(flat, grads)):
                g.copy_(s)

    @torch.no_grad()
    def clip(self, trainable, expert, clip, mode, value=(), value_clip=0.0):
        """train.clip_grads over shards: the squared norms of this rank's shards are summed over the
        ranks (the replicated gradients are the same on every rank and counted once). value_clip > 0
        (train.clip_with_value): the value expert's parameters (ids in `value`) are a group of their
        own, clipped at value_clip, and the return value gains its norm (None without value
        parameters): (total, backbone, expert, value)."""
        if value_clip > 0:
            vals = [p for p in trainable if id(p) in value]
            rest = [p for p in trainable if id(p) not in value]
            ex = set(expert) - set(value)
            groups = ([rest] if mode == "joint" else [[p for p in rest if id(p) not in ex], [p for p in rest if id(p) in ex]])
            norms = self._clip_groups(groups + [vals], [clip] * len(groups) + [value_clip])
            gv = norms.pop() if vals else None
            if mode == "joint":
                total, gb, ge = norms[0], None, None
            elif not any(id(p) in ex for p in rest):
                total, gb, ge = norms[0], norms[0], None
            else:
                total, gb, ge = torch.sqrt(norms[0] ** 2 + norms[1] ** 2), norms[0], norms[1]
            return (total if gv is None else torch.sqrt(total ** 2 + gv ** 2)), gb, ge, gv
        groups = [trainable] if mode == "joint" else [[p for p in trainable if id(p) not in expert],
                                                      [p for p in trainable if id(p) in expert]]
        norms = self._clip_groups(groups, [clip] * len(groups))
        if mode == "joint":
            return norms[0], None, None
        gb, ge = norms
        if not any(id(p) in expert for p in trainable):
            return gb, gb, None
        return torch.sqrt(gb ** 2 + ge ** 2), gb, ge

    def _squares(self, gs):
        """The sum of the squares of every number in gs, in float32: all the norms in a few GPU operations, not three a tensor."""
        gs = [g.float() for g in gs if g.numel()]
        if not gs:
            return torch.zeros((), device=self.dist.dev)
        return torch.stack(torch._foreach_norm(gs)).pow(2).sum()

    def _clip_groups(self, groups, clips):
        """Each group's global gradient norm (sharded squares summed over the ranks in one all-reduce,
        replicated ones counted once) and its gradients scaled down to at most its clip."""
        sq = [(self._squares([V.local(p.grad) for p in ps if is_sharded(p.grad)]),
               self._squares([p.grad for p in ps if not is_sharded(p.grad)])) for ps in groups]
        flat = torch.stack([s for s, _ in sq])
        tdist.all_reduce(flat)
        norms = [torch.sqrt(flat[i] + sq[i][1]) for i in range(len(groups))]
        for ps, n, clip in zip(groups, norms, clips):
            coef = torch.clamp(clip / (n + 1e-6), max=1.0)
            gs = [V.local(p.grad) for p in ps]
            if gs:
                torch._foreach_mul_(gs, coef.to(gs[0].device))
        return norms

    AHEAD = 2             # units gathered ahead of the one that runs

    @staticmethod
    def prefetch_on(chains) -> bool:
        """--prefetch-fsdp 1: each unit's forward pass also starts the gathers of the next AHEAD units of its part (FSDP2
        alone starts a unit's gather when that unit runs). Never into another part: every part is a root with its own
        streams, which wait for the optimiser at the root's own first forward pass. False, with a note, where this torch
        lacks the calls (they are FSDP2's public ones: set_modules_to_forward_prefetch, unshard(async_op=))."""
        units = [m for c in chains for m in c]
        if not all(callable(getattr(m, "set_modules_to_forward_prefetch", None)) and callable(getattr(m, "unshard", None))
                   and "async_op" in inspect.signature(m.unshard).parameters for m in units):
            print(f"WARNING --prefetch-fsdp: torch {torch.__version__} has no FSDP2 prefetch calls; the run goes on without", flush=True)
            return False
        for c in chains:
            for k, m in enumerate(c):
                if c[k + 1:]:
                    m.set_modules_to_forward_prefetch(c[k + 1:k + 1 + Shards.AHEAD])
        return True

    def reshard(self, ahead=False):
        """After the optimiser step: no unit keeps gathered weights from before the step. ahead (with prefetch, when another
        step follows): the gathers of the new weights start here and run beside the EMAs, the log and the wait for the batch;
        each is taken by its unit's next forward pass. The copy out of the shards is queued behind the optimiser step on the
        same stream (FSDPCommContext.get_all_gather_streams with async_op), and the shards stay the module's weights until
        then, so the EMAs, a checkpoint and rank0() read what they read without it. Every rank starts them in one order."""
        for h in self.early:       # one that no forward pass took holds the weights of before this step: finish it, free it
            h.wait()
        self.early = []
        for m in self.units:
            m.reshard()
        if self.prefetch and ahead:
            self.early = [m.unshard(async_op=True) for m in self.model_units]

    def hold(self, on):
        """--keep-gathered 1: on, the LM's and the vision encoder's units keep their gathered weights after a backward pass, because the same step runs them
        once more (the image-text batch, or another micro-batch) on the same weights; that pass then gathers nothing. Off: they free them, as always.
        The gradients are sent as without it. reshard() after the optimiser step frees all, whatever this says."""
        for part, layers in parts_of(self.vla)[:2]:
            for m in (part, *layers):
                m.set_reshard_after_backward(not on, recurse=False)

    @contextlib.contextmanager
    def rank0(self, every=False):
        """Rank 0 alone runs the model inside (validation, the gate check): every rank first gathers
        every unit of the model, so rank 0's passes make no collective call; at the end every rank
        frees them again and rank 0 forgets the order of those passes (FSDP prefetches by it).
        every (train.py --parallel-val): every rank runs the model inside, each on its own batches, as many as it likes,
        since none of its passes waits for another rank. The slow copies (the teacher, the value copy) stay sharded: no
        validation may run them."""
        for m in self.model_units:
            m.set_reshard_after_forward(False, recurse=False)
        for m in self.model_units:
            m.unshard()
        try:
            yield self.dist.main or every
        finally:
            self.dist.barrier()
            if self.dist.main or every:
                for r in self.roots:
                    if r in self.model_units:
                        r.reset_iter_state()
            for m in self.model_units:
                m.reshard()
                m.set_reshard_after_forward(self.raf[m], recurse=False)


def optimizer_groups(groups, decay=(), weight_decay=0.0):
    """AdamW's parameter groups, at rate 0 until the schedule sets it. With weight decay each group becomes two of the
    same name (the rates go by name): the weights in `decay`, and the rest at 0. Without it: one each, as before."""
    out = []
    for name, ps in groups.items():
        parts = [(ps, 0.0)] if not weight_decay else [([p for p in ps if id(p) in decay], float(weight_decay)),
                                                      ([p for p in ps if id(p) not in decay], 0.0)]
        out += [dict(params=q, lr=0.0, name=name, weight_decay=wd) for q, wd in parts if q]
    return out


def load_opt(opt, sd):
    """The optimiser's saved state, with this run's weight decay and this run's kernel (load_state_dict brings back the saved
    ones, and it puts the step counts where the saved groups' kernel wants them: on the GPU for fused, on the CPU for foreach)."""
    now = [{k: g.get(k) for k in ("weight_decay", "foreach", "fused")} for g in opt.param_groups]
    kernel = lambda g, own: {**g, "foreach": own["foreach"], "fused": own["fused"]}
    opt.load_state_dict({**sd, "param_groups": [kernel(g, own) for g, own in zip(sd["param_groups"], now)]
                         if len(now) == len(sd["param_groups"]) else sd["param_groups"]})
    for g, own in zip(opt.param_groups, now):
        g.update(own)


@torch.no_grad()
def not_finite(norm, dist):
    """--async-opt-sync 1: 1.0 if the step's gradient norm is NaN or infinite on any GPU, else 0.0, a float32 tensor on the GPU that nobody has to wait for. Exactly 0 or 1
    (a maximum, not a sum): the fused kernel leaves everything as it is at 1.0 and at no other number."""
    bad = (~torch.isfinite(V.local(norm.detach()))).to(torch.float32).reshape(())
    if dist.on:
        tdist.all_reduce(bad, op=tdist.ReduceOp.MAX)
    return bad


class LocalAdamW(torch.optim.AdamW):
    """--async-opt-sync 1: torch's AdamW, its state and its kernels, but each kernel gets this rank's shards themselves and not DTensors, whose every call goes through their
    dispatcher. The rule works number by number, so a shard's update needs no other shard."""

    @torch.no_grad()
    def step(self, found=None):
        """found: not_finite's flag. At 1.0 no weight, moment or step count changes, decided on the GPU inside the fused kernel, as torch.amp.GradScaler has it. A group
        without that kernel cannot, so then the flag is read first."""
        from torch.optim.adamw import adamw
        if found is not None and not all(g["fused"] for g in self.param_groups):
            if found.item() != 0:
                return
            found = None
        for g in self.param_groups:
            lists = [[] for _ in range(6)]           # weights, gradients, both moments, the largest second ones (amsgrad: none), step counts
            self._init_group(g, *lists)
            adamw(*([V.local(t) for t in x] for x in lists), found_inf=found, beta1=g["betas"][0], beta2=g["betas"][1],
                  **{k: g[k] for k in ("lr", "weight_decay", "eps", "amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused")})


def optimizer(groups, decay=(), weight_decay=0.0, fused=False, local=False):
    """AdamW as on one GPU (optimizer_groups), with each group split into its sharded and its replicated
    weights. decay: the ids of the weights that get weight_decay (train.decay_ids). fused (--fused-adamw): the same update in
    one kernel a group, as on one GPU; where torch has none for these weights (their device, a weight that is not a float),
    the usual foreach update, with a note. local (--async-opt-sync): LocalAdamW, with that kernel."""
    pg = []
    for g in optimizer_groups(groups, decay, weight_decay):
        for sub in ([p for p in g["params"] if is_sharded(p)], [p for p in g["params"] if not is_sharded(p)]):
            if sub:
                pg.append(dict(g, params=sub))
    make = lambda **kernel: (LocalAdamW if local else torch.optim.AdamW)([dict(g) for g in pg], betas=(0.9, 0.95), weight_decay=0.0, **kernel)
    if fused or local:
        try:      # torch itself looks at the weights in the first step(), too late to choose the other kernel
            from torch.optim.optimizer import _device_dtype_check_for_fused as check
            for g in pg:
                for p in g["params"]:
                    check(p)
            return make(fused=True)
        except (ImportError, RuntimeError) as e:
            print(f"WARNING {'--async-opt-sync' if local else '--fused-adamw'}: {e}; the foreach update instead", flush=True)
    return make(foreach=True)


@torch.no_grad()
def copy_module(dst, src):
    """dst's weights and buffers from src (the same layout, sharded alike): the teacher and the slow
    value copy at the start."""
    s = src.state_dict()
    for k, t in dst.state_dict().items():
        V.local(t).copy_(V.local(s[k]))


# ---------- Checkpoints ----------
def local_tree(x):
    """A nested dict or list with every sharded tensor replaced by this rank's shard, on the CPU."""
    if is_sharded(x):
        return x.to_local().detach().to("cpu", copy=True)
    if torch.is_tensor(x):
        return x.detach().to("cpu", copy=True) if x.device.type != "cpu" else x.detach().clone()
    if isinstance(x, dict):
        return {k: local_tree(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(local_tree(v) for v in x)
    return x


def local_state(module, skip=()):
    return {k: local_tree(v) for k, v in module.state_dict().items() if k not in skip}


@torch.no_grad()
def load_local(module, sd):
    """This rank's saved shards back into a module sharded the same way."""
    own = module.state_dict()
    missing = set(own) - set(sd)
    if missing:
        raise SystemExit(f"the sharded checkpoint lacks {sorted(missing)[:5]}")
    for k, t in own.items():
        V.local(t).copy_(sd[k])


def load_optimizer(opt, sd):
    """An optimiser state saved with local_tree, back onto sharded weights."""
    from torch.distributed.tensor import DTensor
    params = [p for g in opt.param_groups for p in g["params"]]
    state = {}
    for i, st in sd["state"].items():
        p = params[int(i)]
        state[i] = {k: (DTensor.from_local(v.to(V.local(p).device), p.device_mesh, p.placements, run_check=False,
                                           shape=p.shape, stride=p.stride())
                        if is_sharded(p) and torch.is_tensor(v) and v.dim() else v) for k, v in st.items()}
    load_opt(opt, dict(state=state, param_groups=sd["param_groups"]))


def table_keys(vla):
    """The state-dict names of the word table (with its tied output head): saved by rank 0 only."""
    ptr = V.local(vla.lm.word_table).data_ptr()
    return {k for k, t in vla.state_dict().items() if not is_sharded(t) and t.data_ptr() == ptr}


def repair(folder: Path):
    """A save that stopped between its two renames leaves the new copy as .tmp or the old one as .old."""
    tmp, old = folder.with_name(folder.name + ".tmp"), folder.with_name(folder.name + ".old")
    if not (folder / "meta.pt").exists():
        for c in (tmp, old):
            if (c / "meta.pt").exists():
                shutil.rmtree(folder, ignore_errors=True)
                c.rename(folder)
                break
    shutil.rmtree(old, ignore_errors=True)


def older(folder: Path):
    """The older checkpoints beside folder (<folder>-step<step>), oldest first."""
    return sorted(p for p in folder.parent.glob(f"{folder.name}-step*") if p.is_dir())


def save(folder: Path, dist, rank_state, meta, keep=1):
    """One file per rank and meta.pt (written last), into folder.tmp, which then replaces folder. keep > 1: the
    keep - 1 checkpoints before it stay beside it as <folder>-step<step>; to go back to one, rename it to folder."""
    for step in save_steps(folder, dist, rank_state, meta, keep):
        step()
        dist.barrier()


def save_steps(folder: Path, dist, rank_state, meta, keep=1):
    """save()'s three steps on this rank. No rank may begin one before every rank has ended the one before it; until the last
    has renamed the new copy, the checkpoint of before stands as it was."""
    tmp, old = folder.with_name(folder.name + ".tmp"), folder.with_name(folder.name + ".old")

    def prepare():
        if dist.main:
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)

    def write():
        torch.save(rank_state, tmp / f"rank{dist.rank:03d}.pt")

    def commit():
        if not dist.main:
            return
        torch.save(dict(meta, world=dist.world), tmp / "meta.pt")
        shutil.rmtree(old, ignore_errors=True)
        if folder.exists():
            folder.rename(old)
        tmp.rename(folder)
        if keep > 1 and (old / "meta.pt").exists():
            was = torch.load(old / "meta.pt", map_location="cpu", weights_only=False)["step"]
            if was != meta["step"]:                   # the last save of a run may repeat the one before it
                aside = folder.with_name(f"{folder.name}-step{was:07d}")
                shutil.rmtree(aside, ignore_errors=True)
                old.rename(aside)
        shutil.rmtree(old, ignore_errors=True)
        for p in older(folder)[: -(keep - 1) or None]:
            shutil.rmtree(p, ignore_errors=True)
    return prepare, write, commit


@torch.no_grad()
def snapshot(tree):
    """A nested state as it is now, on the CPU, for a thread to write while training goes on: no tensor, list or dict of it is
    training's own any more. Tensors that share memory (the word table and the output head) still do, so the file is the one
    that a save on the spot would write."""
    memory, seen = {}, {}

    def go(x):
        if torch.is_tensor(x):
            s = x.untyped_storage()
            if s._cdata not in memory:           # torch.save tells memory apart by the same number
                memory[s._cdata] = s.clone() if x.device.type == "cpu" else s.cpu()
            return torch.empty(0, dtype=x.dtype).set_(memory[s._cdata], x.storage_offset(), x.size(), x.stride())
        if isinstance(x, dict):
            out = copy.copy(x)                   # a state dict stays one, with its version numbers
            for k, v in x.items():
                out[k] = go(v)
            return out
        if type(x) in (list, tuple):
            return type(x)(go(v) for v in x)
        return copy.deepcopy(x, seen)
    out = go(tree)
    memory.clear()                               # go holds itself, so only a full collection would free the copies
    return out


class BackgroundSave:
    """One checkpoint at a time, written by a thread while training goes on (train.py --async-save). The state it gets is a copy
    already (local_tree, snapshot). On several GPUs every rank writes its own file, and the threads agree over a gloo group of
    their own after each step of the save, so that the training's own messages are never mixed with theirs: the new
    checkpoint replaces the old one only when every rank's file is whole, and a failure on one rank is a failure on all.
    start() waits for the save before it, as join() does; both raise what that one failed of. failed() does not wait."""

    def __init__(self, dist, timeout_min=180):
        self.dist, self.thread, self.error, self.what = dist, None, None, ""
        self.talk = tdist.new_group(backend="gloo", timeout=timedelta(minutes=timeout_min)) if dist.on else None

    def start(self, what, steps):
        """what: for the message of a failure; steps: the save as functions, on every rank the same number (save_steps)."""
        self.join()
        self.what = what
        self.thread = threading.Thread(target=self._run, args=(list(steps),), name="checkpoint", daemon=True)
        self.thread.start()

    def _run(self, steps):
        try:
            while steps:
                step, error = steps.pop(0), None          # popped, so that the state goes as soon as it is written
                try:
                    step()
                except Exception as e:
                    error = e
                del step
                if self.dist.on:
                    bad = torch.tensor([float(error is not None)])
                    tdist.all_reduce(bad, op=tdist.ReduceOp.MAX, group=self.talk)
                    if error is None and bad.item():
                        error = RuntimeError("another GPU's process could not write its part")
                if error is not None:
                    raise error
        except BaseException as e:
            self.error = e

    def failed(self) -> bool:
        return self.error is not None

    def writing(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def join(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            error, self.error = self.error, None
            raise RuntimeError(f"{self.what} could not be written: {error}. The checkpoint before it stays as it is") from error


def load(folder: Path, dist):
    """(meta, this rank's state, rank 0's state for the word table)."""
    meta = torch.load(folder / "meta.pt", map_location="cpu", weights_only=False)
    if meta["world"] != dist.world:
        raise SystemExit(f"the checkpoint was made on {meta['world']} GPUs, this job has {dist.world}; resume "
                         "with the same number (or start a new --run-id)")
    own = torch.load(folder / f"rank{dist.rank:03d}.pt", map_location="cpu", weights_only=False, mmap=True)
    first = own if dist.main else torch.load(folder / "rank000.pt", map_location="cpu", weights_only=False, mmap=True)
    if own["step"] != meta["step"]:
        raise SystemExit(f"rank {dist.rank}'s checkpoint file is from step {own['step']}, meta.pt from {meta['step']}")
    return meta, own, first
