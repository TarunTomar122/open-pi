"""The sharded checkpoint of a run on several GPUs (ckpt/sharded: meta.pt, rank000.pt ...) -> one file, as a run on one GPU writes it.

  python tools/join_fsdp_shards.py --sharded <run>/ckpt/sharded --out <new run>/ckpt/latest.pt [--expect-step 98500]     # train.py --gpus 1 resumes it
  python tools/join_fsdp_shards.py --sharded <run>/ckpt/sharded --out <run>/weights/ema.pt --ema-only                     # the evaluation EMA alone, to serve

No GPU and no process group. Nothing is trained or rounded: a weight that FSDP2 cut (multigpu.parts_of) is its pieces in rank order, one that is whole
on every GPU must be the same on all of them. AdamW's groups are one-GPU groups again (multigpu.optimizer puts the cut weights of a group before
the whole ones), so its weights get new numbers. The model's names and shapes come from the checkpoint's own arguments, built without memory.
Random streams: GPU 0's. The draws of the data follow from the seed and the step, so they need nothing.
--ema-only writes final.pt's layout as --merged-final does: "model" is the EMA (with the word table, which has none), "ema" the same tensors once more, without
the optimiser. sim_server.py --ema serves it; so does the server without --ema, which then calls the weights raw.

It stops, and writes nothing under --out, when a file is missing, a step differs, a tensor is missing, left over, of another shape or not finite. The
written file is read back and compared with the pieces before it gets its name. It needs the memory of the file it writes (latest.pt of the 1.7B run: about 43 GB, --ema-only: 11.5).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "stages" / "02-base-vla"), str(REPO / "stages" / "06-v2-data")]
TABLE = "lm.hf.model.embed_tokens.weight"
RANK_PARTS = {"step", "model", "opt", "gen", "torch_rng", "vgen", "ema", "v2", "eval_ema"}          # what train.py writes for each GPU


def layout(args: dict):
    """The model of the checkpoint's arguments, without memory for its weights: (names FSDP2 cuts, {name: shape} of the parameters, all names of the
    state dict, AdamW's one-GPU groups as names)."""
    import multigpu as MG
    import train as T
    import vla as V
    vla = V.build_from_args(args, stage=args["stage"], empty=True)
    table, decay = vla.lm.word_table, float(args.get("weight_decay") or 0.0)
    name = {id(p): n for n, p in vla.named_parameters()}
    cut = {name[id(p)] for part, _ in MG.parts_of(vla) for p in part.parameters() if p is not table}
    groups = MG.optimizer_groups(T.groups_of(vla)[0], T.decay_ids(vla) if decay else set(), decay)
    return cut, {n: tuple(p.shape) for n, p in vla.named_parameters()}, set(vla.state_dict()), [[name[id(p)] for p in g["params"]] for g in groups]


class Joiner:
    """The pieces of every tensor, put together and checked; tensors: how many."""

    def __init__(self, world):
        self.world, self.tensors, self.numbers, self.made, self.order = world, 0, 0, [], []          # order: the optimiser's names in the joined numbering

    def join(self, what, pieces, cut, shape=None):
        """One tensor from every GPU's piece of it."""
        if any(p.dtype != pieces[0].dtype for p in pieces):
            sys.exit(f"{what}: the GPUs have other dtypes")
        if cut and pieces[0].dim():
            if any(p.shape[1:] != pieces[0].shape[1:] for p in pieces):
                sys.exit(f"{what}: the GPUs' pieces do not fit together: {[tuple(p.shape) for p in pieces]}")
            out = torch.cat(list(pieces))
            if [len(p) for p in pieces] != [len(c) for c in out.chunk(self.world)] + [0] * (self.world - len(out.chunk(self.world))):
                sys.exit(f"{what}: not cut as FSDP2 cuts it: {[len(p) for p in pieces]}")
        else:
            if not all(torch.equal(p, pieces[0]) for p in pieces[1:]):
                sys.exit(f"{what}: whole on every GPU, but not the same on all of them")
            out = pieces[0].clone()
        if shape is not None and tuple(out.shape) != tuple(shape):
            sys.exit(f"{what}: {tuple(out.shape)}, the model has {tuple(shape)}")
        if out.is_floating_point() and not torch.isfinite(out).all():
            sys.exit(f"{what}: not every number is finite")
        self.tensors, self.numbers = self.tensors + 1, self.numbers + out.numel()
        self.made.append((what, pieces, cut))
        return out

    def named(self, what, dicts, cut, shapes=None):
        """{name: tensor} from every GPU's own, which must have the same names."""
        if any(d.keys() != dicts[0].keys() for d in dicts):
            sys.exit(f"{what}: the GPUs have other names: {sorted(set().union(*dicts) - set.intersection(*map(set, dicts)))[:5]}")
        return {n: self.join(f"{what} {n}", [d[n] for d in dicts], n in cut, (shapes or {}).get(n)) for n in dicts[0]}


def read(folder: Path, expect_step=None):
    """(meta, every GPU's state), all of one step."""
    if not (folder / "meta.pt").exists():
        sys.exit(f"no {folder / 'meta.pt'}: not a whole sharded checkpoint")
    meta = torch.load(folder / "meta.pt", map_location="cpu", weights_only=False)
    have, want = sorted(p.name for p in folder.glob("rank*.pt")), [f"rank{r:03d}.pt" for r in range(meta["world"])]
    if have != want:
        sys.exit(f"{folder} has {have}, a run on {meta['world']} GPUs writes {want}")
    ranks = [torch.load(folder / n, map_location="cpu", weights_only=False, mmap=True) for n in want]
    steps = [meta["step"], *(r["step"] for r in ranks)]
    if len(set(steps)) > 1:
        sys.exit(f"the files are of different steps: meta.pt {steps[0]}, the GPUs {steps[1:]}")
    if expect_step is not None and steps[0] != expect_step:
        sys.exit(f"the checkpoint is of step {steps[0]}, not {expect_step}")
    if any(r.keys() != ranks[0].keys() for r in ranks) or set(ranks[0]) - RANK_PARTS:
        sys.exit(f"parts this tool does not know, or not on every GPU: {[sorted(r) for r in ranks]}")
    return meta, ranks


def optimiser(j: Joiner, ranks, cut, shapes, groups, step):
    """AdamW's state in the one-GPU numbering. A run with --freeze-backbone-at has more groups, cut from these where a weight's side changes
    (train.split_optimizer), and so has the joined one."""
    opts = [r["opt"] for r in ranks]
    if any(o["param_groups"] != opts[0]["param_groups"] or o["state"].keys() != opts[0]["state"].keys() for o in opts):
        sys.exit("the GPUs' optimisers have other groups or weights")
    of = [(i, g) for g in opts[0]["param_groups"] for i in g["params"]]
    order = [n for g in groups for part in ([n for n in g if n in cut], [n for n in g if n not in cut]) for n in part]
    if len(of) != len(order) or set(opts[0]["state"]) - {i for i, _ in of}:
        sys.exit(f"the optimiser has {len(of)} weights, the model {len(order)}")
    was, state, out, k = dict(zip(order, of)), {}, [], 0
    for names in groups:
        for _, run in itertools.groupby(names, lambda n: was[n][1]["name"]):
            run = list(run)
            out.append(dict(was[run[0]][1], params=list(range(k, k + len(run)))))
            if any({**was[n][1], "params": 0} != {**out[-1], "params": 0} for n in run):
                sys.exit(f"the optimiser's groups are not this model's: {out[-1]['name']}")
            for n in run:
                at = was[n][0]
                j.order.append(n)
                if at in opts[0]["state"]:
                    if any(o["state"][at].keys() != opts[0]["state"][at].keys() for o in opts):
                        sys.exit(f"the optimiser's state of {n} differs between the GPUs")
                    state[k] = {key: j.join(f"optimiser {key} of {n}", [o["state"][at][key] for o in opts], n in cut and v.dim() > 0, shapes[n] if v.dim() else ())
                                if torch.is_tensor(v) else v for key, v in opts[0]["state"][at].items()}
                    if not 0 <= float(state[k]["step"]) <= step:
                        sys.exit(f"the optimiser's step of {n} is {float(state[k]['step']):g}, the checkpoint's {step}")
                k += 1
    return dict(opts[0], state=state, param_groups=out)


def join(folder: Path, ema_only=False, expect_step=None) -> tuple[dict, Joiner]:
    """(the whole checkpoint, the joiner that knows its pieces)."""
    meta, ranks = read(folder, expect_step)
    cut, shapes, names, groups = layout(meta["args"])
    j, first = Joiner(meta["world"]), ranks[0]
    if any(r["model"].keys() - first["model"].keys() for r in ranks):
        sys.exit("a GPU has weights that GPU 0 lacks")
    tables = {n for n in first["model"] if all(n not in r["model"] for r in ranks[1:])} if len(ranks) > 1 else {
        n for n, t in first["model"].items() if t.data_ptr() == first["model"][TABLE].data_ptr()}          # the word table and the head tied to it: GPU 0's file only
    if TABLE not in tables or any(first["model"][n].shape != first["model"][TABLE].shape or not torch.equal(first["model"][n], first["model"][TABLE]) for n in tables):
        sys.exit(f"GPU 0 alone has {sorted(tables)}: not the word table and its copy")
    if names != set(first["model"]):
        sys.exit(f"the model of the checkpoint's arguments has other weights: {sorted(names ^ set(first['model']))[:5]}")
    table = j.join(f"model {TABLE}", [first["model"][TABLE]], False, shapes[TABLE])
    trained = shapes.keys() - tables
    shadow = None
    if "eval_ema" in first:
        shadow = j.named("average", [r["eval_ema"]["shadow"] for r in ranks], cut, shapes)
        if set(shadow) != trained:
            sys.exit(f"the evaluation EMA has other weights than the model: {sorted(set(shadow) ^ trained)[:5]}")
        info = {k: v for k, v in first["eval_ema"].items() if k != "shadow"}
        if any({k: v for k, v in r["eval_ema"].items() if k != "shadow"} != info for r in ranks):
            sys.exit("the GPUs' evaluation EMAs have other settings")
    elif ema_only:
        sys.exit("--ema-only: this run kept no evaluation EMA (train.py --eval-ema)")

    skip = set(shadow) if ema_only else set()
    rest = j.named("model", [{n: t for n, t in r["model"].items() if n not in tables | skip} for r in ranks], cut, shapes)
    model = {n: table if n in tables else shadow[n] if n in skip else rest[n] for n in first["model"]}
    about = {k: v for k, v in meta.items() if k != "world"}
    if ema_only:
        return dict(model=model, ema=shadow, ema_info={k: info[k] for k in ("decay", "every", "updates")}, **about,
                    note="the evaluation EMA of a sharded checkpoint, also in the place of the weights (tools/join_fsdp_shards.py --ema-only)"), j
    out = dict(model=model, opt=optimiser(j, ranks, cut, shapes, groups, meta["step"]), gen=first["gen"], torch_rng=first["torch_rng"], **about)
    if "vgen" in first:
        out["vgen"] = first["vgen"]
    if "ema" in first:                       # the self-flow teacher: expert.* and video.*
        out["ema"] = j.named("teacher", [r["ema"] for r in ranks], cut, shapes)
    if "v2" in first:
        same = lambda r: {k: v for k, v in r["v2"].items() if k not in ("ema", "qgen")}
        if any(same(r) != same(first) for r in ranks):
            sys.exit("the GPUs' advantage buffers or outcome counts differ")
        slow = [r["v2"].get("ema") for r in ranks]
        if any((s is None) != (slow[0] is None) for s in slow):
            sys.exit("not every GPU has the value expert's slow copy")
        out["v2"] = dict(first["v2"], ema=slow[0] and j.named("slow copy", slow, {n.removeprefix("v2.") for n in cut}, {n.removeprefix("v2."): s for n, s in shapes.items()}))
    if shadow is not None:
        out["eval_ema"] = dict(shadow=shadow, **info)
    return out, j


def tensors_of(ck: dict) -> dict:
    """{as Joiner.join calls it: tensor} of a joined checkpoint, without the head that is the word table."""
    out = {f"model {n}": t for n, t in ck["model"].items()}
    out |= {f"average {n}": t for n, t in (ck["eval_ema"]["shadow"] if "eval_ema" in ck else ck["ema"] if "ema_info" in ck else {}).items()}
    if "ema_info" not in ck:
        out |= {f"teacher {n}": t for n, t in ck.get("ema", {}).items()}
        out |= {f"slow copy {n}": t for n, t in ((ck.get("v2") or {}).get("ema") or {}).items()}
    return out


def read_back(path: Path, j: Joiner, step) -> int:
    """The written file against the pieces themselves; how many tensors were compared."""
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if ck["step"] != step:
        sys.exit(f"{path}: written with step {ck['step']}, not {step}")
    have = tensors_of(ck) | {f"optimiser {k} of {j.order[i]}": t for i, st in ck.get("opt", {}).get("state", {}).items() for k, t in st.items() if torch.is_tensor(t)}
    for what, pieces, cut in j.made:
        t, at = have[what], 0
        if t.dtype != pieces[0].dtype:
            sys.exit(f"{path}: {what} was written with another dtype")
        for p in pieces:
            if not torch.equal(t[at:at + len(p)] if cut else t, p):
                sys.exit(f"{path}: {what} is not what the GPUs held")
            at += len(p) if cut else 0
    return len(j.made)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sharded", type=Path, required=True, help="the folder with meta.pt and one file per GPU")
    ap.add_argument("--out", type=Path, required=True, help="the file to write; it must not exist")
    ap.add_argument("--ema-only", action="store_true", help="only the evaluation EMA, to serve or evaluate; nothing can be trained on from it")
    ap.add_argument("--expect-step", type=int, default=None, help="stop if the checkpoint is of another step")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.out.exists():
        sys.exit(f"{a.out} exists already: nothing is written over")
    if a.out.resolve().parent.name.startswith("sharded"):
        sys.exit(f"{a.out} lies in a sharded checkpoint's folder, where no reader looks for a whole one (vla.read_checkpoint)")
    ck, j = join(a.sharded, a.ema_only, a.expect_step)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".joining")
    try:
        with open(tmp, "wb") as h:
            torch.save(ck, h)
            h.flush()
            os.fsync(h.fileno())
        compared = read_back(tmp, j, ck["step"])
        os.replace(tmp, a.out)
    finally:
        tmp.unlink(missing_ok=True)
    if a.out.name == "latest.pt":
        (a.out.parent / "step.json").write_text(json.dumps(dict(step=ck["step"])) + "\n")          # as train.py's saved_at
    print("JOINED " + json.dumps(dict(step=ck["step"], gpus=j.world, ema_only=a.ema_only, tensors=j.tensors, numbers=j.numbers, read_back=compared,
                                      optimiser_weights=len(ck["opt"]["state"]) if "opt" in ck else 0, gb=round(a.out.stat().st_size / 1e9, 3), seconds=round(time.time() - t0))), flush=True)


if __name__ == "__main__":
    main()
