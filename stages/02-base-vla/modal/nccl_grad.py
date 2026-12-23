"""test_multigpu.py's gradient check on GPUs with NCCL (v2_smoke.py runs it; V2.md, section 6b).

Two processes against one on the same batch at the same noise, as `worker_gradients` in
test_multigpu.py does on the CPU with gloo: the small random model (the classes of the full-size
model), the smoke data root, FSDP2 shards in float32 with TF32 off, so the only differences left
are the order of the sums. Prints one JSON line on rank 0 with the largest relative difference
over every gradient and the part it sits in. Run from the repository root:

  python -m torch.distributed.run --standalone --nproc_per_node=2 stages/02-base-vla/modal/nccl_grad.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import multigpu as MG  # noqa: E402
import smoke_data  # noqa: E402
import test_stage2 as T2  # noqa: E402
import vla as V  # noqa: E402
from batches import RobotSamples, TextSamples, collate  # noqa: E402
from imagetext_loader import ImageTextRecords  # noqa: E402
from loader import BridgeFrames  # noqa: E402

DATA = V.REPO / "outputs" / "smoke" / "data"
LM = "qwen3"


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist = MG.Dist().start("cuda", 10)
    if dist.main:
        smoke_data.make_root(DATA)
    dist.barrier()
    dev = dist.dev
    p = T2.prompter(LM)
    tds = TextSamples(ImageTextRecords("train", root=DATA), p, 160, seed=0)
    tb = collate([tds[(i, i)] for i in range(4)])
    rb = collate([RobotSamples(BridgeFrames("train", root=DATA), p, T2.fast())[(i * 7, i)] for i in range(4)])
    on = lambda b: {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    tb, rb = on(tb), on(rb)
    g = torch.Generator().manual_seed(5)
    noise, tau = torch.randn(4, V.CHUNK, V.ACT_DIM, generator=g).to(dev), torch.rand(4, generator=g).to(dev)
    n_text, n_fast = float((tb["text_tgt"] >= 0).sum()), float((rb["fast_tgt"] >= 0).sum())
    n_flow = float(rb["action_mask"].float().sum())

    def loss(m, rows):
        pick = lambda b: {k: (v[rows] if torch.is_tensor(v) and v.dim() and v.shape[0] == 4 else v) for k, v in b.items()}
        t, r = pick(tb), pick(rb)
        out = m.text_loss(t)["text_sum"] / n_text
        feats = m.vision_features(r["image"])
        h, kv = m.lm(m.lm_inputs(r, img=m.projector(feats)), r["attn"], r["pos"], capture=True)
        sel = r["fast_tgt"] >= 0
        out = out + F.cross_entropy(m.fast_head(h[sel]).float(), r["fast_tgt"][sel], reduction="sum") / n_fast
        ctx = m.expert.context(kv, r["pos"], r["read_mask"], m.lm.rope)
        return out + m.flow_terms(ctx, r, None, tau=tau[rows], noise=noise[rows])["flow_sum"] / n_flow

    # the one-GPU reference: the whole batch on this rank's GPU
    ref = V.build(LM, "2b", weights="random", tiny=True, seed=0).to(dev).train()
    ref.lm.word_table.requires_grad_(False)
    loss(ref, slice(0, 4)).backward()
    want = {k: q.grad.detach().cpu() for k, q in ref.named_parameters() if q.grad is not None}
    full = {k: v.detach().cpu() for k, v in ref.state_dict().items()}
    del ref
    # the same weights in FSDP2 shards over both GPUs, each GPU on its half of the batch
    sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True)
    sh = MG.Shards(sk, None, None, dist, "fp32")
    sh.load_full(sk, full if dist.main else None)
    sk.train()
    sk.lm.word_table.requires_grad_(False)
    loss(sk, slice(2 * dist.rank, 2 * dist.rank + 2)).backward()
    opt = MG.optimizer({"all": [q for q in sk.parameters() if q.requires_grad]})
    for grp in opt.param_groups:
        grp["lr"] = 1.0
    sh.finish_grads(opt)
    got = sh.full({k: q.grad for k, q in sk.named_parameters() if q.grad is not None})
    if dist.main:
        rel = {k: float((got[k].float() - want[k].float()).abs().max() / (want[k].float().abs().max() + 1e-12))
               for k in want}
        size = {k: float(want[k].float().abs().max()) for k in want}
        part = lambda k: k.split(".")[0]
        part_max = {}
        for k, v in size.items():
            part_max[part(k)] = max(part_max.get(part(k), 0.0), v)
        # A gradient that is zero in exact arithmetic (an attention key bias: the softmax ignores a
        # constant added to every key) is rounding noise on both sides, so its relative difference
        # says nothing. Such tensors (largest reference entry under 1e-6 of their part's largest) are
        # listed apart; every other tensor must agree to 1e-5, as in the gloo test.
        noise = {k for k in want if size[k] < 1e-6 * part_max[part(k)]}
        real = {k: v for k, v in rel.items() if k not in noise}
        worst = max(real.items(), key=lambda kv: kv[1])
        worst_all = max(rel.items(), key=lambda kv: kv[1])
        by_part = {}
        for k, v in real.items():
            by_part[part(k)] = max(by_part.get(part(k), 0.0), v)
        print(json.dumps(dict(backend=str(torch.distributed.get_backend()), gpus=dist.world,
                              gpu=torch.cuda.get_device_name(dev), same_keys=set(got) == set(want), n=len(want),
                              worst=[worst[1], worst[0]], worst_by_part={k: f"{v:.2e}" for k, v in sorted(by_part.items())},
                              noise_level={k: dict(ref_max=f"{size[k]:.1e}", part_max=f"{part_max[part(k)]:.1e}",
                                                   abs_diff=f"{float((got[k] - want[k]).abs().max()):.1e}",
                                                   rel=f"{rel[k]:.2e}") for k in sorted(noise)},
                              worst_including_noise=[worst_all[1], worst_all[0]],
                              sharded=sum(MG.is_sharded(q) for q in sk.parameters()), replicated=len(sh.replicated),
                              passes=bool(set(got) == set(want) and worst[1] < 1e-5))), flush=True)
    dist.close()


if __name__ == "__main__":
    main()
