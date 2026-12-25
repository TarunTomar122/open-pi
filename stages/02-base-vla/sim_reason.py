# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""sim_server.py for a stage-4 model with reasoning ON: the language model first writes the reasoning text
it was trained on, then the action expert predicts the chunk with that text in the prefix.

The sequence is the one of training (stage4.Reasoning.pieces, mode "full"; docs/reasoning.md):
    [start] [64 image tokens] [end] Task: <instruction>\\n [STATE] <read text> <written text>
  task step     reads <memory>, writes <effort> <think> <subtask> <memory> <motion>
  motion step   reads <memory> <subtask>, writes <motion>
on the labels' cadence: a task step at step 0 and every 8 steps, a motion step 4 steps after each. The client
runs 4 steps per chunk, so every call writes text, as every such frame did in the labels. The memory starts empty,
and the memory and subtask a task step wrote are what the next steps read. Decoding is greedy. A task step that
writes no complete memory (or subtask) leaves the old one in place; both are counted in /info.

The client must send its episode and step (sim_client.py does). Everything else is sim_server.py's: the same
arguments and calls, one chunk, the client's noise. sim_server.py itself still never writes text.

  uv run stages/02-base-vla/sim_reason.py --ckpt <run>/final.pt --ema --text-log texts.jsonl
  uv run stages/02-base-vla/sim_reason.py --test          # laptop: the written text's sequence equals training's
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_server as SS  # noqa: E402
import stage4 as S4  # noqa: E402
import vla as V  # noqa: E402
from batches import collate, robot_example, to_device  # noqa: E402
from common import normalise_instruction  # noqa: E402

RF = S4.RF
MEMORY = re.compile(r"<memory>.*?</memory>", re.S)
SUBTASK = re.compile(r"<subtask>(.*?)</subtask>", re.S)
END = "</motion>"
MAX_NEW = {"task": sum(S4.CAPS.values()), "motion": S4.CAPS["motion"]}      # the most training ever let one step write


class State:
    """What one episode has written so far."""

    def __init__(self):
        self.memory, self.subtask, self.last_task = RF.render_memory(None), "", None

    def role(self, step):
        return "task" if self.last_task is None or step - self.last_task >= RF.TASK_EVERY else "motion"

    def context(self, p, role):
        """The token pieces a step reads, tokenised and cut as stage4.Reasoning.draw does."""
        out = [p.ids(self.memory + "\n")[:S4.CAPS["memory"]]]
        if role == "motion":
            out.append(p.ids(f"<subtask>{self.subtask}</subtask>\n")[:S4.CAPS["subtask"]])
        return out

    def update(self, step, role, text):
        """Returns False if a task step did not write a whole memory and subtask."""
        if role != "task":
            return END in text
        self.last_task = step
        # The written memory comes after the subtask.
        s = SUBTASK.search(text)
        m = MEMORY.search(text, s.end() if s else 0)
        if m:
            self.memory = m.group(0)
        if s:
            self.subtask = s.group(1).strip().lower()
        return bool(m and s and END in text)


@torch.no_grad()
def write(vla, p, ex, device, amp, max_new):
    """Greedy text after the example's prefix, up to the newline after </motion>. Returns the token ids."""
    b = to_device(collate([ex]), device)
    n = b["ids"].shape[1]
    cache = vla.lm.new_cache(1, device)
    attn = torch.ones(1, n + max_new, dtype=torch.long, device=device)
    out = []
    with amp:
        emb = vla.lm_inputs(b, img=vla.image_tokens(b["image"]))
        h = vla.lm.step(emb, attn[:, :n], b["pos"], cache)
        for k in range(max_new):
            t = vla.lm.logits(h[:, -1]).float().argmax(-1)
            i = int(t)
            if i == p.eos_id:
                break
            out.append(i)
            tail = p.tok.decode(out[-12:])
            if (END in tail and "\n" in tail.split(END)[-1]) or k == max_new - 1:
                break
            h = vla.lm.step(vla.lm.embed(t[:, None]), attn[:, :n + k + 1], torch.full((1, 1), n + k, device=device), cache)
    return out


class ReasonPolicy(SS.Policy):
    def __init__(self, args):
        super().__init__(args)
        self.episodes, self.log = {}, Path(args.text_log) if args.text_log else None
        self.info.update(reasoning="on", texts=0, broken_texts=0, tokens=0)

    def handle(self, z):
        if "episode" not in z.files or "step" not in z.files:
            raise ValueError("reasoning needs the episode and the step in each call")
        return self.act(z["image"], z["state"], str(z["instruction"]), z["noise"], str(z["episode"]), int(z["step"]))

    @torch.no_grad()
    def act(self, image, state_raw, instruction, noise, episode="self-test", step=0):
        if image.shape != (V.IMAGE_SIDE, V.IMAGE_SIDE, 3) or image.dtype != np.uint8:
            raise ValueError(f"image must be {V.IMAGE_SIDE} x {V.IMAGE_SIDE} x 3 uint8, got {image.shape} {image.dtype}")
        if noise.shape != (V.CHUNK, V.ACT_DIM):
            raise ValueError(f"noise must be {V.CHUNK} x {V.ACT_DIM}, got {noise.shape}")
        t0 = time.time()
        if step == 0 or episode not in self.episodes:
            self.episodes = {episode: State()}          # the client runs one episode at a time
        st = self.episodes[episode]
        role = st.role(step)
        state = self.norm.state7(np.asarray(state_raw, np.float32).reshape(V.STATE_DIM))

        def example(text):
            ex = robot_example(self.p, normalise_instruction(instruction), None, text=[(t, False) for t in text])
            ex.update(image=image, state=state, actions=np.zeros((V.CHUNK, V.ACT_DIM), np.float32),
                      action_mask=np.ones(V.CHUNK, bool), index=0, pad_id=self.p.pad_id)
            return ex
        read = st.context(self.p, role)
        new = write(self.vla, self.p, example(read), self.device, self.amp, MAX_NEW[role])
        t1 = time.time()
        b = to_device(collate([example(read + [new])]), self.device)
        x0 = torch.from_numpy(np.asarray(noise, np.float32))[None].to(self.device)
        with self.amp:
            chunk = self.vla.sample_actions(b, x0, steps=self.flow_steps)
        c = chunk[0].float().cpu().numpy()
        bad = int((~np.isfinite(c)).sum())
        if bad:
            c = np.nan_to_num(c, nan=0.0, posinf=1.0, neginf=-1.0)
            self.nonfinite_calls += 1
        text = self.p.tok.decode(new)
        whole = st.update(step, role, text)
        self.calls += 1
        self.info["texts"] += 1
        self.info["broken_texts"] += not whole
        self.info["tokens"] += len(new)
        if self.log:
            with self.log.open("a") as f:
                f.write(json.dumps(dict(episode=episode, step=step, role=role, tokens=len(new), whole=whole,
                                        write_seconds=round(t1 - t0, 3), instruction=instruction, text=text)) + "\n")
        return dict(chunk_norm=c, chunk_raw=self.norm.action_inverse(c), state_norm=state,
                    seconds=np.float32(time.time() - t0), nonfinite=np.int32(bad))


def test():
    """On a tiny random model: (1) the tokens read are exactly training's; (2) the cached decoding equals the
    whole-sequence pass; (3) what the action expert reads is the prefix with the text."""
    from transformers import AutoTokenizer
    from batches import Prompter
    repo = V.LMS["qwen3"]["repo"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=SS.REVISIONS[repo]), "qwen3")
    mem = "<memory>\nPicked up the spoon.\n<plan>\n[ ] put the spoon on the towel\n</plan>\nspoon: in the gripper\n</memory>"
    row = dict(role="task", memory_in=RF.render_memory(None), effort="high", think="The spoon (412, 388) is free.",
               subtask="Pick up the spoon", memory_out=mem, motion="Goal: reach the spoon (412, 388). Move down.")
    pieces = lambda r: [(p.ids(t)[:cap], w) for t, w, cap in S4.Reasoning.pieces(None, r, "full")]
    st, tr = State(), pieces(row)
    assert st.role(0) == "task" and st.context(p, "task") == [t for t, w in tr if not w]
    written = p.tok.decode(sum([t for t, w in tr if w], []))
    assert st.update(0, "task", written) and st.memory == mem and st.role(4) == "motion" and st.role(8) == "task"
    tr = pieces(dict(role="motion", memory_in=mem, subtask=row["subtask"], motion=row["motion"]))
    assert st.context(p, "motion") == [t for t, w in tr if not w]
    vla = V.build("qwen3", "2b", weights="random", tiny=True, seed=0).eval()
    rng = np.random.default_rng(0)
    ex = robot_example(p, "put the spoon on the towel", None, text=[(t, False) for t in st.context(p, "motion")])
    ex.update(image=rng.integers(0, 256, (V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8), state=np.zeros(V.STATE_DIM, np.float32),
              actions=np.zeros((V.CHUNK, V.ACT_DIM), np.float32), action_mask=np.ones(V.CHUNK, bool), index=0, pad_id=p.pad_id)
    import contextlib
    new = write(vla, p, ex, "cpu", contextlib.nullcontext(), 12)
    n, full = ex["prefix_len"], robot_example(p, "put the spoon on the towel", None, text=[(t, False) for t in st.context(p, "motion") + [new]])
    full = dict(ex, **full)
    b = collate([full])
    assert bool(b["read_mask"].all()) and b["ids"].shape[1] == n + len(new) and int(b["act_pos"][0, 0]) == n + len(new)
    with torch.no_grad():
        h, _ = vla.lm(vla.lm_inputs(b, img=vla.image_tokens(b["image"])), b["attn"], b["pos"])
        again = vla.lm.logits(h[0, n - 1:-1]).float().argmax(-1).tolist()
    assert again == new, (again, new)
    print(f"ok: training's tokens, {len(new)} cached words equal the whole pass, the expert reads them")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--text-log", default=None, help="a JSON line per written text")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--stats", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        return test()
    if not a.ckpt:
        ap.error("--ckpt is needed")
    a.random, a.tiny, a.center_crop, a.best_of = None, False, 1.0, 1
    torch.set_num_threads(2)
    policy = ReasonPolicy(a)
    i = policy.info
    print(f"== policy server, reasoning on | {i['ckpt']} step {i['step']} ({i['weights']} weights) | {i['device']} {i['precision']}", flush=True)
    log, policy.log = policy.log, None
    SS.self_test(policy, 2)
    policy.log, policy.calls = log, 0
    i.update(texts=0, broken_texts=0, tokens=0)
    if policy.device.startswith("cuda"):
        print(f"memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak on the card", flush=True)
    srv = SS.HTTPServer((a.host, a.port), SS.make_handler(policy))
    print(f"serving on http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
