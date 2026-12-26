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
"""One of our checkpoints, served to every robot of the eval suite at once.

It is sim_server.py's policy with three additions: any robot of robots.json in one process (each with its
own store's statistics, prompt tag, horizon and width: 7 numbers, or 14 for two arms), a left and a right wrist
picture for a two-arm robot, and batches (serving.py: calls that wait at the same time share a forward
pass; a batch may mix robots). The model code comes from --model-dir, a folder with vla.py and sim_server.py
(and v2.py for a run-v2 checkpoint): this checkout's stages/02-base-vla by default, or a checkout of the
branch the checkpoint was trained from. A v1 checkpoint serves the WidowX alone, as sim_server.py does.

Defaults for the suite's score: reasoning off, quality 0 (the quality token never switches on in run v2), one chunk (no best-of-N), no guidance.

  uv run stages/02-base-vla/suite/suite_server.py --ckpt outputs/stage2/<run>/final.pt --ema \\
      --model-dir <v2 checkout>/stages/02-base-vla --stores open-pi-data/datasets/v2 --port 8800
  uv run stages/02-base-vla/suite/suite_server.py --random qwen3 --v2 --tiny ...      # plumbing only

--so100-arm degrees|percent|old serves two robots more, so100 and so101 (the prompt says which): an arm the run never saw, with no
statistics of its own. The checkpoint brings the five degrees that scale its chunks (relative targets, the same on every arm) and
the training arms' typical range for its state and gripper; the option says how the arm counts its joints (sim_server.py). The
model code must know it (a --model-dir from 26 December on). An SO-100 robot of robots.json (a packed store) is scaled by the
checkpoint's five degrees too; OPI_V2_SO100_RELATIVE or _SCALE set here to something else stops the server.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suite_common as C  # noqa: E402
import identity  # noqa: E402
import serving  # noqa: E402

MAX_THINKERS = 256          # episodes whose written memory is kept (--reasoning on)


def some(t, dtype, most=4096):
    """Up to `most` numbers of a tensor, evenly spread, as `dtype` on the CPU."""
    x = t.detach().reshape(-1)
    at = torch.linspace(0, max(len(x) - 1, 0), min(most, len(x)), dtype=torch.float64).long()
    return x[at.to(x.device)].to(dtype).cpu()


def cut_text(text) -> bool:
    return bool(text) and not text.rstrip().endswith(("</motion>", "</subtask>"))


class SuitePolicy:
    def __init__(self, a):
        code = identity.server_files(Path(a.model_dir).resolve())       # before they are imported, which takes a while
        sys.path.insert(0, str(Path(a.model_dir).resolve()))
        import sim_server as SS
        import vla as V
        self.SS, self.V, self.a = SS, V, a
        one = argparse.Namespace(
            ckpt=a.ckpt, ema=a.ema, random=a.random, tiny=a.tiny, v2=a.v2, projector=None, device=a.device,
            precision=a.precision, flow_steps=a.flow_steps, center_crop=1.0, stats=a.stats, data_root=a.data_root, best_of=None)
        v2_flags = getattr(SS, "V2_FLAGS", {})
        for k in v2_flags:
            setattr(one, k, None)
        self.check_file(a)
        self.check_scale(a)
        self.check_ema(a)
        if a.quality and "quality" in v2_flags:     # so sim_server refuses a level the run never switched on
            one.quality = a.quality
        self.base = SS.Policy(one)                  # the model, its precision, the prompter, the Bridge statistics
        self.vla, self.p = self.base.vla, self.base.p
        self.v2 = getattr(self.vla, "v2", None)
        arm = getattr(a, "so100_arm", None)
        self.table = {**C.robots(), **(C.new_so100(arm) if arm else {})}
        names = a.robots or (list(self.table) if self.v2 is not None else ["widowx"])
        if self.v2 is None and (names != ["widowx"] or arm):
            raise SystemExit("a v1 checkpoint knows only the WidowX (--robots widowx)")
        if self.v2 is not None:
            import v2 as W
            self.W, self.s, self.D = W, dict(self.v2.s), int(self.v2.s.get("act_dim", V.ACT_DIM))
            self.wrist = bool(self.s.get("wrist"))
            # SS.Policy has refused a checkpoint of another layout than its v2.py's; this file sends layout 2's pictures
            if self.wrist and getattr(W, "WRIST_LAYOUT", 1) != 2:
                raise SystemExit(f"{a.model_dir}: its v2.py has wrist layout {getattr(W, 'WRIST_LAYOUT', 1)}, this server sends layout 2 (a "
                                 "left and a right wrist picture for two-arm robots): use a checkout that has it")
            if a.reasoning != "off" and not self.s.get("reasoning"):
                raise SystemExit("--reasoning needs a checkpoint trained with reasoning")
            self.thinkers = {}
        # Each robot is scaled and clipped as the checkpoint was trained, never as the loader's defaults say. action_scale:
        # how the arm's movements are scaled (OPI_V2_ACTION_SCALE, 26 Dec), so also how a chunk goes back to the robot's units
        self.clips = {k: self.base.info[k] for k in ("state_clip", "action_clip", "action_scale") if k in self.base.info}
        trained = self.base.info.get("tags")             # None: not a run on the v2 mix, or random weights
        if trained and a.tags != trained:
            raise SystemExit(f"the checkpoint was trained with {trained} robot tags: start with --tags {trained}")
        self.norms, info = {}, {}
        for n in names:
            t = self.table[n]
            if n == "widowx" and not t.get("store"):
                norm, dim, hor, mask, sha = self.base.norm, 7, V.CHUNK, np.ones(7, bool), self.base.info["stats_sha256"]
            else:
                store = Path(a.stores or Path(a.data_root or Path.home() / "open-pi-data").expanduser() / "datasets" / "v2") / t["store"]
                norm = self.robot_norm(n, t, store)
                dim, hor, mask = len(norm.dim_mask), norm.horizon, norm.dim_mask
                new = getattr(norm, "new", False)           # no statistics of its own
                sha = norm.stats_sha if new else hashlib.sha256((store / "meta" / "stats.json").read_bytes()).hexdigest()
            if dim != int(t["dim"]) or (self.v2 is not None and dim > self.D):
                raise SystemExit(f"{n}: its store has {dim} numbers, robots.json says {t['dim']}, the model takes "
                                 f"{self.D if self.v2 is not None else 7}")
            inner = getattr(norm, "n", norm)              # RobotNorm wraps the loader's normaliser; Bridge's is its own
            for k, v in self.clips.items():
                if getattr(inner, k, None) != v:
                    raise SystemExit(f"{n}: its {k} is {getattr(inner, k, None)}, the checkpoint's is {v}")
            src, key = getattr(norm, "source", None), getattr(norm, "key", None)
            was, now = ((self.base.info.get("trained") or {}).get("stats") or {}).get(src), getattr(norm, "action_stats", None)
            if key in (each := (self.base.info.get("key_stats") or {}).get(src) or {}):      # its own entry: the store may have gained sets since
                was, now = each[key], norm.key_stats
            if was is not None and was != now and not getattr(norm, "new", False):
                raise SystemExit(f"{n}: the action statistics of its store are not the ones the checkpoint was trained with")
            self.norms[n] = (norm, mask, hor)
            info[n] = dict(dim=dim, horizon=hor, act_steps=int(t["act_steps"]), hz=t["hz"], resize=t["resize"],
                           tag=t["split_tag"] if a.tags == "split" else t["tag"], stats_sha256=sha,
                           wrist=bool(self.v2 is not None and self.wrist))
        self.latents = {n: self.latent_stats(n) for n in names} if self.v2 is not None else {}
        self.check_served(a)
        file = Path(a.ckpt).stat() if a.ckpt else None
        self.base.info.update(weights_digest=self.digest(), ckpt_bytes=file and file.st_size, ckpt_mtime=file and int(file.st_mtime),
                              not_trained=self.not_trained())
        self.info = dict(self.base.info, served_tags=a.tags, robots=info, policy="open-pi", reasoning=a.reasoning if self.v2 is not None else None,
                         quality=a.quality if self.v2 is not None else None, server_code=identity.word(code), server_files=code)

    def robot_norm(self, name, t, store):
        """The scaling of a robot with its own store, or of a new SO-100 (t["so100_arm"]), as the checkpoint was trained:
        sim_server.Policy.robot_norm, which knows its SO-100 targets. A model folder from before that has no relative SO-100
        targets to give back, so an SO-100 is refused there if the checkpoint trained on them."""
        if hasattr(self.base, "robot_norm"):
            return self.base.robot_norm(store, t.get("stats_key"), arm=t.get("so100_arm"), allow=bool(getattr(self.a, "allow_mismatch", False)))
        if t.get("so100_arm") or (self.base.info.get("so100_relative") and t["tag"].startswith("so10")):
            raise SystemExit(f"{name}: the code in {self.a.model_dir} cannot scale an SO-100 as this checkpoint was trained: give a checkout "
                             "from 26 December on")
        return self.SS.RobotNorm(store, t.get("stats_key"), **self.clips)

    def check_scale(self, a):
        """Stop if the checkpoint names an action scale that the code of --model-dir does not know: it would turn every chunk
        back by p01 ... p99, and the robot would drift. A checkpoint that names none trained on p01 ... p99 (range)."""
        if a.ckpt is None or "action_scale" in inspect.signature(self.SS.Normaliser).parameters:
            return
        how = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)["args"].get("action_scale") or "range"
        if how != "range":
            raise SystemExit(f"the checkpoint was trained with action scale {how}, which the code in {a.model_dir} does not know: "
                             "give the checkout it was trained from")

    def check_file(self, a):
        """The sharded checkpoint of a run on several GPUs holds one GPU's piece a file. An older --model-dir ends in a KeyError."""
        p = Path(a.ckpt) if a.ckpt else None
        if p is not None and (p.is_dir() or p.resolve().parent.name.startswith("sharded")):
            raise SystemExit(f"{p} is a sharded checkpoint, which only a resume can read: give a weights/step<N>.pt or the final.pt of that run")

    def check_ema(self, a):
        """--ema is the evaluation EMA of train.py --eval-ema or nothing. final.pt and weights/step<N>.pt hold it as "ema" beside
        "ema_info", ckpt/latest.pt as "eval_ema"; an "ema" alone is the self-flow teacher that training resumes with."""
        if a.ckpt is None or not a.ema:
            return
        if self.eval_ema(torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)) is None:
            raise SystemExit(f"{a.ckpt} holds no evaluation EMA, which train.py --eval-ema writes (an \"ema\" without \"ema_info\" is the "
                             "self-flow teacher, not weights to score)")

    @staticmethod
    def eval_ema(ck) -> dict | None:
        kept = ck.get("eval_ema")
        return kept["shadow"] if isinstance(kept, dict) and kept.get("shadow") else ck["ema"] if ck.get("ema") and ck.get("ema_info") else None

    def check_served(self, a):
        """Stop unless the model holds the weights that were asked for, whatever the code of --model-dir made of --ema: until 26
        December it took the self-flow teacher out of a ckpt/latest.pt and called it the EMA. Read back from the model."""
        if a.ckpt is None:
            return
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
        want = self.eval_ema(ck) if a.ema else ck["model"]
        table = getattr(getattr(self.vla, "lm", None), "word_table", None)
        wrong = []
        for n, p in self.vla.named_parameters():
            if n in want:
                if not torch.equal(some(want[n], p.dtype), some(p, p.dtype)):
                    wrong.append(n)
            elif n in ck["model"] and p is not table:         # it trains, and the EMA lacks it (the word table never trains)
                wrong.append(n)
        if wrong:
            raise SystemExit(f"the model does not hold {'the evaluation EMA' if a.ema else 'the raw weights'} of {a.ckpt}: {len(wrong)} tensors "
                             f"differ, {wrong[0]} first. The code in {a.model_dir} loads this file another way: give a checkout from 26 December on")

    def digest(self) -> str:
        """The weights being served, in one word: every tensor's name, shape and up to 4,096 of its numbers, evenly spread."""
        h = hashlib.sha256()
        for n, t in sorted(self.vla.state_dict().items()):
            h.update(f"{n}{tuple(t.shape)}".encode() + some(t, torch.float32).numpy().tobytes())
        return h.hexdigest()[:16]

    def not_trained(self) -> list[str]:
        """The robots that the run did not train on, by its record of its sources, each with a warning: their scaling, their tag
        and the robot itself are new to the checkpoint, and a low score there says little about it."""
        stats, out = (self.base.info.get("trained") or {}).get("stats") or {}, []
        for n, (norm, _, _) in self.norms.items():
            src = getattr(norm, "source", None) or "bridge"
            if stats and src not in stats:
                print(f"WARNING {n}: {src} is not a policy source of this run: the robot, its scaling and its tag are new to the checkpoint", flush=True)
                out.append(n)
        return out

    def latent_stats(self, robot):
        """The robot's own latent statistics, for a run whose actions read the clean latent of the current frame
        and whose latents were scaled per source (sim_server.setup_latent, for each robot)."""
        tr = self.base.info.get("latent") or {}
        if not self.base.latent or tr.get("latent_stats") != "per_source" or robot == "widowx":
            return None
        import video_encoder as VE
        store = self.norms[robot][0].stats_file.parent         # of a new SO-100: so100_v3's, if it is there
        st = VE.read_stats(store / VE.STATS_FILE)
        if st is None:
            raise SystemExit(f"no {store / VE.STATS_FILE}: the run scaled this robot's latents with it")
        want = (tr.get("latent_stats_used") or {}).get(store.parent.name)
        if want is not None and want != VE.stats_hash(st["mean"], st["std"]):
            raise SystemExit(f"{store / VE.STATS_FILE} is not the file the checkpoint was trained with")
        return np.stack([st["mean"], st["std"]]).astype(np.float32)

    # ---------- one request -> one sample ----------
    def state(self, r):
        norm, mask, _ = self.norms[r["robot"]]
        s = np.asarray(r["state"], np.float32)
        if s.shape != mask.shape:
            raise ValueError(f"{r['robot']}: state must hold {len(mask)} numbers, got {s.shape}")
        return norm.state7(s)

    def raw(self, r):
        _, mask, hor = self.norms[r["robot"]]
        V, W, side = self.V, self.W, self.V.IMAGE_SIDE
        d = dict(image=r["image"], past_images=r["past_images"], past_valid=np.asarray(r["past_valid"], bool),
                 past_seconds=np.array(W.PAST_SECONDS, np.float32), instruction=C.normalise_instruction(r["instruction"]),
                 embodiment=self.info["robots"][r["robot"]]["tag"], state=self.state(r), state_dim_mask=mask.copy(),
                 actions=np.zeros((V.CHUNK, len(mask)), np.float32), action_mask=np.arange(V.CHUNK) < hor,
                 action_dim_mask=mask.copy(), codes=None, reason=None, value=None, fps=float(self.table[r["robot"]]["hz"]))
        if r["image"].shape != (side, side, 3) or r["image"].dtype != np.uint8:
            raise ValueError(f"image must be {side} x {side} x 3 uint8, got {r['image'].shape} {r['image'].dtype}")
        one, two = {"wrist_image"} & set(r), {"wrist_left_image", "wrist_right_image"} & set(r)
        if (one if len(mask) == 14 else two):        # a two-arm robot's old call held both views in one picture
            raise ValueError(f"{r['robot']} has {'two wrist cameras: send wrist_left_image and wrist_right_image' if one else 'one wrist camera: send wrist_image'}")
        if self.wrist and (one or two):              # a checkpoint without the wrist camera never sees one
            d.update(W.served_wrist(r, True, side))
        if self.base.latent:
            d.update(video_frames=r["image"][None], has_video=False)
            if self.latents[r["robot"]] is not None:
                d["video_stats"] = self.latents[r["robot"]]
        return d

    def start(self, r):
        """[1, chunk, D]: the client's noise in the robot's own numbers, the padded ones from a generator keyed on it."""
        n = np.ascontiguousarray(r["noise"], np.float32)
        dim = len(self.norms[r["robot"]][1])
        if n.shape != (self.V.CHUNK, dim):
            raise ValueError(f"{r['robot']}: noise must be {self.V.CHUNK} x {dim}, got {n.shape}")
        D = self.D if self.v2 is not None else dim
        g = torch.Generator().manual_seed(int(hashlib.sha256(n.tobytes()).hexdigest()[:15], 16))
        x = torch.randn(1, self.V.CHUNK, D, generator=g)
        x[0, :, :dim] = torch.from_numpy(n)
        return x

    # ---------- a batch ----------
    @torch.no_grad()
    def chunks(self, reqs):
        V, dev = self.V, self.base.device
        x0 = torch.cat([self.start(r) for r in reqs]).to(dev)
        from batches import collate, robot_example, to_device
        if self.v2 is None:
            exs = []
            for r in reqs:
                ex = robot_example(self.p, C.normalise_instruction(r["instruction"]), None)
                ex.update(image=r["image"], state=self.state(r), actions=np.zeros((V.CHUNK, 7), np.float32),
                          action_mask=np.ones(V.CHUNK, bool), index=0, pad_id=self.p.pad_id)
                exs.append(ex)
            return self.vla.sample_actions(to_device(collate(exs), dev), x0, steps=self.a.flow_steps)
        W, vla, s = self.W, self.vla, self.s
        q = float(self.a.quality) if self.v2.quality is not None else None
        raws = [self.raw(r) for r in reqs]
        if self.a.reasoning != "off":               # text is written one sample at a time
            return torch.cat([self.think(r, w, x0[i: i + 1], q) for i, (r, w) in enumerate(zip(reqs, raws))])
        exs = [W.v2_example(self.p, W._act_raw(w, self.D, vla), s, None, mode="none") for w in raws]
        b = W.clean_ready(vla, to_device(W.collate(exs), dev))
        qv = torch.full((len(reqs),), q) if q is not None else None
        _, img = W.image_tokens(vla, b, False)
        emb = W.lm_inputs(vla, b, img, qv)
        _, kv = vla.lm(emb, b["attn"], b["pos"], capture=True)
        ctx = vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
        return V.mask_dims(V.S1.sample_actions(V._Velocity(vla, b), ctx, x0, steps=self.a.flow_steps), b)

    def think(self, r, raw, x0, q):
        """--reasoning subtask or on, as sim_server.act_v2: the text state is kept per episode."""
        W, key, step = self.W, r["episode"], int(r["step"])
        rs = role = None
        if self.a.reasoning == "on":
            rs = self.thinkers.pop(key, None)       # put back last below, so the first is always the one unused for longest
            told = C.normalise_instruction(r.get("instruction", ""))
            if step == 0 or rs is None or rs.told != told:         # a new instruction halfway: the memory and the plan were for the old one
                while len(self.thinkers) >= MAX_THINKERS:       # that one only: the others may be in the middle of an episode
                    self.thinkers.pop(next(iter(self.thinkers)))
                hz = float(self.table[r["robot"]]["hz"])        # the labels' cadence follows the robot's rate
                rs = W.Reasoner(hz) if "rate" in inspect.signature(W.Reasoner).parameters else W.Reasoner()
                rs.told = told
            self.thinkers[key] = rs
            raw["reason"] = rs.reason(step)
            role = raw["reason"]["role"]
        out = W.act_plan(self.vla, self.p, raw, self.s, mode=self.a.reasoning, q=q, noise=x0, steps=self.a.flow_steps)
        if rs is not None:
            rs.update(step, role, out["text"])
        r["written"] = out["text"]
        return out["actions"][None]

    def act(self, reqs):
        with self.base.amp:
            x = self.chunks(reqs).float().cpu().numpy()
        outs = []
        for r, c in zip(reqs, x):
            norm, mask, _ = self.norms[r["robot"]]
            c = c[:, : len(mask)]
            bad = int((~np.isfinite(c)).sum())
            c = np.nan_to_num(c, nan=0.0, posinf=1.0, neginf=-1.0)
            rn = getattr(self.SS, "RobotNorm", None)
            raw = (norm.action_inverse(c, np.asarray(r["state"], np.float32)) if rn is not None and isinstance(norm, rn)
                   else norm.action_inverse(c))
            outs.append(dict(chunk_raw=np.asarray(raw, np.float32), chunk_norm=c, nonfinite=np.int32(bad)))
            if "written" in r:                       # --reasoning. cut: it ran into the token cap before its last tag
                outs[-1].update(text=np.array(r["written"]), cut=np.bool_(cut_text(r["written"])))
        return outs

    def example(self, robot, seed=0):
        """A made-up call (warm-up, tests)."""
        g = np.random.default_rng(seed)
        dim, side = len(self.norms[robot][1]), self.V.IMAGE_SIDE
        pic = lambda *n: g.integers(0, 256, (*n, side, side, 3), dtype=np.uint8)
        r = dict(robot=robot, image=pic(), state=g.normal(0, 0.2, dim).astype(np.float32), instruction=f"pick up thing {seed}",
                 noise=g.standard_normal((self.V.CHUNK, dim)).astype(np.float32), past_images=pic(5),
                 past_valid=np.arange(5) >= g.integers(0, 6), episode=f"e{seed}", step=0)
        if robot not in ("widowx", "google_robot"):
            r.update({k: pic() for k in (("wrist_left_image", "wrist_right_image") if dim == 14 else ("wrist_image",))})
        return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt")
    g.add_argument("--random", help="random weights of this language model's shape: plumbing only")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--v2", action="store_true", help="with --random: a run-v2 model")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--model-dir", default=str(HERE.parent))
    ap.add_argument("--stores", default=None, help="folder of the packed v2 stores; only <store>/meta is read")
    ap.add_argument("--stats", default=None, help="Bridge's stats.json (default: under --data-root)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--robots", nargs="*", default=None)
    ap.add_argument("--so100-arm", default=None, choices=["degrees", "percent", "old"],
                    help="serve so100 and so101 too: an arm the run never saw, without statistics; how it counts its joints (LeRobot's "
                         "present calibration in degrees or in percent of the range, or the one before June 2025)")
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="serve an SO-100 although OPI_V2_SO100_RELATIVE or _SCALE here, or the verdict on its joints, is not the run's (a warning)")
    ap.add_argument("--tags", default="split", choices=["plain", "split"],
                    help="the run's OPI_V2_TAGS; refused if the checkpoint says it was trained with the other")
    ap.add_argument("--quality", type=float, default=0.0,
                    help="the quality token (0 = behaviour cloning; above 0 only for a run that passed its --quality-start)")
    ap.add_argument("--reasoning", default="off", choices=["off", "subtask", "on"])
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--wait-ms", type=float, default=5.0)
    a = ap.parse_args()
    torch.set_num_threads(2)
    p = SuitePolicy(a)
    times = {}
    for n in p.norms:
        for size in (1, min(4, a.max_batch)):
            for k in range(3):
                t0 = time.time()
                p.act([p.example(n, k * 10 + j) for j in range(size)])
            times[f"{n} x{size}"] = round((time.time() - t0) * 1000)
    p.info["warm_ms"] = times
    print(f"== suite server | {p.info.get('run_id')} {p.info['ckpt']} step {p.info['step']} ({p.info['weights']}, digest {p.info['weights_digest']}, code {p.info['server_code']}) | {p.info['params'] / 1e9:.2f}B | "
          f"{p.info['precision']} | ms per batch {times}", flush=True)
    if str(p.base.device).startswith("cuda"):
        print(f"memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak", flush=True)
    serving.serve(p.act, p.info, a.host, a.port, a.max_batch, a.wait_ms)


if __name__ == "__main__":
    main()
