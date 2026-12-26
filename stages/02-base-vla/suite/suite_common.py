"""Shared by every simulator of the eval suite: the policy client, the noise rule, the past-frame buffer
and the episode loop. Numpy, Pillow and the standard library only, so it runs in each simulator's own
Python environment (3.10 and up).

An adapter (sim_google.py, sim_widowx.py, sim_franka.py, sim_yam.py) offers
  ROBOT, HZ          the robot's name (robots.json) and model steps a second
  reset(ep)          start one frozen episode of episodes.json; the observation
  instruction()      the current instruction (it may change during an episode)
  apply(row, first)  carry out one row of a chunk (raw units, as robots.json says); the observation, done, info;
                     first is True on a chunk's first row
  limit              the step limit in model steps; success()  the task's condition now
  progress()         a number 0 ... 1 and the simulator's own flags, for the log
and an observation is dict(image=HxWx3 uint8, wrist=[views], state=raw state).

The rules, the same on every robot: the benchmark's own step limit, no early stop, and success = the
condition at the LAST step (success_ever is logged beside it and never used as the score).
"""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import re
import socket
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
SIDE = 256
PAST_SECONDS = (5, 4, 3, 2, 1)
CHUNK = 8


def robots() -> dict:
    return json.loads((HERE / "robots.json").read_text())


def new_so100(units: str) -> dict:
    """The robots so100 and so101 for an arm that no store has (suite_server.py --so100-arm). units: how it counts its joints. The store
    is only read for the statistics of its picture latents, by a checkpoint that takes them per source."""
    return {n: dict(tag=n, split_tag=n, store="so100_v3", so100_arm=units, dim=7, act_steps=4, hz=5.0, resize="bicubic") for n in ("so100", "so101")}


def normalise_instruction(text: str) -> str:
    """The stage-0 rule (common.normalise_instruction): one line, lower case, no final full stop."""
    return re.sub(r"\s+", " ", str(text)).strip().lower().rstrip(".").strip()


def noise(robot: str, task: str, layout: str, seed: int, call: int, dim: int) -> np.ndarray:
    """The flow's starting noise [8, dim] of one call: the same for every checkpoint, so two checkpoints are
    compared on the same draws."""
    key = hashlib.sha256(f"{robot}|{task}|{layout}|{seed}|{call}".encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(key[:16], "little"))).standard_normal(
        (CHUNK, dim)).astype(np.float32)


def resize(frame: np.ndarray, side: int = SIDE, how: str = "bicubic", width: int | None = None) -> np.ndarray:
    """Squashed to side x side. bicubic (Pillow): how every v2 store's frames were made (lerobot_io._resize).
    lanczos (OpenCV): Bridge's frames and the reference Fractal policy."""
    if how == "raw":                   # a reference model whose server makes its own picture
        return np.asarray(frame, np.uint8)
    size = (width or side, side)
    if how == "lanczos":
        import cv2
        return cv2.resize(frame, size, interpolation=cv2.INTER_LANCZOS4)
    from PIL import Image
    if frame.shape[1::-1] == size:
        return np.asarray(frame, np.uint8)
    return np.asarray(Image.fromarray(np.asarray(frame, np.uint8)).resize(size, Image.Resampling.BICUBIC))


def wrist_pictures(views: list, side: int = SIDE, how: str = "bicubic") -> dict:
    """The wrist cameras as a call sends them, each a picture of its own at the full size: one view as wrist_image, a
    two-arm robot's (left first) as wrist_left_image and wrist_right_image, as the stores hold them (06-v2-data's
    wrist_pair.py). Never both in one picture: half the columns would be gone."""
    keys = {0: (), 1: ("wrist_image",), 2: ("wrist_left_image", "wrist_right_image")}.get(len(views))
    if keys is None:
        raise ValueError(f"{len(views)} wrist views: one or two")
    return {k: resize(v, side, "raw" if how == "raw" else "bicubic") for k, v in zip(keys, views)}


class PastFrames:
    """The frames 5, 4, 3, 2 and 1 s before now, oldest first, at the robot's model rate."""

    def __init__(self, hz: float, side: int = SIDE):
        self.back = [int(round(s * hz)) for s in PAST_SECONDS]
        self.side, self.buf = side, deque(maxlen=max(self.back) + 1)

    def add(self, frame):
        self.buf.append(frame)

    def get(self):
        n = len(self.buf)
        ok = np.array([b < n for b in self.back])
        z = np.zeros((self.side, self.side, 3), np.uint8)
        return np.stack([self.buf[n - 1 - b] if v else z for b, v in zip(self.back, ok)]), ok


class Policy:
    """A policy server (suite_server.py, or a reference model behind the same calls)."""

    def __init__(self, url: str, wait: float = 1800):
        u = urlparse(url)
        self.host, self.port, self.conn = u.hostname, u.port or 80, None
        t0 = time.time()
        while True:
            try:
                self.info = json.loads(self._ask("GET", "/info"))
                break
            except (OSError, http.client.HTTPException):
                self.conn = None
                if time.time() - t0 > wait:
                    raise SystemExit(f"no policy server at {url} after {wait:.0f} s")
                time.sleep(3)

    def look(self) -> dict:
        """/info as it is now: another server may have taken the address since."""
        return json.loads(self._ask("GET", "/info"))

    def _ask(self, method, path, body=None):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=900)
            self.conn.connect()
            self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.conn.request(method, path, body=body)
        r = self.conn.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"policy server: {r.status} {data[:600].decode(errors='replace')}")
        return data

    def act(self, **req) -> dict:
        buf = io.BytesIO()
        np.savez(buf, **{k: v for k, v in req.items() if v is not None})
        z = np.load(io.BytesIO(self._ask("POST", "/act", buf.getvalue())), allow_pickle=False)
        return {k: z[k] for k in z.files}


def run_episode(sim, policy: Policy, ep: dict, act_steps: int, keep_frames: bool = False) -> tuple[dict, list, dict]:
    """One frozen episode, closed loop. The record, the frames (if kept) and the trajectory."""
    spec = policy.info["robots"][sim.ROBOT]
    side, how = int(spec.get("image_side", SIDE)), spec.get("resize", "bicubic")
    t0 = time.time()
    obs = sim.reset(ep)
    past = PastFrames(sim.HZ, side)
    text = normalise_instruction(sim.instruction())
    frames, notes, states, rows, chunks, texts, written, cut = [], [], [], [], [], [text], [], []
    step = call = bad = 0
    ever, first, done, best, info = False, None, False, 0.0, {}
    t_policy = t_model = 0.0

    def see(o):
        img = resize(o["image"], side, how)
        past.add(img)
        if keep_frames:
            frames.append(np.asarray(o["image"], np.uint8))
            n = count(sim.progress()[1])
            notes.append(f"{len(notes) / sim.HZ:5.0f} s" + (f"   {n[0]} / {n[1]} cleared" if n else ""))
        return img

    img = see(obs)
    while not done:
        p_img, p_ok = past.get() if how != "raw" else (None, None)
        t1 = time.time()
        out = policy.act(robot=np.array(sim.ROBOT), image=img, past_images=p_img, past_valid=p_ok,
                         **wrist_pictures(obs.get("wrist") or [], side, how),
                         state=np.asarray(obs["state"], np.float32), instruction=np.array(text),
                         noise=noise(sim.ROBOT, ep["task"], ep["layout"], ep["seed"], call, int(spec["dim"])),
                         episode=np.array(ep["id"]), step=np.int64(step))
        t_policy += time.time() - t1
        t_model += float(out["seconds"])
        bad += int(out["nonfinite"]) > 0
        if "text" in out:                            # --reasoning: what the model wrote before this chunk
            written.append(str(out["text"]))
            cut.append(bool(out.get("cut", False)))
        chunk = out["chunk_raw"]
        states.append(np.asarray(obs["state"], np.float32))
        chunks.append(chunk)
        call += 1
        for k in range(min(act_steps, int(spec.get("horizon", CHUNK)))):
            obs, done, info = sim.apply(chunk[k], k == 0)
            rows.append(chunk[k])
            step += 1
            img = see(obs)
            if sim.success() and not ever:
                ever, first = True, step
            best = max(best, float(sim.progress()[0]))
            if done or step >= sim.limit:
                done = True
                break
        new = normalise_instruction(sim.instruction())
        if new != text:
            text = new
            texts.append(new)
    prog, flags = sim.progress()
    rec = dict(id=ep["id"], robot=sim.ROBOT, task=ep["task"], layout=ep["layout"], seed=ep["seed"], instruction=texts,
               success=bool(sim.success()), success_ever=bool(ever), first_success_step=first,
               progress=round(float(prog), 4), progress_best=round(max(best, float(prog)), 4), flags=flags,
               steps=step, limit=int(sim.limit), calls=call, nonfinite_calls=int(bad),
               policy_seconds=round(t_policy, 2), model_seconds=round(t_model, 2), seconds=round(time.time() - t0, 2))
    if count(flags):
        rec["cleared"], rec["objects"] = count(flags)
    traj = dict(states=np.stack(states), chunks=np.stack(chunks), actions=np.stack(rows))
    if written:
        rec["texts_written"], rec["texts_cut"] = len(written), sum(cut)
        traj.update(texts=np.array(written), texts_cut=np.array(cut))
    rec["notes"] = notes
    return rec, frames, traj


def count(flags: dict):
    """(cleared, of) on the tasks that put several things away: the Franka's desk and the YAM's bottles."""
    for a, b in (("cleared", "of"), ("num_bottles_in_bin", "num_active_bottles")):
        if a in flags and b in flags:
            return int(flags[a]), int(flags[b])
    return None


def write_mp4(frames: list, notes: list, path: Path, fps: float, speed: float = 4, width: int = 640):
    """The outside camera at `speed` times real time, with the clock and the count written on it."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    path.parent.mkdir(parents=True, exist_ok=True)
    every = max(1, round(fps * speed / 30))
    h = round(width * frames[0].shape[0] / frames[0].shape[1] / 2) * 2
    with imageio.get_writer(str(path), fps=fps * speed / every, codec="libx264", macro_block_size=1, pixelformat="yuv420p") as w:
        for f, n in zip(frames[::every], notes[::every]):
            im = Image.fromarray(f).resize((width, h), Image.Resampling.BICUBIC)
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 230, 30), fill=(0, 0, 0))
            d.text((8, 5), n, fill=(255, 255, 255), font=ImageFont.load_default(18))
            w.append_data(np.asarray(im))


def write_gif(frames: list, path: Path, fps: float, width: int = 320, most: int = 60):
    from PIL import Image
    every = max(1, -(-len(frames) // most))
    ims = [Image.fromarray(f).resize((width, round(width * f.shape[0] / f.shape[1]))) for f in frames[::every]]
    path.parent.mkdir(parents=True, exist_ok=True)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=max(20, int(500 * every / fps)), loop=0, optimize=True)


def append(path: Path, rec: dict):
    """One line, written in one call, so several workers can share a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, (json.dumps(rec, default=_plain) + "\n").encode())
    finally:
        os.close(fd)


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
