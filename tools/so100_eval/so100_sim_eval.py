# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Score a run-v2 checkpoint on pick-and-place with a simulated SO-101 (so100_env.py), through stages/02-base-vla/sim_server.py.

The server holds the model, this drives the arm. They talk as sim_client.py does, and what goes over is what training showed:
  POST /act (an .npz)   image, wrist_image   [256, 256, 3] uint8, the 640 x 480 pictures squashed with Pillow's bicubic
                                             filter, as the SO-100 stores were made (06-v2-data/lerobot_io.py)
                        past_images          [5, 256, 256, 3], the front camera 5, 4, 3, 2 and 1 s ago, oldest first, zeros
                                             where the episode has none; past_valid [5] says which exist
                        state                [7] the arm's own units: pan, lift, elbow, wrist flex, wrist roll, 0, gripper
                        instruction, noise [8, 7] (keyed on task, layout, seed and call), episode, step
  answer                chunk_raw            [8, 7] absolute targets in the arm's units, 0.2 s apart: the server has added the
                                             state and turned shoulder_lift back
The robot tag is not in the request: the server is started with it (--robot so101 --so100-arm degrees). GET /info says how it
was started, and this program stops when that does not fit the simulated arm.

  uv run tools/so100_eval/so100_sim_eval.py --ckpt <final.pt> [--robot-store <datasets/v2/so100_v3>]      # starts the server itself
  uv run tools/so100_eval/so100_sim_eval.py --server http://127.0.0.1:8765                                # one that runs already
  uv run tools/so100_eval/so100_sim_eval.py --policy expert                                               # no model: is the setup right? about 100%

Of each chunk the first --exec-steps rows are executed, then the server is asked again. --blend b mixes a new chunk with what the
chunks before it said about the same moments: target = (1 - b) * new + b * before, for the six joints.

It writes results.json (rewritten after every episode; "finished" says whether all ran) and rollouts.mp4, four episodes side by side.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import so100_env as E  # noqa: E402

SIDE, ROWS, SLOTS = 256, 8, 7
MASK = [True, True, True, True, True, False, True]          # convert.DIM_MASK["so100"]
STAGES = ("grasped", "lifted", "placed", "success")


# ---------- what goes over ----------
def shrink(frame) -> np.ndarray:
    """A camera frame as the SO-100 stores have it (lerobot_io._resize)."""
    return np.asarray(Image.fromarray(frame).resize((SIDE, SIDE), Image.Resampling.BICUBIC))


def noise_for(task: str, lid: int, seed: int, call: int) -> np.ndarray:
    key = hashlib.sha256(f"{task}|{lid}|{seed}|{call}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "little")).standard_normal((ROWS, SLOTS)).astype(np.float32)


class History:
    """The front camera's frames, one a step, as far back as the model looks (a ring)."""

    def __init__(self, past_seconds, hz: float):
        self.back = [int(round(s * hz)) for s in past_seconds]
        self.size = max(self.back, default=0) + 1
        self.ring, self.n = np.zeros((self.size, SIDE, SIDE, 3), np.uint8), 0

    def add(self, small):
        self.ring[self.n % self.size] = small
        self.n += 1

    def past(self) -> tuple[np.ndarray, np.ndarray]:
        """(the frames so many steps before the newest, zeros where there is none; which exist): sim_client.past_frames."""
        now = self.n - 1
        valid = np.array([now - k >= 0 for k in self.back], bool)
        out = np.zeros((len(self.back), SIDE, SIDE, 3), np.uint8)
        for i, k in enumerate(self.back):
            if valid[i]:
                out[i] = self.ring[(now - k) % self.size]
        return out, valid


class Server:
    """sim_server.py on one kept-open connection."""

    def __init__(self, url: str, wait: float = 1800, process=None):
        u = urlparse(url)
        self.host, self.port, self.conn = u.hostname, u.port or 80, None
        t0 = time.time()
        while True:
            try:
                self.info = json.loads(self._ask("GET", "/info"))
                break
            except (OSError, http.client.HTTPException):
                self.close()
                if process is not None and process.poll() is not None:
                    sys.exit(f"the policy server stopped with exit code {process.returncode}; its own message is above")
                if time.time() - t0 > wait:
                    sys.exit(f"no policy server at {url} after {wait:.0f} s")
                time.sleep(2)
        self.v2 = self.info.get("v2") or {}
        self.hz = float(self.v2.get("fps") or E.CONTROL_HZ)
        self.rows = int(self.v2.get("horizon") or ROWS)
        self.past_seconds = self.v2.get("past_seconds") or ()

    def _ask(self, method, path, body=None):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=600)
        self.conn.request(method, path, body=body, headers={"Content-Type": "application/octet-stream"} if body else {})
        r = self.conn.getresponse()
        data = r.read()
        if r.status != 200:
            self.close()                          # the server hangs up after an error
            raise RuntimeError(f"policy server: {r.status} {data[:400].decode(errors='replace')}")
        return data

    def act(self, image, wrist, past, valid, state, text, noise, episode, step) -> dict:
        """state: six joints. The answer with "targets", [rows, 6] in the arm's units."""
        body = dict(image=image, past_images=past, past_valid=valid, state=E.wire(state), instruction=np.array(text), noise=noise,
                    episode=np.array(episode), step=np.int64(step))
        if wrist is not None:
            body["wrist_image"] = wrist
        buf = io.BytesIO()
        np.savez(buf, **body)
        with np.load(io.BytesIO(self._ask("POST", "/act", buf.getvalue())), allow_pickle=False) as z:
            out = {k: z[k] for k in z.files}
        return dict(out, targets=E.unwire(out["chunk_raw"])[: self.rows])

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None


def server_units(info: dict, asked: str | None) -> str:
    """The units the simulated arm must count in for this server, or an exit that says why the two do not fit."""
    v = info.get("v2")
    if not v:
        sys.exit("this is a v1 checkpoint: it knows the WidowX only")
    if v["embodiment"] not in ("so100", "so101"):
        sys.exit(f"the server serves {v['embodiment']}: start it with --robot so101 --so100-arm degrees")
    if v["dim_mask"] != MASK:
        sys.exit(f"the server's robot uses the slots {v['dim_mask']}, an SO-100 has {MASK}")
    key = v.get("stats_key") or ""
    said = key.removeprefix("new arm, ") if key.startswith("new arm, ") else None
    if said is None and asked is None:
        sys.exit(f"the server scales by the statistics of {key}; --units must say how that set counts its joints ({', '.join(E.UNITS)})")
    if said and asked and said != asked:
        sys.exit(f"--units {asked}, but the server was started with --so100-arm {said}")
    units, turned = said or asked, list(v.get("turned_slots") or [])
    want = [] if units == "old" else [1]          # the model counts shoulder_lift the old way (so100_calib.py)
    if turned != want:
        sys.exit(f"an arm in {units} needs the slots {want} turned over, and the server turns {turned}: the shoulder would move the wrong way")
    return units


# ---------- chunks ----------
class Plan:
    """What to do at each step, from chunks that overlap. add(step, chunk) takes the chunk that starts at `step`, now(step) gives its target."""

    def __init__(self, blend: float = 0.0):
        if not 0 <= blend < 1:
            raise ValueError("--blend is at least 0 and under 1")
        self.blend, self.at = float(blend), {}

    def add(self, step: int, chunk):
        chunk, old = np.asarray(chunk, np.float64), self.at
        self.at = {step + k: row.copy() if step + k not in old else (1 - self.blend) * row + self.blend * old[step + k] for k, row in enumerate(chunk)}

    def now(self, step: int) -> np.ndarray:
        return self.at[step]


# ---------- an episode ----------
def run_episode(env: E.TabletopEnv, policy: Server | None, lid: int, seed: int, a, keep: list | None = None) -> dict:
    """One episode. policy None: the scripted hand. keep: a list that gets the pictures for the video."""
    t0, asked = time.time(), 0.0
    obs, task = env.reset(lid), env.name
    script = env.units.from_degrees(E.expert(task, env.layout, env.hz)) if policy is None else None
    history, plan = History(policy.past_seconds if policy else (), env.hz), Plan(a.blend)
    wrist_on = policy is not None and bool(policy.v2.get("wrist")) and not a.no_wrist
    limit, calls, bad, texts, jumps = round(a.seconds * env.hz), 0, 0, [], []
    while env.steps < limit and not env.progress.success:
        step = env.steps
        if policy is None:
            rows = script[step: step + ROWS]
            chunk = np.concatenate([rows, np.repeat(script[-1:], ROWS - len(rows), 0)])
        else:
            small = shrink(obs["front"])
            if step == 0:
                history.add(small)
            past, valid = history.past()
            t1 = time.time()
            out = policy.act(small, shrink(obs["wrist"]) if wrist_on else None, past, valid, obs["state"], env.task.text,
                             noise_for(task, lid, seed, calls), f"{task}/{lid}/{seed}", step)
            asked += time.time() - t1
            chunk, calls, bad = out["targets"], calls + 1, bad + (int(out["nonfinite"]) > 0)
            if str(out.get("text", "")):
                texts.append([step, str(out["text"])])
        if step:                                     # how far the new chunk starts from what the arm was last told
            jumps.append(float(np.abs(env.units.to_degrees(chunk[0]) - env.command)[:5].max()))
        plan.add(step, chunk)
        for k in range(min(a.exec_steps, len(chunk))):
            if keep is not None:
                keep.append(cell(obs, env))
            obs = env.step(plan.now(step + k))
            if policy is not None:
                history.add(shrink(obs["front"]))
            if env.steps >= limit or env.progress.success:
                break
    if keep is not None:
        keep.append(cell(obs, env))
    return dict(task=task, layout=lid, seed=seed, **env.progress.record(), steps=env.steps, clipped_steps=env.clipped, policy_calls=calls, nonfinite_calls=bad,
                chunk_jump_deg=round(float(np.median(jumps)), 2) if jumps else None, seconds=round(time.time() - t0, 2), policy_seconds=round(asked, 2),
                **(dict(texts=texts) if texts else {}))


# ---------- pictures ----------
CELL = (480, 360)


def cell(obs, env) -> np.ndarray:
    im, w = Image.fromarray(obs["front"]).resize(CELL), Image.fromarray(obs["wrist"]).resize((152, 114))
    im.paste(w, (CELL[0] - 156, 4))
    p, d = env.progress, ImageDraw.Draw(im)
    d.rectangle((0, CELL[1] - 30, CELL[0], CELL[1]), fill=(20, 20, 20))
    d.text((6, CELL[1] - 28), f"{env.task.text}", fill=(255, 255, 255))
    d.text((6, CELL[1] - 15), f"layout {env.layout['layout']}  {env.steps / env.hz:4.1f} s   " + " > ".join(k for k in STAGES if k in p.first), fill=(150, 220, 150))
    return np.asarray(im)


def grid_frames(clips: list[list[np.ndarray]]):
    """2 x 2 pictures of up to four clips, each held at its last frame until the longest ends."""
    n, black = max(map(len, clips)), np.zeros((CELL[1], CELL[0], 3), np.uint8)
    for i in range(n):
        c = [x[min(i, len(x) - 1)] for x in clips[:4]] + [black] * (4 - len(clips[:4]))
        yield np.concatenate([np.concatenate(c[:2], 1), np.concatenate(c[2:], 1)], 0)


def write_mp4(path: Path, frames, fps: float):
    import av
    with av.open(str(path), "w") as f:
        s = None
        for x in frames:
            if s is None:
                s = f.add_stream("libx264", rate=round(fps))
                s.cctx.width, s.cctx.height, s.cctx.pix_fmt, s.cctx.options = x.shape[1], x.shape[0], "yuv420p", {"crf": "23"}
            for p in s.encode(av.VideoFrame.from_ndarray(x, format="rgb24")):
                f.mux(p)
        if s is not None:
            for p in s.encode():
                f.mux(p)


# ---------- the score ----------
def interval(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson's 95% interval of a share."""
    if not n:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(max(0, m - h)), 4), round(float(min(1, m + h)), 4)]


def summarise(episodes: list[dict]) -> dict:
    """Per task and overall (every episode counts the same): the share that got to each stage, and what went wrong."""
    def one(eps):
        n, share = len(eps), lambda k: round(sum(bool(e[k]) for e in eps) / len(eps), 4)
        return dict(episodes=n, **{k: share(k) for k in STAGES}, success_95=interval(sum(e["success"] for e in eps), n), pushed=share("pushed"),
                    wrong_grasp=share("wrong_grasp"), nearest_cm=round(float(np.median([e["nearest_cm"] for e in eps])), 2),
                    seconds_to_success=round(float(np.median([e["first_seconds"]["success"] for e in eps if e["success"]])), 1) if any(e["success"] for e in eps) else None)
    tasks = {t: one([e for e in episodes if e["task"] == t]) for t in dict.fromkeys(e["task"] for e in episodes)}
    return dict(tasks=tasks, overall=one(episodes) if episodes else {})


def tag_of(info: dict | None, a, units: str) -> str:
    """The output folder: everything that changes a score is in its name."""
    if info is None:
        t = "expert"
    else:
        v = info["v2"]
        t = f"step{int(info['step']):06d}" + ("-ema" if str(info.get("weights", "")).startswith("EMA") else "")
        t += f"-q{float(v['quality'] or 0):g}" + (f"-reason-{v['reasoning']}" if v.get("reasoning", "off") != "off" else "")
        t += (f"-bo{v['best_of']}" if int(v.get("best_of", 1)) > 1 else "") + (f"-cfg{float(v['cfg_scale']):g}" if float(v.get("cfg_scale", 1)) != 1 else "")
        t += "-nolatent" if v.get("clean_latent") == "skipped" else ""
        t += f"-x{a.exec_steps}" + (f"-b{a.blend:g}" if a.blend else "") + ("-nowrist" if a.no_wrist else "")
    return t + ("" if units == "degrees" else f"-{units}") + ("" if a.view == "front" else f"-{a.view}") + ("" if a.backend == "mujoco" else f"-{a.backend}")


def start_server(a) -> tuple[subprocess.Popen, str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    full = lambda x: str(Path(x).expanduser().resolve())          # the server runs in the repository, not where this was typed
    cmd = ["uv", "run", str(REPO / "stages" / "02-base-vla" / "sim_server.py"), "--ckpt", full(a.ckpt), "--robot", a.robot, "--so100-arm", a.units or "degrees",
           "--port", str(port)] + (["--robot-store", full(a.robot_store)] if a.robot_store else []) + shlex.split(a.server_args)
    print("starting the server: " + shlex.join(cmd), flush=True)
    return subprocess.Popen(cmd, cwd=REPO, start_new_session=True), f"http://127.0.0.1:{port}"


def stop_server(process, patience: float = 30):
    """Stop uv and the server under it: they are a process group of their own (start_server)."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
            process.wait(patience)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--ckpt", help="a run-v2 checkpoint: a server is started for it and stopped at the end")
    g.add_argument("--server", help="a sim_server.py that runs already")
    g.add_argument("--policy", choices=["expert"], help="the scripted hand in place of a model")
    ap.add_argument("--robot", default="so101", choices=["so100", "so101"], help="with --ckpt: the robot tag of the prompt")
    ap.add_argument("--robot-store", default=None, help="with --ckpt: the packed so100_v3, for a checkpoint that reads the clean latent (only its meta/latent_stats.json)")
    ap.add_argument("--server-args", default="", help='with --ckpt: more for sim_server.py, as one text: --server-args="--reasoning on"')
    ap.add_argument("--units", default=None, choices=E.UNITS, help="how the simulated arm counts its joints (default: as the server was started; degrees)")
    ap.add_argument("--tasks", nargs="+", default=list(E.TASKS), choices=list(E.TASKS))
    ap.add_argument("--layouts", type=int, default=20)
    ap.add_argument("--layout-start", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--seconds", type=float, default=30.0, help="an episode's limit, in the arm's time")
    ap.add_argument("--exec-steps", type=int, default=4, help="rows of a chunk of 8 that are executed before the next call")
    ap.add_argument("--blend", type=float, default=0.0, help="the weight of earlier chunks where they overlap a new one (0: none)")
    ap.add_argument("--no-wrist", action="store_true", help="do not send the wrist picture to a checkpoint that takes one")
    ap.add_argument("--view", default="front", choices=list(E.VIEWS), help="where the main camera stands")
    ap.add_argument("--backend", default="mujoco", choices=["mujoco", "stub"], help="stub: no physics, for tests")
    ap.add_argument("--assets", default=None, help="folder of the arm's files (default $OPI_SO101_ASSETS, else ~/.cache/open-pi; fetched when missing)")
    ap.add_argument("--videos", default="grid", choices=["grid", "none"])
    ap.add_argument("--wait", type=float, default=1800, help="seconds to wait for the server")
    ap.add_argument("--out", default=None, help="default outputs/so100-sim/<run>/<tag>; a folder that has a results.json is refused")
    a = ap.parse_args(argv)
    if not (a.ckpt or a.server or a.policy):
        ap.error("one of --ckpt, --server and --policy expert is needed")
    if not 1 <= a.exec_steps <= ROWS or not 0 <= a.blend < 1:
        ap.error(f"--exec-steps is 1 ... {ROWS}, --blend at least 0 and under 1")
    if a.backend == "mujoco":
        E.fetch(a.assets)                         # before a model is loaded for nothing
    process = policy = None
    try:
        if a.ckpt:
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))          # a job that is stopped takes its server along
            process, a.server = start_server(a)
        if a.server:
            policy = Server(a.server, a.wait, process)
            units = server_units(policy.info, a.units)
            if a.exec_steps > policy.rows:
                sys.exit(f"--exec-steps {a.exec_steps}: the server's chunks have {policy.rows} rows")
        else:
            units = a.units or "degrees"
        return score(a, policy, units)
    finally:
        if policy is not None:
            policy.close()
        if process is not None:
            stop_server(process)


def score(a, policy: Server | None, units: str) -> dict:
    info = policy.info if policy else None
    run = re.sub(r"[^A-Za-z0-9._-]", "-", str((info or {}).get("run_id") or ("expert" if policy is None else "random")))
    out = Path(a.out) if a.out else REPO / "outputs" / "so100-sim" / run / tag_of(info, a, units)
    if (out / "results.json").exists():
        sys.exit(f"{out} already has a results.json: give another --out, or move it away")
    out.mkdir(parents=True, exist_ok=True)
    v = (info or {}).get("v2") or {}
    wrist = bool(v.get("wrist")) and not a.no_wrist
    if policy and not wrist:
        print("note: no wrist picture is sent" + ("" if a.no_wrist else ": this checkpoint was trained without the wrist camera"), flush=True)
    settings = dict(units=units, exec_steps=a.exec_steps, blend=a.blend, view=a.view, backend=a.backend, seconds=a.seconds, wrist=wrist, layouts=[a.layout_start, a.layouts],
                    seeds=a.seeds, hz=policy.hz if policy else E.CONTROL_HZ, arm=f"mujoco_menagerie {E.MENAGERIE[:10]} robotstudio_so101" if a.backend == "mujoco" else "stub")
    server = {k: info.get(k) for k in ("ckpt", "run_id", "step", "weights", "lm", "precision", "flow_steps", "stats_sha256", "so100_scale", "so100_finetune")} | dict(v2=v) if info else None
    total, episodes, clips, t0 = len(a.tasks) * len(a.seeds) * a.layouts, [], [], time.time()
    print(f"== SO-101 sim | {(server or {}).get('ckpt', 'scripted hand')} step {(server or {}).get('step', 0)} | {len(a.tasks)} tasks x {a.layouts} layouts x seeds {a.seeds} | "
          f"{a.exec_steps} of {ROWS} rows, blend {a.blend:g} | {units} | {out}", flush=True)
    share = -(-4 // len(a.tasks))                 # clips per task, so that the grid has four

    def save(finished):
        r = dict(finished=finished, episodes_planned=total, **summarise(episodes), nonfinite_calls=sum(e["nonfinite_calls"] for e in episodes), settings=settings, server=server,
                 wall_seconds=round(time.time() - t0, 1), episodes=episodes)
        tmp = out / "results.json.part"
        tmp.write_text(json.dumps(r, indent=1) + "\n")
        tmp.replace(out / "results.json")
        return r
    for task in a.tasks:
        env = E.make_env(a.backend, task, units=units, view=a.view, hz=settings["hz"], **(dict(assets=a.assets) if a.backend == "mujoco" else {}))
        try:
            taken = 0
            for seed in a.seeds:
                for lid in range(a.layout_start, a.layout_start + a.layouts):
                    keep = [] if a.videos == "grid" and taken < share and len(clips) < 4 else None
                    e = run_episode(env, policy, lid, seed, a, keep)
                    if keep:
                        clips.append(keep)
                        taken += 1
                    episodes.append(e)
                    save(False)
                    got = " > ".join(k for k in STAGES if e[k]) or f"nothing (nearest {e['nearest_cm']} cm)"
                    print(f"{task} layout {lid} seed {seed}: {got} | {e['steps']} steps, {e['policy_calls']} calls, {e['seconds']} s (policy {e['policy_seconds']} s)", flush=True)
        finally:
            env.close()
    r = save(True)
    if clips:
        write_mp4(out / "rollouts.mp4", grid_frames(clips), settings["hz"])
    for name, s in [*r["tasks"].items(), ("all", r["overall"])]:
        print(f"== {name:<15} success {s['success']:.3f} [{s['success_95'][0]:.2f} ... {s['success_95'][1]:.2f}] | placed {s['placed']:.3f} | lifted {s['lifted']:.3f} | "
              f"grasped {s['grasped']:.3f} | nearest {s['nearest_cm']} cm | {s['episodes']} episodes", flush=True)
    if r["nonfinite_calls"]:
        print(f"warning: {r['nonfinite_calls']} chunks had infinite or missing numbers (the server replaced them)", flush=True)
    print(f"{r['wall_seconds'] / 60:.1f} min, {out / 'results.json'}", flush=True)
    return r


if __name__ == "__main__":
    main()
