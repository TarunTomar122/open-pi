# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5", "pillow==13.0.0", "av==19.1.0", "pyarrow==26.0.1"]
# ///
"""Make training episodes of the simulated SO-101: the scripted hand of so100_env.py in drawn scenes, as a LeRobot v2.1 folder with video.

  uv run tools/so100_eval/so100_env.py --fetch                                              # the arm's files, once
  uv run tools/so100_eval/sim_gen.py --check 20 --out <new folder>                          # 10 plain and 10 drawn episodes, read back, and a picture of them
  uv run tools/so100_eval/sim_gen.py --episodes 2400 --workers 6 --out <new folder>         # the same command again goes on where it stopped

What the test must not see in training:
  layouts   the evaluator plays layouts 0 ... 199; this program refuses every layout below 1000
  tasks     ball_in_bowl and red_not_blue are held out: refused without --allow-heldout-tasks. cube_in_bowl never gets a second block, which would
            be red_not_blue under another name

Two runs whose episodes go into one training set need layouts of their own: set their --layout-start at least 25 x --episodes apart (TRIES x the
larger run's), since try n of an episode takes layout layout-start + episode + n x episodes. After 2,400 episodes from 1000 the next run starts at 61000.

Scenes. --pinned-frac of the episodes are the evaluator's own scene, unchanged, half from its front camera and half from its top camera. All others are
random_scene()'s: a closed room, other surfaces, light, cameras (60% in front, 20% above, 20% at a side), arm and object colours and sizes, extra objects,
friction, mass and motor gain, a hand that leans 60 ... 90 degrees and moves at 0.7 ... 1.3 times the speed; 20% start over the table instead of folded.

Recovery. In --noise-frac of the episodes the arm is pushed off its path once or twice, for 2 ... 4 steps, by normal noise on the five arm joints (SPREAD
degrees). The arm is given target + noise; the row keeps the clean target. So a row after a push shows the arm beside its path and the move back. No push
comes within 0.4 s of the jaws' closing or opening, and the gripper is never pushed. Only episodes that succeed are kept; a failed one is played again on
another layout.

One row is one step of 0.2 s, as in the evaluator:
  observation.state          the six joints before the step, in degrees, the gripper 0 ... 100 (so100_env.JOINTS)
  action                     the clean absolute target of the step, in the same units
  observation.images.front   the main camera before the step, squashed from 640 x 480 to 256 x 256 by the evaluator's own shrink(); H.264, 5 fps
  observation.images.wrist   the wrist camera, the same way
meta/sim_gen.json has the settings, the success rates and for every episode its layout, seed, scene and pushes. meta/info.json comes last, after the whole
folder was read back and found good: one without it is not finished, and no reader takes it. .sim_gen.lock keeps a second run out of the folder while
one is at work. There is no meta/episodes_stats.jsonl: lerobot_io.py does not read it, LeRobot's own loader would.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import multiprocessing
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "stages" / "06-v2-data")]
import lerobot_io  # noqa: E402
import so100_env as E  # noqa: E402
from so100_sim_eval import SIDE, shrink  # noqa: E402

FPS = 5                                          # one row a policy step
SECONDS = 30.0                                   # an episode's limit, as in the evaluator
FIRST_LAYOUT = 1000                              # the evaluator's are 0 ... 199
HELD_OUT = ("ball_in_bowl", "red_not_blue")
TASKS = tuple(t for t in E.TASKS if t not in HELD_OUT)
SPREAD = (4.0, 3.0, 3.0, 4.0, 5.0)               # degrees: pan, lift, elbow, flex, roll
QUIET = 2                                        # clean steps between a push and the jaws' closing or opening: 0.4 s
FAMILIES = dict(front=0.6, top=0.2, side=0.2)
TRIES = 25                                       # layouts for one episode before something must be wrong
CAMERAS = {"observation.images.front": "front", "observation.images.wrist": "wrist"}
LOCK, STAGED = ".sim_gen.lock", ".staged"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"


# ---------- what to make ----------
def guard(layout_start: int, tasks, allow_heldout: bool = False):
    if layout_start < FIRST_LAYOUT:
        raise SystemExit(f"--layout-start {layout_start}: layouts below {FIRST_LAYOUT} are kept for the evaluator and must not be trained on")
    unknown, held = [t for t in tasks if t not in E.TASKS], [t for t in tasks if t in HELD_OUT]
    if unknown or not tasks or len(set(tasks)) < len(tasks):
        raise SystemExit(f"--tasks {' '.join(tasks)}: name each of {', '.join(E.TASKS)} at most once")
    if held and not allow_heldout:
        raise SystemExit(f"{', '.join(held)}: held out, so that the evaluator can test tasks that training never showed (--allow-heldout-tasks gives that up)")


def plan(episodes: int, tasks, pinned_frac: float, noise_frac: float, seed: int) -> list[dict]:
    """One job an episode. The shares are exact counts, whatever fails later: a failed episode is replaced by one of its own kind."""
    g = np.random.default_rng([303, seed])
    order = [int(i) for i in g.permutation(episodes)]
    cut = round(pinned_frac * episodes)
    jobs = [dict(episode=i, task=tasks[i % len(tasks)]) for i in range(episodes)]
    for pinned, part in ((True, order[:cut]), (False, order[cut:])):
        views = [("front", "top")[k % 2] for k in range(len(part))]
        if not pinned:
            edges = np.round(np.cumsum(list(FAMILIES.values())) * len(part))
            views = [list(FAMILIES)[int(np.searchsorted(edges, k, side="right"))] for k in range(len(part))]
        pushed = set(g.permutation(len(part))[: round(noise_frac * len(part))].tolist())
        for k, i in enumerate(part):
            jobs[i].update(pinned=pinned, view=views[k], noisy=k in pushed)
    return jobs


def pushes(g, phases: list[str]) -> np.ndarray:
    """[steps, 6] degrees added to the script: one or two bursts of 2 ... 4 steps before the jaws open, zero elsewhere and for the gripper."""
    out, hands = np.zeros((len(phases), 6)), [k for k, p in enumerate(phases) if p in ("close", "open")]
    free = {k for k in range(hands[-1]) if all(abs(k - h) > QUIET for h in hands)}
    for _ in range(int(g.integers(1, 3))):
        size = int(g.integers(2, 5))
        starts = [k for k in sorted(free) if all(k + j in free for j in range(size))]
        if starts:
            k = int(g.choice(starts))
            out[k: k + size, :5] = g.normal(0, SPREAD, (size, 5))
            free -= set(range(k - 2, k + size + 2))
    return out


# ---------- one episode ----------
def play(job: dict, lid: int, seed: int, assets=None) -> dict:
    """One episode on layout lid, good or not: its rows, its pictures and what was drawn."""
    guard(lid, [job["task"]], allow_heldout=True)          # here too: no way around the layouts' limit
    name, g = job["task"], np.random.default_rng([202, seed, lid, list(E.TASKS).index(job["task"])])
    phases = []
    if job["pinned"]:
        colours = E.PLAIN[name]
        text = E.PHRASES[name][int(g.integers(8))].format(c=colours[0], p=colours[1])
        env = E.make_env("mujoco", name, view=job["view"], assets=assets)
        drawn, motion, spec = dict(text=text, colours=list(colours)), {}, None
    else:
        scene = E.random_scene(name, lid, seed, job["view"])
        env = E.make_env("mujoco", name, view="scene", assets=assets, rand=scene)
        look, motion, spec, text = scene["look"], scene["motion"], scene["task"], scene["task"].text
        drawn = dict(text=text, colours=scene["colours"], **motion, **scene["physics"], above=scene["layout"]["above"], extras=[x.name for x in scene["extras"]],
                     half=spec.thing.half, inner=spec.place.inner, surfaces={k: look[k]["kind"] for k in ("table", "walls", "front", "floor")}, light=look["light"],
                     camera={k: look["camera"][k] for k in ("pos", "at", "fovy")}, wrist=look["wrist"], arm=look["arm"])
    try:
        obs = env.reset(lid)
        script = E.expert(name, env.layout, FPS, spec, phases=phases, **motion)
        noise = pushes(g, phases) if job["noisy"] else np.zeros_like(script)
        rows = dict(state=[], action=[], front=[], wrist=[])
        while env.steps < round(SECONDS * FPS) and not env.progress.success:
            k = min(env.steps, len(script) - 1)
            rows["state"].append(obs["state"])
            rows["action"].append(script[k])
            for c in ("front", "wrist"):
                rows[c].append(shrink(obs[c]))
            obs = env.step(script[k] + noise[k])
        return dict(rows, success=env.progress.success, text=text,
                    said=dict(episode=job["episode"], task=name, layout=lid, seed=seed, pinned=job["pinned"], view=job["view"], noisy=job["noisy"], steps=env.steps, drawn=drawn,
                              pushes={str(k): noise[k, :5].round(4).tolist() for k in np.flatnonzero(noise.any(1))}))
    finally:
        env.close()


def encode(path: Path, frames: list[np.ndarray]):
    """H.264 with a keyframe every 2 frames and none that refers ahead, so that a frame is found by its time (lerobot_io.py)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with av.open(str(tmp), "w", format="mp4") as f:
        s = f.add_stream("libx264", rate=FPS, options=dict(crf="16", preset="veryfast", g="2", bf="0"))
        c = s.codec_context
        c.width, c.height, c.pix_fmt, c.thread_count = SIDE, SIDE, "yuv420p", 1
        for x in frames:
            f.mux(s.encode(av.VideoFrame.from_ndarray(x, format="rgb24")))
        f.mux(s.encode())
    tmp.replace(path)


def part_path(out: Path, episode: int) -> Path:
    return out / "meta" / "parts" / f"episode_{episode:06d}.json"


def video_path(out: Path, camera: str, episode: int) -> Path:
    return out / VIDEO.format(episode_chunk=episode // 1000, video_key=camera, episode_index=episode)


def make(job: dict, out: str, episodes: int, layout_start: int, seed: int, assets=None) -> dict:
    """In a worker: play one episode until it succeeds and write its videos and then its part, which says that it is done. Try n takes layout
    layout_start + episode + n x episodes, so no layout is used twice and the result does not depend on the number of workers."""
    out, t0, failed = Path(out), time.time(), []
    for n in range(TRIES):
        lid = layout_start + job["episode"] + n * episodes
        e = play(job, lid, seed, assets)
        if e["success"]:
            break
        failed.append(lid)
    else:
        raise RuntimeError(f"episode {job['episode']} ({job['task']}): the scripted hand failed on {TRIES} layouts, {failed[:3]} ...")
    for column, camera in CAMERAS.items():
        path = video_path(out, column, job["episode"])
        encode(path, e[camera])
        back = np.stack(lerobot_io.decode_range(path, 0.0, len(e[camera]), FPS))          # every frame is there, at its time
        off = float(np.abs(back.astype(np.int16) - np.stack(e[camera])).mean())
        if off > 8:
            raise RuntimeError(f"{path}: the video is {off:.1f} grey levels off its pictures")
    dark = float((np.stack(e["wrist"]).max(-1) <= 2).mean())
    said = dict(e["said"], failed_layouts=failed, wrist_black=round(dark, 5), seconds=round(time.time() - t0, 2))
    part = part_path(out, job["episode"])
    part.parent.mkdir(parents=True, exist_ok=True)
    tmp = part.with_suffix(".part")
    tmp.write_text(json.dumps(dict(said=said, text=e["text"], state=np.asarray(e["state"]).tolist(), action=np.asarray(e["action"]).tolist())))
    tmp.replace(part)
    return said


# ---------- the folder ----------
def rates(said: list[dict]) -> dict:
    """Successes over tries, by kind of episode."""
    out = {}
    kinds = [("all", lambda e: True), ("pinned", lambda e: e["pinned"]), ("drawn", lambda e: not e["pinned"]), ("drawn and pushed", lambda e: not e["pinned"] and e["noisy"]),
             ("pushed", lambda e: e["noisy"]), ("not pushed", lambda e: not e["noisy"]), *((t, lambda e, t=t: e["task"] == t) for t in E.TASKS)]
    for name, is_one in kinds:
        these = [e for e in said if is_one(e)]
        tries = sum(1 + len(e["failed_layouts"]) for e in these)
        if these:
            out[name] = dict(kept=len(these), tries=tries, success=round(len(these) / tries, 4))
    return out


def finish(out: Path, settings: dict) -> dict:
    """The tables and the meta files from the parts. info.json goes to the folder STAGED, where the rest is linked: publish() moves it to its place."""
    parts = [json.loads(part_path(out, i).read_text()) for i in range(settings["episodes"])]
    texts = {t: i for i, t in enumerate(dict.fromkeys(p["text"] for p in parts))}
    six = lambda x: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(x, np.float32).ravel()), 6)
    first, lengths = 0, []
    for i, p in enumerate(parts):
        n = len(p["action"])
        f = out / DATA.format(episode_chunk=i // 1000, episode_index=i)
        f.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"observation.state": six(p["state"]), "action": six(p["action"]), "timestamp": pa.array((np.arange(n) / FPS).astype(np.float32)),
                                 "frame_index": pa.array(np.arange(n)), "episode_index": pa.array(np.full(n, i)), "index": pa.array(first + np.arange(n)),
                                 "task_index": pa.array(np.full(n, texts[p["text"]]))}), f)
        first += n
        lengths.append(n)
    said, meta, n = [p["said"] for p in parts], out / "meta", len(parts)
    drawn = [e for e in said if not e["pinned"]]
    spread = lambda k: dict(zip(("least", "mean", "most"), (round(float(f([e["drawn"][k] for e in drawn])), 3) for f in (np.min, np.mean, np.max)))) if drawn else None
    stats = dict(success=rates(said), steps=sum(lengths), hours=round(sum(lengths) / FPS / 3600, 3), views=dict(Counter(("plain " if e["pinned"] else "drawn ") + e["view"] for e in said)),
                 pushed_episodes=sum(e["noisy"] for e in said), pushed_steps=sum(len(e["pushes"]) for e in said), above_starts=sum(e["drawn"]["above"] for e in drawn),
                 extras=dict(Counter(str(len(e["drawn"]["extras"])) for e in drawn)), tables=dict(Counter(e["drawn"]["surfaces"]["table"] for e in drawn)),
                 **{k: spread(k) for k in ("tilt", "speed", "friction", "mass", "gain")},
                 wrist_black={k: round(float(np.mean([e["wrist_black"] for e in x])), 4) for k, x in (("plain", [e for e in said if e["pinned"]]), ("drawn", drawn)) if x})
    lines = lambda name, rows: (meta / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    lines("tasks.jsonl", [dict(task_index=i, task=t) for t, i in texts.items()])
    lines("episodes.jsonl", [dict(episode_index=i, tasks=[p["text"]], length=k) for i, (p, k) in enumerate(zip(parts, lengths))])
    head = json.dumps(dict(settings=settings, arm=f"mujoco_menagerie {E.MENAGERIE[:10]} robotstudio_so101", stats=stats, layouts=[e["layout"] for e in said]), indent=1)
    (meta / "sim_gen.json").write_text(head[:-2] + ',\n "episodes": [\n  ' + ",\n  ".join(json.dumps(e) for e in said) + "\n ]\n}\n")
    joints = dict(dtype="float32", shape=[6], names=[f"{j}.pos" for j in E.JOINTS])
    video = dict(dtype="video", shape=[SIDE, SIDE, 3], names=["height", "width", "channels"],
                 info={"video.fps": float(FPS), "video.height": SIDE, "video.width": SIDE, "video.channels": 3, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                       "video.is_depth_map": False, "has_audio": False})
    feats = {"observation.state": joints, "action": joints, **{c: video for c in CAMERAS}, "timestamp": dict(dtype="float32", shape=[1], names=None),
             **{k: dict(dtype="int64", shape=[1], names=None) for k in ("frame_index", "episode_index", "index", "task_index")}}
    staged = out / STAGED
    shutil.rmtree(staged, ignore_errors=True)
    (staged / "meta").mkdir(parents=True)
    for name in ("data", "videos"):
        (staged / name).symlink_to(Path("..") / name)
    for name in ("tasks.jsonl", "episodes.jsonl", "sim_gen.json"):
        (staged / "meta" / name).symlink_to(Path("../..") / "meta" / name)
    (staged / "meta" / "info.json").write_text(json.dumps(dict(
        codebase_version="v2.1", robot_type="so101", total_episodes=n, total_frames=sum(lengths), total_tasks=len(texts), total_videos=2 * n, total_chunks=-(-n // 1000),
        chunks_size=1000, fps=FPS, splits=dict(train=f"0:{n}"), data_path=DATA, video_path=VIDEO, features=feats), indent=1) + "\n")
    return stats


def publish(out: Path):
    """The folder is good: only now it gets its info.json, in one move."""
    (out / STAGED / "meta" / "info.json").replace(out / "meta" / "info.json")
    shutil.rmtree(out / STAGED)


class Broken(SystemExit):
    """A folder that does not read back; episodes: the ones to make again."""

    def __init__(self, text, episodes):
        super().__init__(text)
        self.episodes = episodes


def verify(out: Path, decode=None) -> dict:
    """Read the folder as pack_v2.py does, with lerobot_io.LeRobotSet: every table and text, and the pictures of the episodes in `decode` (None: of all)."""
    d = lerobot_io.LeRobotSet(out, cameras=tuple(CAMERAS))
    texts = {r["task_index"]: r["task"] for r in map(json.loads, (out / "meta" / "tasks.jsonl").read_text().splitlines())}
    said = json.loads((out / "meta" / "sim_gen.json").read_text())["episodes"]
    if (d.version, d.fps, d.info["robot_type"]) != ("v2.1", float(FPS), "so101") or len(d.episodes) != len(said) != 0:
        raise SystemExit(f"{out}: {d.version}, {d.fps} fps, {len(d.episodes)} episodes is not what was asked for")
    frames, bad = 0, {}

    def check(ep, n, e, s, wrong):
        nonlocal frames
        t = d.table(ep, ["observation.state", "action", "task_index", "timestamp"])
        state, action = (lerobot_io.column(t, c) for c in ("observation.state", "action"))
        if state.shape != (n, 6) or action.shape != (n, 6) or not (np.isfinite(state).all() and np.isfinite(action).all()):
            wrong.append("rows")
        if np.abs(E.clip_joints(action) - action).max() > 1e-3 or np.ptp(action[:, 5]) < 5:
            wrong.append("targets")
        if {texts[int(k)] for k in t["task_index"].to_pylist()} != {s["drawn"]["text"]} or e["tasks"] != [s["drawn"]["text"]]:
            wrong.append("text")
        if s["layout"] < FIRST_LAYOUT or n != s["steps"]:
            wrong.append("layout")
        for c in CAMERAS:
            if not d.available(ep, c):
                wrong.append(c)
            elif decode is None or ep in decode:
                pics = lerobot_io.decode_range(*d.video(ep, c), n, d.fps)
                frames += len(pics)
                if any(x.shape != (SIDE, SIDE, 3) for x in pics) or np.std(pics) < 3:
                    wrong.append(f"{c} pictures")
    for e, s in zip(d.episodes, said):
        wrong = []
        try:
            check(e["episode_index"], e["length"], e, s, wrong)
        except Exception as x:                       # a file that cannot be read at all
            wrong.append(f"{type(x).__name__}: {str(x)[:120]}")
        if wrong:
            bad[e["episode_index"]] = ", ".join(wrong)
    if bad:
        raise Broken(f"{out}: {len(bad)} of {len(said)} episodes do not read back: " + "; ".join(f"{ep} ({w})" for ep, w in list(bad.items())[:5]), list(bad))
    return dict(episodes=len(d.episodes), frames_decoded=frames)


def sheet(out: Path, path: Path, episodes, columns: int = 3, at: float = 0.34):
    """A picture of the episodes, main and wrist camera side by side, `at` this share of their length (a third: over the object)."""
    d, tiles = lerobot_io.LeRobotSet(out, cameras=tuple(CAMERAS)), []
    said = json.loads((out / "meta" / "sim_gen.json").read_text())["episodes"]
    for ep in episodes:
        k = int(at * d.episode(ep)["length"])
        pair = [lerobot_io.decode_at(*d.video(ep, c), [k], d.fps)[0] for c in CAMERAS]
        tile = Image.new("RGB", (2 * SIDE + 8, SIDE + 34), "white")
        for i, x in enumerate(pair):
            tile.paste(Image.fromarray(x), (i * (SIDE + 2), 0))
        s = said[ep]
        ImageDraw.Draw(tile).text((3, SIDE + 2), f"{s['drawn']['text']}\n{'plain' if s['pinned'] else 'drawn'} {s['view']}, layout {s['layout']}, step {k} of {s['steps']}"
                                  + (", pushed" if s["noisy"] else ""), fill="black")
        tiles.append(np.asarray(tile))
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % columns)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([np.concatenate(tiles[i: i + columns], 1) for i in range(0, len(tiles), columns)])).save(path, quality=92)


# ---------- command line ----------
@contextmanager
def locked(out: Path):
    """One run at a time in a folder. The lock goes with the process, however it ends; its file stays, as removing it would let two runs in."""
    lock = out / LOCK
    if out.exists() and (not out.is_dir() or any(out.iterdir())) and not (lock.exists() or (out / "meta" / "sim_gen_settings.json").exists()):
        raise SystemExit(f"{out} is there already, and not from this program: give another --out")
    out.mkdir(parents=True, exist_ok=True)
    with open(lock, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EACCES):
                raise SystemExit(f"{out}: another sim_gen.py is at work in it. Wait for it, or give another --out")
            print(f"note: no file locks on this disk ({e.strerror}): make sure that no second run uses {out}", flush=True)
        yield


def generate(out: Path, settings: dict, workers: int, assets=None) -> dict:
    """Make what is missing of the folder; stop on a folder that holds something else. The caller holds the lock, and publishes the result."""
    note, old = out / "meta" / "sim_gen_settings.json", None
    if any(x.name != LOCK for x in out.iterdir()):
        old = json.loads(note.read_text()) if note.exists() else None
        if old != json.loads(json.dumps(settings)):
            raise SystemExit(f"{out} is there already, " + ("with other settings or code" if old else "and not from this program") + ": give another --out")
        if (out / "meta" / "info.json").exists():
            raise SystemExit(f"{out} is finished already: give another --out")
    E.fetch(assets)                                  # a clear message now instead of one from every worker
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(settings, indent=1) + "\n")
    jobs = plan(settings["episodes"], settings["tasks"], settings["pinned_frac"], settings["noise_frac"], settings["seed"])
    left = [j for j in jobs if not part_path(out, j["episode"]).exists()]
    print(f"{len(left)} of {len(jobs)} episodes to make, {workers} worker{'s' * (workers > 1)}, into {out}", flush=True)
    args = (str(out), settings["episodes"], settings["layout_start"], settings["seed"], assets)
    t0, done = time.time(), 0

    def tell(said):
        nonlocal done
        done += 1
        if said["failed_layouts"]:
            print(f"episode {said['episode']} {said['task']}: failed on layouts {said['failed_layouts']}, made on {said['layout']}", flush=True)
        if done % 50 == 0 or done == len(left):
            sec = (time.time() - t0) / done
            print(f"{done} of {len(left)}, {sec:.2f} s an episode, {sec * (len(left) - done) / 60:.0f} min left", flush=True)
    if workers == 1:
        for j in left:
            tell(make(j, *args))
    else:                                            # fresh processes: a forked one would share the parent's graphics
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            todo = [pool.submit(make, j, *args) for j in left]
            try:
                for f in as_completed(todo):
                    tell(f.result())
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    stats = finish(out, settings)
    return dict(stats, wall_seconds=round(time.time() - t0, 1), made=len(left))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="a new folder, or an unfinished one of the same settings")
    ap.add_argument("--episodes", type=int, default=2400)
    ap.add_argument("--layout-start", type=int, default=FIRST_LAYOUT,
                    help=f"the first layout, {FIRST_LAYOUT} or more; separate runs for one training set: at least {TRIES} x --episodes apart, as failed episodes move on to later layouts")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), help="default: all that are not held out")
    ap.add_argument("--allow-heldout-tasks", action="store_true", help=f"also take {' and '.join(HELD_OUT)}; they are then no test of new tasks any more")
    ap.add_argument("--pinned-frac", type=float, default=0.15, help="the share in the evaluator's own scene")
    ap.add_argument("--noise-frac", type=float, default=0.5, help="the share with pushes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--assets", default=None, help="folder of the arm's files (default: where so100_env.py looks)")
    ap.add_argument("--check", type=int, nargs="?", const=20, default=None, metavar="N", help="a trial: N episodes (20), half of them plain; reads every frame back and draws check.jpg")
    a = ap.parse_args(argv)
    if a.check is not None:
        a.episodes, a.pinned_frac = a.check, 0.5
    if a.episodes < 1 or a.workers < 1 or a.seed < 0 or not 0 <= a.pinned_frac <= 1 or not 0 <= a.noise_frac <= 1:
        ap.error("--episodes and --workers start at 1, --seed at 0; --pinned-frac and --noise-frac are shares from 0 to 1")
    guard(a.layout_start, a.tasks, a.allow_heldout_tasks)
    out = Path(a.out).expanduser()
    code = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16] for f in ("sim_gen.py", "so100_env.py")}
    settings = dict(episodes=a.episodes, layout_start=a.layout_start, tasks=list(a.tasks), pinned_frac=a.pinned_frac, noise_frac=a.noise_frac, seed=a.seed, units="degrees", fps=FPS,
                    spread=list(SPREAD), code=code)
    with locked(out):
        try:
            return run(a, out, settings)
        finally:
            shutil.rmtree(out / STAGED, ignore_errors=True)


def run(a, out: Path, settings: dict) -> dict:
    """Make, read back, and only then publish."""
    stats, staged = generate(out, settings, a.workers, a.assets), out / STAGED
    try:
        read = verify(staged, None if a.check is not None else set(range(0, a.episodes, max(1, a.episodes // 50))))
    except Broken as e:
        for ep in e.episodes:                        # the same command makes these again
            part_path(out, ep).unlink()
        raise
    for name, r in stats["success"].items():
        print(f"  {name:<18} kept {r['kept']:>5} of {r['tries']:>5} tries, {100 * r['success']:.1f}%", flush=True)
    print(f"{read['episodes']} episodes, {stats['steps']} steps ({stats['hours']} h) in {out}, {stats['wall_seconds']} s; read back with LeRobotSet, {read['frames_decoded']} pictures decoded", flush=True)
    if a.check is not None:
        sheet(staged, out / "check.jpg", range(a.episodes), 4)
        print(f"look at {out / 'check.jpg'}", flush=True)
        if stats["success"]["all"]["success"] < 0.8:
            raise SystemExit(f"the scripted hand did only {100 * stats['success']['all']['success']:.0f}% of its tries: find out why before making more")
    publish(out)
    return stats


if __name__ == "__main__":
    main()
