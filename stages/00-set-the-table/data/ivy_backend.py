"""A second labeller for reason_v2.py label (--backend ivy): an open Qwen vision model behind Ivy's annotation jobs.

IvyEndpoint has the chat() of reason_v2.Endpoint, so the prompt, the checks, the repair turns and the resume logic are the
same. Requests are gathered into jobs of up to 40: the keyframes of 8 chains go into one video, one frame per image, and the
job's script asks the model about each chain's window of it (Ivy stops a script after 300 s, so 8 at once and no more). Two things differ from the first labeller: the images follow the text (the text
says <image k> where each one belongs), and as the model takes about 32 images at once, longer chains get two or four
keyframes in one image. A job is never stopped once it runs, and its answers are kept (ivy-jobs/), so a restart picks up
the answers that were paid for.

Ivy's sign-in stays on the user's computer: the labeller asks through a Modal queue, and there
  OPI_IVY_HELPER=<setup.py> python ivy_backend.py relay
passes the calls on.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import io
import json
import lzma
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

MODEL = "qwen/qwen3-vl-235b-a22b-instruct"
BATCH, PER_CLIP, WAIT_S = 40, 8, 45           # chains in a job and in one of its videos; how long a job that is not full waits for more
JOBS = 4                         # jobs at once
MAX_IMAGES = 30                  # images in a question (32 pass, 35 are refused)
MAX_SCRIPT = 95_000              # Ivy takes 100,000 characters
FPS = 2
LIMIT_S = 280                    # Ivy ends a script at 300 s, and its answers are lost; what is not there by now is given up
CELLS = {1: ("",), 2: (", left half", ", right half"), 4: (", top left", ", top right", ", bottom left", ", bottom right")}
QUEUE, ANSWERS = "opi-ivy-calls", "opi-ivy-answers"

SCRIPT = """import base64, json, lzma, time
from concurrent.futures import ThreadPoolExecutor, wait
B = {blob!r}
def annotate(clip, ctx):
    began = time.time()
    P = json.loads(lzma.decompress(base64.b85decode(B)))[(clip.name or "").replace(".mp4", "")]
    def one(p):
        t0, t1 = p["at"] / {fps}, (p["at"] + p["n"] - 1) / {fps}        # both ends count; Ivy rounds outwards
        got = sum(1 for _ in ctx.frames(every_n=1, t0=t0, t1=t1))
        if got != p["n"]:
            return "ERR frames " + str(got) + " of " + str(p["n"])
        for k in range(3):
            try:
                return ctx.ask_frames(p["q"], every_n=1, max_frames=p["n"], t0=t0, t1=t1, model={model!r}, max_tokens={max_tokens})
            except Exception as e:
                err = "ERR " + repr(e)[:400]
                if "rejected the input" in err or "Truncated" in err or time.time() - began > {limit} / 2:
                    break
                time.sleep(5)
        return err
    ex = ThreadPoolExecutor(len(P))
    f = [ex.submit(one, p) for p in P]
    done, _ = wait(f, timeout={limit} - (time.time() - began))
    ex.shutdown(wait=False, cancel_futures=True)
    a = [(x.result() if not x.exception() else "ERR " + repr(x.exception())[:300]) if x in done else "ERR too slow" for x in f]
    return {{"notes": {{"r%02d" % i: x for i, x in enumerate(a)}}, "summary": str(len(a)) + " chains"}}
"""


def write_json(path: Path, x):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x))
    os.replace(tmp, path)


def grid(n: int) -> int:
    """Keyframes in one image, for a chain of n."""
    for m in CELLS:
        if n <= m * MAX_IMAGES:
            return m
    raise ValueError(f"{n} keyframes are too many for one question")


def flatten(messages: list[dict]) -> tuple[str, list[bytes], int]:
    """(text, JPEGs, keyframes in one image) of a chat request with its images between the text parts."""
    jpegs = [base64.b64decode(p["image_url"]["url"].split(",", 1)[1]) for m in messages if isinstance(m["content"], list)
             for p in m["content"] if p["type"] == "image_url"]
    cells, out, k = CELLS[m_ := grid(len(jpegs))], [], 0
    for i, m in enumerate(messages):
        if isinstance(m["content"], str):
            out.append(m["content"] if m["role"] == "system" or i < 2 else
                       ("Your earlier reply was:\n" if m["role"] == "assistant" else "") + m["content"])
            continue
        out.append("The keyframe images are attached to this message in time order: image 1 comes first, then image 2, and so on."
                   + (f" Each image shows {m_} keyframes side by side, in reading order." if m_ > 1 else "")
                   + " Where the text says <image k>, look there. Ignore any other time stamps on the images.")
        for p in m["content"]:
            if p["type"] == "text":
                out.append(p["text"])
            else:
                out.append(f"<image {k // m_ + 1}{cells[k % m_]}>")
                k += 1
    return "\n\n".join(out), jpegs, m_


def tile(jpegs: list[bytes], m: int) -> list[bytes]:
    if m == 1:
        return jpegs
    from PIL import Image
    ims, out = [Image.open(io.BytesIO(j)).convert("RGB") for j in jpegs], []
    w, h = ims[0].size
    for i in range(0, len(ims), m):
        sheet = Image.new("RGB", (2 * w, h * m // 2))
        for c, im in enumerate(ims[i:i + m]):
            sheet.paste(im, (c % 2 * w, c // 2 * h))
        b = io.BytesIO()
        sheet.save(b, "JPEG", quality=95)
        out.append(b.getvalue())
    return out


def pack(prompts: dict[str, list[dict]], max_tokens: int) -> str:
    blob = base64.b85encode(lzma.compress(json.dumps(prompts).encode(), preset=9)).decode()
    return SCRIPT.format(blob=blob, fps=FPS, model=MODEL, max_tokens=max_tokens, limit=LIMIT_S)


def result(note: str | None) -> tuple[int, object]:
    """The (status, reply) that reason_v2's label expects, from one answer of a job."""
    if note is None:
        return 0, "no answer in the job"
    if note.startswith("ERR "):
        if "Truncated" in note:
            return 200, {"choices": [{"finish_reason": "length", "message": {"content": ""}}], "usage": {}}
        return (400 if "rejected the input" in note or "ERR frames" in note or "ERR too slow" in note else 500), note[:300]
    return 200, {"choices": [{"finish_reason": "stop", "message": {"content": note}}], "usage": {}}


class Request:
    def __init__(self, body: dict):
        self.text, self.jpegs, self.m = flatten(body["messages"])
        self.max_tokens, self.key = body["max_tokens"], hashlib.sha256(self.text.encode()).hexdigest()[:24]
        self.t0, self.done, self.out = time.time(), threading.Event(), None

    def end(self, status, res):
        self.out = (status, res)
        self.done.set()


class IvyEndpoint:
    model, max_workers = MODEL, BATCH * JOBS

    def __init__(self, folder: Path, project: str, floor: float, call=None):
        """folder: where the jobs are written down. floor: no new job once the balance would go under it."""
        self.folder, self.project, self.floor, self.call = Path(folder) / "ivy-jobs", project, floor, call or queue_call
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock, self.waiting, self.running, self.per_job = threading.Lock(), collections.defaultdict(list), 0, 1.2
        self.kept, self.closed = {}, None
        for p in sorted(self.folder.glob("*.json")):         # jobs that ran while no one was there to read the answers
            j = json.loads(p.read_text())
            if not j.get("read"):
                self.kept.update({k: n for k, n in zip(j["keys"], self.collect(j)) if result(n)[0] == 200})
                write_json(p, {**j, "read": True})
        threading.Thread(target=self.feed, daemon=True).start()

    def scrub(self, text) -> str:
        return str(text)

    def chat(self, body: dict):
        r = Request(body)
        if r.key in self.kept:
            return *result(self.kept.pop(r.key)), 0.0
        with self.lock:
            if self.closed:
                return 402, self.closed, 0.0
            self.waiting[r.m].append(r)
        r.done.wait()
        return *r.out, time.time() - r.t0

    def feed(self):
        while True:
            time.sleep(1)
            with self.lock:
                for m, q in self.waiting.items():
                    if q and self.running < JOBS and (len(q) >= BATCH or time.time() - q[0].t0 > WAIT_S):
                        part, self.waiting[m] = q[:BATCH], q[BATCH:]
                        self.running += 1
                        threading.Thread(target=self.job, args=(part,), daemon=True).start()

    def job(self, part: list[Request]):
        try:
            self.run(part)
        except Exception as e:
            print(f"   ivy job: {type(e).__name__}: {str(e)[:300]}", flush=True)
        finally:
            for r in part:
                if not r.done.is_set():
                    r.end(0, "the job failed")
            with self.lock:
                self.running -= 1

    def ask(self, tool: str, **args) -> dict:
        r = self.call(tool, args)
        if not isinstance(r, dict) or r.get("error") and not (tool == "get_job" and r.get("status")):
            raise RuntimeError(f"{tool}: {str(r)[:300]}")
        return r

    def afford(self) -> bool:
        balance = self.ask("get_account")["balance_usd"]
        with self.lock:
            if balance - self.running * self.per_job < self.floor:
                self.closed = f"credit floor: {balance:.2f} left"
                for q in self.waiting.values():
                    for r in q:
                        r.end(402, self.closed)
                    q.clear()
        return not self.closed

    def run(self, part: list[Request]):
        if not self.afford():
            for r in part:
                r.end(402, self.closed)
            return
        while True:
            videos, prompts = {}, {}
            for i in range(0, len(part), PER_CLIP):
                name = uuid.uuid4().hex[:12]
                videos[name], prompts[name] = [], []
                for r in part[i:i + PER_CLIP]:
                    own = tile(r.jpegs, r.m)
                    prompts[name].append(dict(q=r.text, at=len(videos[name]), n=len(own)))
                    videos[name] += own
            script = pack(prompts, max(r.max_tokens for r in part))
            if len(script) <= MAX_SCRIPT:
                break
            part, rest = part[:len(part) // 2], part[len(part) // 2:]
            with self.lock:                                  # the rest goes with the next job
                self.waiting[rest[0].m][:0] = rest
        clips = [self.upload(name, frames) for name, frames in videos.items()]
        images = sum(map(len, videos.values()))
        e = self.ask("estimate_annotation", project_id=self.project, clip_ids=clips, script=script, media="cpu",
                     description=f"reasoning, {len(part)} chains")
        j = dict(job=e["id"], clips=clips, keys=[r.key for r in part], images=images, t=time.time())
        path = self.folder / f"{int(j['t'])}-{e['id']}.json"
        write_json(path, j)
        try:
            self.ask("run_annotation", job_id=e["id"])
        except RuntimeError as x:                            # it may run all the same: collect() sees it
            print(f"   ivy job {e['id']}: {str(x)[:200]}", flush=True)
        for r, note in zip(part, self.collect(j)):
            r.end(*result(note))
        write_json(path, {**j, "read": True})

    def upload(self, name: str, frames: list[bytes]) -> str:
        import requests
        name += ".mp4"
        tmp = Path("/tmp") / name
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-c:v", "mjpeg", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                        "-crf", "12", "-g", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], input=b"".join(frames), check=True)
        data = tmp.read_bytes()
        tmp.unlink()
        u = self.ask("prepare_video_upload", filename=name, size_bytes=len(data), project_id=self.project)
        requests.post(u["url"], data=u["fields"], files={"file": (name, data)}, timeout=300).raise_for_status()
        self.ask("complete_video_upload", clip_id=u["clip_id"], filename=name, project_id=self.project, name=name)
        for _ in range(60):
            time.sleep(5)
            if (v := self.ask("get_video", clip_id=u["clip_id"])).get("duration_s"):
                if v["frame_count"] != len(frames):
                    raise RuntimeError(f"the video has {v['frame_count']} frames, not {len(frames)}")
                return u["clip_id"]
        raise RuntimeError("the video was not ready after 5 minutes")

    def paid(self, tool: str, **args) -> dict:
        """ask() for a job that is paid for: keep asking for half a day."""
        for k in range(200):
            try:
                return self.ask(tool, **args)
            except RuntimeError as e:
                last = e
                time.sleep(min(10 * (k + 1), 240) if self.call is queue_call else 5)
        raise last

    def collect(self, j: dict) -> list[str | None]:
        """Waits for a job and returns its answers in order."""
        while True:
            g = self.paid("get_job", job_id=j["job"], kind="annotation")
            if g.get("status") in ("completed", "failed", "error", "partial", "stopped", "cancelled", "completed_with_errors"):
                break
            if g.get("status") == "estimated" and time.time() - j["t"] > 600:
                return [None] * len(j["keys"])               # written down, but never started
            time.sleep(15)
        if g.get("status") != "completed":
            print(f"   ivy job {j['job']}: {g.get('status')}: {str(g.get('error') or g.get('errors'))[:300]}", flush=True)
        got = [self.paid("get_annotations", clip_id=c).get("notes") or {} for c in j["clips"]]
        a = g.get("actual") or {}
        print(f"   ivy job {j['job']}: {len(j['keys'])} chains, {j['images']} images, {sum(len(x) for n in got for x in n.values()):,} characters, "
              f"{a.get('wall_s')} s, {a.get('credits')} credits", flush=True)
        return [got[i // PER_CLIP].get(f"r{i % PER_CLIP:02d}") for i in range(len(j["keys"]))]


# ---------------------------------------------------------------- the way to the user's computer

def queue_call(tool: str, args: dict, wait_s: int = 1800) -> dict:
    """Ask the relay. It may be away for a while (a sleeping laptop): wait, then give up on this call."""
    import modal
    q, a, key = modal.Queue.from_name(QUEUE, create_if_missing=True), modal.Dict.from_name(ANSWERS, create_if_missing=True), uuid.uuid4().hex
    q.put(dict(id=key, tool=tool, args=args, t=time.time()))
    t0 = time.time()
    while time.time() - t0 < wait_s:
        time.sleep(1)
        if (r := a.pop(key, None)) is not None:
            return r
    return {"error": "no answer from the relay"}


def helper(tool: str, args: dict) -> dict:
    """One call with the signed-in helper that Ivy gives for terminals."""
    p = subprocess.run([sys.executable, "-I", os.environ["OPI_IVY_HELPER"], "--endpoint", "https://interlatent-api.fly.dev/api/mcp/",
                        "--personal", "--all-tools", "call", tool, "--arguments", "-"], input=json.dumps(args), capture_output=True, text=True)
    try:
        return json.loads(p.stdout)
    except ValueError:
        return {"error": (p.stdout + p.stderr)[-400:]}


READ_ONLY = ("get_account", "get_video", "get_job", "get_annotations")
ALLOWED = READ_ONLY + ("prepare_video_upload", "complete_video_upload", "estimate_annotation", "run_annotation")


def relay():
    import modal
    q, a = modal.Queue.from_name(QUEUE, create_if_missing=True), modal.Dict.from_name(ANSWERS, create_if_missing=True)
    print("relay: ready", flush=True)
    while True:
        try:
            if (c := q.get(block=True, timeout=60)) is None:
                continue
            if c["tool"] not in ALLOWED:
                r = {"error": "not a tool of the labeller"}
            elif time.time() - c["t"] > 1700:                # the asker has given up: do not act for it
                continue
            else:
                for k in range(4 if c["tool"] in READ_ONLY else 1):
                    r = helper(c["tool"], c["args"])
                    if "error" not in r or c["tool"] == "get_job" and r.get("status"):
                        break
                    time.sleep(5 * (k + 1))
            a.put(c["id"], r)
            print(time.strftime("%H:%M:%S"), c["tool"], "error" if "error" in r and not r.get("status") else "ok", flush=True)
        except Exception as e:
            if type(e).__name__ != "Empty":
                print(f"relay: {type(e).__name__}", flush=True)
                time.sleep(10)


if __name__ == "__main__":
    if sys.argv[1:] != ["relay"]:
        raise SystemExit(__doc__)
    relay()
