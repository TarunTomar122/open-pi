"""The HTTP half of every policy server of the suite. Requests from the simulator workers wait in one queue;
the model takes up to max_batch of them at once, so a few workers share one forward pass.

  POST /act   an .npz: robot, image [S, S, 3], state [D], instruction, noise [8, D]; optional past_images
              [5, S, S, 3], past_valid [5], episode, step, and the wrist camera: wrist_image [S, S, 3], or for a
              two-arm robot wrist_left_image and wrist_right_image, each [S, S, 3]
              answer: an .npz with chunk_raw [8, D] in the robot's units, seconds, nonfinite, batch
  GET /info   JSON: the checkpoint, and per robot what the client must send and how much of a chunk it runs
"""
from __future__ import annotations

import io
import json
import queue
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


class Batcher:
    """act(list of requests) -> list of answers, run on one thread. wait_ms: how long the first request of a batch
    waits for company."""

    def __init__(self, act, max_batch: int, wait_ms: float):
        self.act, self.max, self.wait, self.q, self.sizes = act, max_batch, wait_ms / 1000, queue.Queue(), []

    def ask(self, req):
        box = dict(req=req, done=threading.Event())
        self.q.put(box)
        box["done"].wait()
        if "error" in box:
            raise RuntimeError(box["error"])
        return box["out"]

    def run(self):
        while True:
            boxes = [self.q.get()]
            end = time.time() + self.wait
            while len(boxes) < self.max:
                try:
                    boxes.append(self.q.get(timeout=max(0.0, end - time.time())))
                except queue.Empty:
                    break
            self.sizes.append(len(boxes))
            t0 = time.time()
            try:
                outs = self.act([b["req"] for b in boxes])
                for b, o in zip(boxes, outs):
                    b["out"] = dict(o, seconds=np.float32((time.time() - t0) / len(boxes)), batch=np.int32(len(boxes)))
            except Exception as e:           # noqa: BLE001 - told to every client of the batch; the server goes on
                traceback.print_exc()
                for b in boxes:
                    b["error"] = f"{type(e).__name__}: {e}"
            for b in boxes:
                b["done"].set()


def serve(act, info: dict, host: str, port: int, max_batch: int = 8, wait_ms: float = 5.0):
    """Answers on many threads; the model runs on the calling thread (torch.compile and CUDA stay on one)."""
    batcher = Batcher(act, max_batch, wait_ms)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True       # else every answer waits 40 ms for the client's delayed ACK

        def _send(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/info":
                return self._send(404, b"not found", "text/plain")
            n = batcher.sizes
            self._send(200, json.dumps(dict(info, calls=int(sum(n)), batches=len(n),
                                            mean_batch=round(float(np.mean(n)), 2) if n else None)).encode(), "application/json")

        def do_POST(self):
            try:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path != "/act":
                    return self._send(404, b"not found", "text/plain")
                z = np.load(io.BytesIO(body), allow_pickle=False)
                req = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
                if req.get("robot") not in info["robots"]:
                    return self._send(400, f"this server has no robot {req.get('robot')!r}".encode(), "text/plain")
                buf = io.BytesIO()
                np.savez(buf, **batcher.ask(req))
                self._send(200, buf.getvalue(), "application/octet-stream")
            except Exception as e:           # noqa: BLE001
                self._send(500, f"{type(e).__name__}: {e}".encode(), "text/plain")

        def log_message(self, *a):
            pass

    ThreadingHTTPServer.daemon_threads = True
    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"serving on http://{host}:{port} (up to {max_batch} calls in one batch)", flush=True)
    batcher.run()
