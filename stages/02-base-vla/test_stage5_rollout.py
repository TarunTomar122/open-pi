"""tools/sim_practice/rollout.py against a made-up simulator and a made-up policy server that answers as v1's or as run v2's, and
stage5.py's packing of what it writes. No simulator, no GPU, no weights. Run from the repo root:
  uv run --with-requirements stages/02-base-vla/train.py --with opencv-python-headless --with transforms3d \\
      python stages/02-base-vla/test_stage5_rollout.py"""
import io
import json
import sys
import tempfile
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1] / "tools" / "sim_practice"
sys.path[:0] = [str(HERE), str(TOOLS)]
BASE = np.array([[0.0, -1, 0, 0.147], [1, 0, 0, 0.028], [0, 0, 1, 0.87], [0, 0, 0, 1]])     # turned, so a mix-up of frames shows
CLOSE_AT = 0.05                    # the made-up policy closes the gripper below this height


class Env:
    """The four direct tasks and the practice tasks, as far as rollout.py looks at them: a hand that goes where it is told and
    an object that is held once the gripper closes on it at the right place and angle. The picture's grey level is the step."""

    def __init__(self, task):
        import direct_states as D
        self.task, self.D, self.env = task, D, None
        self._max_episode_steps = 120 if "eggplant" in task else 60
        self.agent = NS(robot=NS(pose=NS(to_transformation_matrix=lambda: BASE)))
        self.unwrapped, self.tcp = self, NS(pose=NS(p=None))
        self._xy_configs, self._quat_configs = [np.array([[-0.1, 0.0], [-0.2, 0.05]])], [np.array(D.quats(np.zeros(6)))]

    @property
    def spec(self):
        return NS(max_episode_steps=self._max_episode_steps)

    def close(self):
        pass

    def get_language_instruction(self):
        return "put it there"

    def reset(self, options):
        self.n, self.held, self.angle, self.at = 0, 0, 0.0, np.array([0.25, 0.0, 0.2])      # the hand, in the base's frame
        xy, q = self._xy_configs[0], self._quat_configs[0]
        self.yaw = 2 * np.arctan2(q[0][3], q[0][0])
        self.episode_source_obj = NS(name="source", pose=NS(p=np.r_[xy[0], 0.87]))
        self.episode_target_obj = NS(name="target", pose=NS(p=np.r_[xy[1], 0.87]))
        return self.obs(), {"practice_objects": [("source", "source")]}

    def obs(self):
        import rollout as R
        from transforms3d.quaternions import mat2quat
        self.tcp.pose.p = (BASE @ np.r_[self.at, 1])[:3]
        c, s = np.cos(self.angle), np.sin(self.angle)
        q = mat2quat(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R.S.DEFAULT_ROT)
        frame = np.full((480, 640, 3), 2 * self.n, np.uint8)
        return dict(agent=dict(eef_pos=np.r_[self.at, q, 1.0]), image={"3rd_view_camera": dict(rgb=frame)})

    def step(self, a):
        self.n += 1
        self.at, self.angle = self.at + a[:3], self.angle + a[5]
        d = (np.linalg.inv(BASE) @ np.r_[self.episode_source_obj.pose.p, 1])[:2] - self.at[:2]
        there = np.linalg.norm(d) < 0.02 if "eggplant" in self.task else abs(self.D.needed_turn(self.yaw) - self.angle) < 0.2
        self.held = self.held + 1 if a[6] < 0 and there else 0
        return self.obs(), 0.0, False, self.n >= self._max_episode_steps, dict(success=self.held > 3, is_src_obj_grasped=self.held > 0)


class Server:
    """A policy that only goes down and closes, with the /info of a v1 or a run-v2 server; it looks at what each call brings."""

    def __init__(self, v2):
        self.calls, me = [], self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self, code, body):
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                info = dict(ckpt="made-up", weights="EMA", run_id="r")
                self.answer(200, json.dumps(dict(info, v2=dict(past_seconds=[5, 4, 3, 2, 1], fps=5.0)) if v2 else info).encode())

            def do_POST(self):
                z = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
                try:
                    me.look(z, v2)
                except AssertionError as e:
                    return self.answer(500, repr(e).encode())
                chunk = np.zeros((8, 7), np.float32)
                chunk[:, 2], chunk[:, 6] = -0.005, float(z["state"][2] > CLOSE_AT)
                b = io.BytesIO()
                np.savez(b, chunk_norm=chunk, chunk_raw=chunk, state_norm=z["state"], seconds=np.float32(0), nonfinite=np.int32(0))
                self.answer(200, b.getvalue())

            def log_message(self, *a):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def look(self, z, v2):
        assert z["image"].shape == (256, 256, 3) and z["noise"].shape == (8, 7), "shapes"
        assert ("past_images" in z) == v2, f"past frames sent: {'past_images' in z}"
        if v2:
            n = int(z["step"])
            assert int(z["image"][9, 9, 0]) == 2 * n, "the current frame is not the step's"
            back = n - 5 * np.arange(5, 0, -1)
            assert z["past_valid"].tolist() == (back >= 0).tolist(), (n, z["past_valid"])
            assert z["past_images"][:, 9, 9, 0].tolist() == np.where(back >= 0, 2 * back, 0).tolist(), (n, "past frames")
            assert str(z["episode"]).count("/") == 2, "episode"
        self.calls.append(str(z["instruction"]))


def main():
    sys.modules["sapien"], sys.modules["sapien.core"] = types.ModuleType("sapien"), types.ModuleType("sapien.core")
    sys.modules["sapien"].core = sys.modules["sapien.core"]
    for n in ("simpler_env", "practice_envs"):
        sys.modules[n] = types.ModuleType(n)
        sys.modules[n].make = Env
    import direct_states as D
    import practice_tasks as P
    import rollout as R
    import stage5 as S5
    with tempfile.TemporaryDirectory(prefix="opi-s5r-") as t:
        t = Path(t)

        def cli(module, *args, ok=True):
            old, sys.argv = sys.argv, ["x", *map(str, args)]
            try:
                module.main()
            except SystemExit as e:
                assert not ok, e
                return str(e)
            finally:
                sys.argv = old
            assert ok, f"accepted {args}"

        cli(D, "write", "--out", t / "states")
        cli(D, "extend", "--out", t / "states")
        spoon, carrot, _, egg = D.TASKS
        for v2 in (False, True):
            s, out = Server(v2), t / f"raw{int(v2)}"
            go = lambda *a, **k: cli(R, "--direct", t / "states", "--policy", "2b", "--server", s.url, "--out", k.pop("out", out), *a, **k)
            meta = lambda task, k, out=out: json.loads(str(np.load(out / "2b" / task / f"{k}-0.npz")["meta"]))
            # alone it does not turn or reach: every win below is the steering's
            go("--tasks", egg, "--layouts", "100000-100001", out=t / f"plain{int(v2)}")
            assert not any(meta(egg, k, t / f"plain{int(v2)}")["success"] for k in (100000, 100001))
            go("--tasks", spoon, carrot, "--guide-turn", "--layouts", "100000-100005", "--claims", "a", "--tag", "x")
            go("--tasks", egg, "--guide-reach", "--layouts", "100000-100003")
            for task, n in ((spoon, 6), (carrot, 6), (egg, 4)):
                for k in range(100000, 100000 + n):
                    m = meta(task, k)
                    assert m["success"] and m["guided"] and m["steered_steps"] > 0 and m["direct"] and m["sim_data"], m
                    assert (m.get("guide") == "reach" and m["aligned"]) if task == egg else abs(m["wanted_turn"] - D.needed_turn(m["state"][4])) < 1e-3
                z = np.load(out / "2b" / task / "100000-0.npz")
                assert np.abs(z["command"][:, 5]).max() <= 0.1729 and np.abs(z["command"][:, :2]).max() <= R.REACH_STEP + 1e-6
            # the dev check writes outcomes alone, and nothing steers it
            go("--dev", "--tasks", "direct", "--layouts", "200000-200001", out=t / f"dev{int(v2)}")
            got = list((t / f"dev{int(v2)}").rglob("*-0.*"))
            assert len(got) == 8 and all(f.suffix == ".json" and "guided" not in json.loads(f.read_text()) for f in got)
            for bad in (("--dev", "--guide-turn", "--tasks", spoon, "--layouts", "200000-200000"), ("--dev", "--guide-reach", "--tasks", egg, "--layouts", "200000-200000"),
                        ("--guide-turn", "--tasks", egg, "--layouts", "100000-100000"), ("--guide-reach", "--tasks", carrot, "--layouts", "100000-100000"),
                        ("--tasks", spoon, "--layouts", "200000-200000"), ("--tasks", P.FIRST_TASKS[0], "--layouts", "100000-100000")):
                go(*bad, ok=False)
            # the practice tasks, with a call every 4 steps and with one every step
            for more in ((), ("--ensemble", "adaptive")):
                cli(R, "--policy", "2b", "--server", s.url, "--tasks", P.PRACTICE_TASKS[0], "--layouts", "1100-1100", "--out", t / f"pt{int(v2)}", *more)
            assert len(s.calls) > 100 and len(list((t / f"pt{int(v2)}").rglob("*.npz"))) == 2
            # what stage5.py makes of it: at most 4 guided wins a task, and the frames train.py reads
            info = S5.pack(out, t / f"p{int(v2)}" / "practice-01", 1, (), 4)
            assert info["outcomes"] == {"guided": 12, "guided, over the cap": 4} and info["guided_cap"] == 4 and info["kept"] == 12, info
            assert S5.pack(out, t / f"all{int(v2)}", 1)["kept"] == 16
            f = S5.PracticeFrames(t / f"p{int(v2)}", type("N", (), dict(action=staticmethod(lambda x: np.array(x, np.float32)), state7=staticmethod(lambda x: np.array(x, np.float32)))))
            assert {e["task"] for e in f.episodes} == {spoon, carrot, egg} and f[0]["image"].shape == (256, 256, 3)
        a, b = (np.load(t / f"raw{k}" / "2b" / spoon / "100003-0.npz") for k in (0, 1))
        assert all(np.array_equal(a[k], b[k]) for k in ("command", "state", "jpeg", "success"))       # v2's extra inputs change nothing else
        e = Env(spoon)
        R.set_step_limit(e, 90)
        assert e.spec.max_episode_steps == 90
    print("PASS rollout.py on a made-up simulator, with a v1 and a run-v2 server: direct, dev, --guide-turn, --guide-reach, the ensemble, packing with a cap")


if __name__ == "__main__":
    main()
