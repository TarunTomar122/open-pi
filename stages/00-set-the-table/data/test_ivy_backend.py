"""ivy_backend.py with a stand-in for Ivy: requests become jobs, answers go back to the right chain, no money past the floor."""
import base64
import io
import json
import lzma
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import ivy_backend as I
import reason_v2 as V

Image = pytest.importorskip("PIL.Image")


def body(n, name="a"):
    b = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(b, "JPEG")
    url = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    parts = [{"type": "text", "text": f"Chain {name}"}]
    for i in range(n):
        parts += [{"type": "text", "text": f"key {i}"}, {"type": "image_url", "image_url": {"url": url}}]
    return V.body_for([{"role": "system", "content": "rules"}, {"role": "user", "content": parts}])


class Fake:
    """Answers each chain with its own name; `lost` calls of run_annotation fail although the job runs."""

    def __init__(self, balance=50.0, lost=False):
        self.balance, self.lost, self.scripts, self.jobs = balance, lost, {}, []

    def __call__(self, tool, args):
        if tool == "get_account":
            return {"balance_usd": self.balance}
        if tool == "estimate_annotation":
            assert len(args["clip_ids"]) <= 5
            self.scripts.update(json.loads(lzma.decompress(base64.b85decode(re.search(r"\nB = '(.*)'\n", args["script"])[1]))))
            return {"id": "job-" + args["clip_ids"][0]}
        if tool == "run_annotation":
            self.jobs.append(args["job_id"])
            return {"error": "timeout"} if self.lost else {"status": "running"}
        if tool == "get_job":
            return {"status": "completed", "error": None, "actual": {}}
        if tool == "get_annotations":
            return {"notes": {f"r{i:02d}": re.search(r"Chain (\w+)", p["q"])[1] for i, p in enumerate(self.scripts[args["clip_id"]])}}


def endpoint(tmp_path, monkeypatch, fake, floor=6.0):
    monkeypatch.setattr(I, "WAIT_S", 0.5)
    monkeypatch.setattr(I.IvyEndpoint, "upload", lambda self, name, frames: name)
    return I.IvyEndpoint(tmp_path, "p", floor, call=fake)


def text(res):
    return res["choices"][0]["message"]["content"]


@pytest.mark.parametrize("n,m,images", [(30, 1, 30), (31, 2, 16), (55, 2, 28), (70, 4, 18)])
def test_flatten(n, m, images):
    t, jpegs, got = I.flatten(body(n)["messages"])
    assert got == m and len(I.tile(jpegs, m)) == images <= I.MAX_IMAGES and t.startswith("rules")
    assert t.count("<image ") == n + 1 and f"key {n - 1}\n\n<image {images}" in t


def test_repair_turn_is_in_the_text():
    msgs = body(2)["messages"] + [{"role": "assistant", "content": "{bad}"}, {"role": "user", "content": "problems"}]
    assert I.flatten(msgs)[0].endswith("Your earlier reply was:\n{bad}\n\nproblems")


def test_answers_go_to_their_chains(tmp_path, monkeypatch):
    fake = Fake(lost=True)
    ep = endpoint(tmp_path, monkeypatch, fake)
    with ThreadPoolExecutor(60) as ex:
        got = list(ex.map(lambda i: ep.chat(body(2 if i % 2 else 33, f"c{i}")), range(60)))
    assert [text(r) for _, r, _ in got] == [f"c{i}" for i in range(60)] and len(fake.jobs) == 2
    assert {s for s, _, _ in got} == {200}


def test_a_restart_reads_the_answers_that_were_paid_for(tmp_path, monkeypatch):
    fake = Fake()
    ep = endpoint(tmp_path, monkeypatch, fake)
    assert text(ep.chat(body(2, "x"))[1]) == "x"
    p = next((tmp_path / "ivy-jobs").glob("*.json"))
    while not json.loads(p.read_text()).get("read"):
        time.sleep(0.05)
    p.write_text(json.dumps({k: v for k, v in json.loads(p.read_text()).items() if k != "read"}))       # as if it died here
    again = endpoint(tmp_path, monkeypatch, fake)
    assert text(again.chat(body(2, "x"))[1]) == "x" and len(fake.jobs) == 1


def test_no_job_under_the_floor(tmp_path, monkeypatch):
    fake = Fake(balance=6.2)
    status, why, _ = endpoint(tmp_path, monkeypatch, fake).chat(body(2))
    assert status == 402 and V.is_quota(status, why) and not fake.jobs


def test_error_notes():
    assert I.result("ERR RuntimeError('The model provider rejected the input')")[0] == 400
    assert I.result("ERR VLMTruncatedError()")[1]["choices"][0]["finish_reason"] == "length"
    assert I.result("ERR too slow")[0] == 400 and I.result("ERR TimeoutError()")[0] == 500 and I.result(None)[0] == 0


def test_patient_pauses():
    assert [V.pause_for(k, 0, 12) / 60 for k in range(5)] == [15, 30, 60, 120, 120]
    assert V.pause_for(9, 12 * 3600, 12) is None and V.pause_for(9, 11.9 * 3600, 12) == 7200


def test_the_script_gives_up_the_slow_ones_and_keeps_the_rest(monkeypatch):
    import types
    monkeypatch.setattr(I, "LIMIT_S", 1)
    env = {}
    exec(I.pack({"v": [dict(q="fast", at=0, n=2), dict(q="slow", at=2, n=2), dict(q="odd", at=4, n=3)]}, 100), env)

    class Ctx:
        def frames(self, every_n, t0, t1):
            return range(2)

        def ask_frames(self, q, **kw):
            time.sleep(2.5 if q == "slow" else 0)
            return q
    notes = env["annotate"](types.SimpleNamespace(name="v.mp4"), Ctx())["notes"]
    assert notes == {"r00": "fast", "r01": "ERR too slow", "r02": "ERR frames 2 of 3"}
