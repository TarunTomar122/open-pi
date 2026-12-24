# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["requests", "pillow==13.0.0"]
# ///
"""Does each community SO-100/101 set's text fit its video? The check that Ivy made on so100_v1 and _v2
(docs/pilots/2026-12-24-ivy-labels.md), here with Qwen 3.5 397B (vision) behind an OpenAI-compatible endpoint.

It asks Ivy's question (with a warning not to be strict about colours, names and unseen details: without it the
model called a third of the sets that Ivy had passed loose) about up to 5 episodes of a set, 8 frames each, and gives a set the verdict that more
than half of its episodes agree on (set_verdict, Ivy's rule), unless we changed it by eye (HAND). so100_sets.py turns verdicts into what the
loader does.

  uv run stages/06-v2-data/so100_audit.py ask --frames <folder> --out <answers.jsonl>       (resumable)
  uv run stages/06-v2-data/so100_audit.py sets --answers <answers.jsonl> --out <sets.json>  (for so100_sets.py --labels)
  uv run stages/06-v2-data/so100_audit.py sheet --frames <folder> --answers <answers.jsonl> --n 20 --out <jpg>

<folder> comes from so100_modal.py::audit: picks.jsonl (source, set, episode, text, label_source, episodes in the
set) and one tar per part with <source>-<episode>-<k>.jpg. The endpoint and key are read from
~/.config/open-pi/elm_base_url and elm_key (or $OPI_LLM_BASE_URL, $OPI_LLM_KEY) and never printed.
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import os
import random
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "Qwen/Qwen3.5-397B-A17B-FP8"
CFG = Path("~/.config/open-pi").expanduser()
FITS = ("yes", "partly", "no", "unclear")
# Verdicts changed after looking at the frames (24 December 2026). All 31 sets the model called wrong were looked at:
# 16 are. The others, and three found on the way:
HAND = {
    # the text is right: the board's squares are where it says, and the stacked dish is lifted and set down
    **{f"kyomangold/so100_ttt_{x}": "label_ok" for x in ("A1_v2", "A2_v2", "B1", "A3", "A3_v2")},
    **{f"lt-s/rsj2025_train_lift_the_stacked_{x}": "label_ok" for x in (
        "blue_dish_and_set_it_down_on_the_table", "red_dish_and_set_it_down_on_the_table",
        "red_dish_and_set_it_down_on_the_table_flip")},
    # true but vague: which block, which object
    "LeRobot-worldwide-hackathon/160-LegoBot-lego_pixelart_stage_1_v1": "label_loose",
    "LeRobot-worldwide-hackathon/160-LegoBot-lego_pixelart_stage_1_v2": "label_loose",
    "LeRobot-worldwide-hackathon/lego_pixelart_stage_1_v3": "label_loose",
    "sincostangerines/stack_cubes_30": "label_loose", "sincostangerines/stack_cubes_p1": "label_loose",
    "yangfengzzz/pick_usb_to_bin": "label_loose",
    # left and right (and top and bottom) as the robot sees them; the camera faces the robot
    "charleyong/so100_tic_tac_toe_autoend": "label_loose", "danaaubakirova/svla_so100_task5_v3_clean": "label_loose",
    "lerobot/svla_so100_sorting": "label_loose",
    # the camera packed as the scene view sits on the gripper (so100_cameras.csv missed it): left out as "unclear"
    "mtitg/so100_set_screw": "unclear", "tenkau/SO101-Stack3Blocks": "unclear", "EGLima/pen_task_v3": "unclear",
}
QUESTION = """Images in time order from one short episode of a small SO-100 / SO-101 robot arm, recorded by a hobbyist with LeRobot. The dataset's stored task text is: "TASK"
Many of these texts are wrong: the recording tool's default was left in, or the text is only a project name. Look at which object the arm moves, from where to where, and compare that with the text.
Reply with JSON only: {"does": "<what the arm really does, one short lower-case imperative such as 'put the red block in the box'>", "why": "<a few words>", "fits": "yes"|"partly"|"no"|"unclear", "completed": "yes"|"no"|"unclear", "confidence": 0-1}
The images are small and few, so colours and object names are hard to tell, and a step can fall between two images. Do not mark a text down for a colour or a name you may have misread, or for a detail you cannot see.
"fits": yes = someone who watched this episode could have written the text for it (small wording or colour differences are fine); partly = right kind of task but a wrong object or place, or the text is too vague to follow; no = a different task or not a task at all; unclear = the images do not show it."""


def set_verdict(fits: list[str]) -> str:
    """Ivy's rule: more than half of the checked episodes agree."""
    n, c = len(fits), collections.Counter(fits)
    if 2 * c["yes"] > n:
        return "label_ok"
    if 2 * c["no"] > n:
        return "label_wrong"
    return "label_loose" if 2 * (c["no"] + c["partly"]) > n else "unclear"


def parse(text: str) -> dict:
    a, z = (text or "").find("{"), (text or "").rfind("}")
    r = json.loads(text[a:z + 1])
    r["fits"] = str(r["fits"]).strip().lower()
    if r["fits"] not in FITS:
        raise ValueError(f"fits={r['fits']!r}")
    return r


def frames_of(folder: Path) -> dict[tuple[str, int], list[bytes]]:
    by: dict = collections.defaultdict(dict)
    for p in sorted(folder.rglob("*.tar")):
        with tarfile.open(p) as t:
            for m in t:
                s, e, k = m.name[:-4].split("-")
                by[s, int(e)][int(k)] = t.extractfile(m).read()
    return {k: [v[i] for i in sorted(v)] for k, v in by.items()}


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()] if Path(p).exists() else []


def enlarge(b: bytes, size: int = 512) -> str:
    """A frame at twice its size, base64: the model reads 32 x 32 pixels per token, so a 256 x 256 frame gives it
    only 8 x 8 tokens, too few for small objects."""
    from PIL import Image
    o = io.BytesIO()
    Image.open(io.BytesIO(b)).convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(o, "JPEG", quality=90)
    return base64.b64encode(o.getvalue()).decode()


def ask(folder: Path, out: Path, workers: int):
    import requests
    key = (os.environ.get("OPI_LLM_KEY") or (CFG / "elm_key").read_text()).strip()
    base = (os.environ.get("OPI_LLM_BASE_URL") or (CFG / "elm_base_url").read_text()).strip().rstrip("/")
    done = {(r["source"], r["episode"]) for r in read_jsonl(out)}
    picks = [p for p in read_jsonl(folder / "picks.jsonl") if (p["source"], p["episode"]) not in done]
    pics, lock, stop, count = frames_of(folder), threading.Lock(), threading.Event(), collections.Counter()

    def one(p):
        if stop.is_set():
            return
        body = dict(model=MODEL, max_tokens=400, temperature=0.0, chat_template_kwargs={"enable_thinking": False},
                    messages=[dict(role="user", content=[dict(type="text", text=QUESTION.replace("TASK", p["text"]))] + [
                        dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + enlarge(b)))
                        for b in pics[p["source"], p["episode"]]])])
        attempt = 0
        while attempt < 6 and not stop.is_set():
            try:
                r = requests.post(base + "/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}, timeout=300)
                if r.status_code in (401, 402, 403):
                    print(f"stopping: HTTP {r.status_code}", flush=True)
                    stop.set()
                    return
                if r.status_code == 429:               # the endpoint is shared: wait, and do not count it as a failure
                    time.sleep(float(r.headers.get("Retry-After") or 2) + random.random() * 4)
                    continue
                if r.status_code == 200:
                    a = parse(r.json()["choices"][0]["message"]["content"])
                    with lock, open(out, "a") as f:
                        f.write(json.dumps(dict(p, **{k: a.get(k) for k in ("fits", "does", "why", "completed", "confidence")},
                                                model=MODEL)) + "\n")
                        count[a["fits"]] += 1
                        if sum(count.values()) % 200 == 0:
                            print(dict(count), flush=True)
                    return
            except (requests.RequestException, ValueError, KeyError, TypeError):
                pass                                   # never print the error: it can hold the address
            attempt += 1
            time.sleep(5 * attempt)
        count["failed"] += 1
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, picks))
    print(f"{len(picks)} asked: {dict(count)}", flush=True)


def build_sets(rows: list[dict]) -> list[dict]:
    """One row per set, in the form of Ivy's so100_label_check_sets.json."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["source"], r["set"]].append(r)
    out = []
    for (source, s), x in sorted(by.items()):
        fits = [r["fits"] for r in x]
        out.append(dict(set=source, repo=s, episodes_in_set=x[0]["episodes_in_set"], episodes_checked=len(x),
                        verdict=HAND.get(s, set_verdict(fits)), **{f"fits_{k}": fits.count(k) for k in FITS},
                        stored_instructions=" | ".join(sorted({r["text"] for r in x})),
                        all_descriptions=" | ".join(str(r["does"]) for r in x), label_source=x[0]["label_source"], model=x[0]["model"]))
    return out


def sheet(folder: Path, answers: Path, n: int, out: Path, seed: int, only: str, source: str):
    from PIL import Image, ImageDraw
    rows = [r for r in read_jsonl(answers) if (not only or r["fits"] in only.split(",")) and (not source or r["source"] == source)]
    pick = random.Random(seed).sample(rows, min(n, len(rows)))
    pics, t = frames_of(folder), 190
    im = Image.new("RGB", (8 * t, len(pick) * (t + 28)), "white")
    d = ImageDraw.Draw(im)
    for y, r in enumerate(pick):
        d.text((3, y * (t + 28)), f"{y} {r['set']} #{r['episode']}  TEXT: {r['text'][:150]}", fill="black")
        d.text((3, y * (t + 28) + 13), f"   {r['fits'].upper()}  DOES: {str(r['does'])[:110]}  WHY: {str(r['why'])[:90]}", fill="black")
        for x, b in enumerate(pics[r["source"], r["episode"]][:8]):
            im.paste(Image.open(io.BytesIO(b)).convert("RGB").resize((t - 2, t - 2)), (x * t, y * (t + 28) + 27))
    im.save(out, quality=85)
    print(f"{len(pick)} episodes: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["ask", "sets", "sheet"])
    ap.add_argument("--frames", type=Path)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fits", default="", help="sheet: only these answers, e.g. no,partly")
    ap.add_argument("--source", default="", help="sheet and sets: only this source")
    a = ap.parse_args()
    if a.command == "ask":
        ask(a.frames, a.out, a.workers)
    elif a.command == "sets":
        rows = build_sets([r for r in read_jsonl(a.answers) if not a.source or r["source"] == a.source])
        a.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
        print(len(rows), "sets", dict(collections.Counter(r["verdict"] for r in rows)))
    else:
        sheet(a.frames, a.answers, a.n, a.out, a.seed, a.fits, a.source)


if __name__ == "__main__":
    main()
