# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Contact sheets for checking SOAR's labels by eye: one row per episode, frames from start to end, then the
gripper opening over time. The outcome is not on the sheet, so the check is blind; --key writes it to a file.

  soar_sheet.py --zip soar.zip --index <folder of index.parquet> --out <folder> --ids 3,17,... [--per 8]
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

SIDE = 190


def frames_of(data: bytes) -> list[np.ndarray]:
    with av.open(io.BytesIO(data)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def row_image(imgs, grip, title, n):
    at = np.unique(np.r_[np.linspace(0, len(imgs) - 1, n).round().astype(int)])
    im = Image.new("RGB", (SIDE * (n + 1), SIDE + 18), "white")
    d = ImageDraw.Draw(im)
    d.text((4, 3), title, fill="black")
    for k, i in enumerate(at):
        im.paste(Image.fromarray(imgs[i]).resize((SIDE - 2, SIDE - 2)), (k * SIDE, 18))
    g = np.clip(grip, 0, 1.1)
    x0 = n * SIDE + 6
    pts = [(x0 + i * (SIDE - 12) / max(1, len(g) - 1), 18 + (SIDE - 10) * (1 - v / 1.1)) for i, v in enumerate(g)]
    d.line(pts, fill="black", width=2)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--per", type=int, default=8)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--key", help="also write the outcomes to this file")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",")]
    rows = pq.read_table(Path(a.index) / "index.parquet").to_pylist()
    m = np.load(Path(a.index) / "motion.npz")
    S, st = m["state"], m["start"]
    z = zipfile.ZipFile(a.zip)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(ids), a.per):
        ims = [row_image(frames_of(z.read(rows[i]["video"])), S[st[i]:st[i + 1], 6],
                         f"#{i}   {rows[i]['instruction']}   ({rows[i]['steps']} steps)", a.frames) for i in ids[k:k + a.per]]
        sheet = Image.new("RGB", (ims[0].width, sum(i.height for i in ims)), "white")
        y = 0
        for i in ims:
            sheet.paste(i, (0, y))
            y += i.height
        sheet.save(out / f"sheet-{k // a.per:02d}.jpg", quality=88)
    if a.key:
        json.dump({i: dict(success=rows[i]["folder_success"], folder=rows[i]["folder"]) for i in ids}, open(a.key, "w"), indent=0)


if __name__ == "__main__":
    main()
