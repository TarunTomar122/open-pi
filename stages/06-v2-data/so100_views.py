"""Do the pictures of an SO-100/101 set agree with its camera names? And a contact sheet to look at many sets at once.

Camera names lie ("wrist" is a scene camera on some sets, and on others the two are swapped), and nobody can look at a thousand sets. The share of still
pixels tells: while the arm moves, a camera on the gripper sees everything move, and one that stands in the room sees a still room around a moving arm.
`still_share` measures it on the packed 5 Hz pictures of one camera, `verdict` compares the two cameras of a set. A set whose names and pictures do not
agree is left out (so100_v4_pack.py).

Measured on 1 January 2027 on 66 real sets, three episodes each: the median is 0.82 on the scene views and 0.26 on the wrist views (AUC 0.984); 65 sets
pass, and with the names exchanged all 65 are found. (so100_wrist.csv's older numbers, made another way, are 0.93 and 0.12 with an AUC of 0.957.)"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

LAG = 2                      # rows between the two pictures of a pair: 0.4 s
MOVED = 4.0                  # a pair counts only if some joint moved this far between them (degrees or percent)
CELLS = 32                   # pictures are averaged into 32 x 32 cells first, so that noise and compression are not motion
STILL = 3.0                  # a cell is still when its grey value changed by less than this, of 255
PAIRS = 60                   # pairs used per set, evenly spaced over the moving ones
MIN_PAIRS = 8
MARGIN, SCENE_LEAST = 0.10, 0.4
BOTH_STILL = 0.7                # a scene view this still is no gripper camera, whatever the other one is


def cells(image) -> np.ndarray:
    """A picture [H, W, 3] uint8 as [CELLS, CELLS] mean grey values."""
    g = np.asarray(image, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    h, w = (n // CELLS for n in g.shape)
    return g[:h * CELLS, :w * CELLS].reshape(CELLS, h, CELLS, w).mean((1, 3))


def moving_pairs(state, episode, most: int = PAIRS) -> np.ndarray:
    """Rows r [k] whose arm is somewhere else LAG rows later in the same episode: state [n, >= 5], episode [n]."""
    S, e = np.asarray(state, np.float64)[:, :5], np.asarray(episode)
    if len(S) <= LAG:
        return np.zeros(0, int)
    r = np.flatnonzero((e[LAG:] == e[:-LAG]) & (np.abs(S[LAG:] - S[:-LAG]).max(1) >= MOVED))
    return r[np.linspace(0, len(r) - 1, most).round().astype(int)] if len(r) > most else r


def still_share(read, rows) -> float | None:
    """The mean share of still cells over the pairs (r, r + LAG). read(row) -> picture, or None where the camera has none."""
    got = []
    for r in rows:
        a, b = read(int(r)), read(int(r) + LAG)
        if a is not None and b is not None:
            d = cells(a) - cells(b)
            got.append(float((np.abs(d - np.median(d)) < STILL).mean()))        # the median: a change of exposure is no motion
    return float(np.mean(got)) if len(got) >= MIN_PAIRS else None


def verdict(scene: float | None, wrist: float | None) -> str:
    """"ok", or why the cameras' names and pictures disagree: scene, wrist are still_share of the camera used as each."""
    if scene is None or wrist is None:
        return "cameras not checked: too few pictures with a moving arm"
    if wrist - scene >= MARGIN:
        said = "no gripper camera: both views stand still" if scene >= BOTH_STILL else "cameras swapped: the wrist view stands still, the scene view moves"
        return f"{said} (still share {scene:.2f} on the scene view, {wrist:.2f} on the wrist view)"
    if scene - wrist < MARGIN:
        return f"cameras alike: still share {scene:.2f} on the scene view, {wrist:.2f} on the wrist view"
    if wrist >= BOTH_STILL:                                                        # two room cameras, the closer one named "wrist"
        return f"no gripper camera: the wrist view stands still (still share {wrist:.2f}; {scene:.2f} on the scene view)"
    if scene < SCENE_LEAST:
        return f"scene camera moves: still share {scene:.2f}"
    return "ok"


# ---------- contact sheet ----------
CELL = 160


def _jpeg(im) -> bytes:
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return b.getvalue()


def thumbnail(scene, wrist) -> bytes:
    """One picture of each camera side by side, as a small JPEG; None: a grey field."""
    from PIL import Image
    W = Image.new("RGB", (2 * CELL, CELL), (128, 128, 128))
    for k, im in enumerate((scene, wrist)):
        if im is not None:
            W.paste(Image.fromarray(np.asarray(im)).resize((CELL, CELL)), (k * CELL, 0))
    return _jpeg(W)


def contact_sheet(items, out: Path, columns: int = 4) -> int:
    """items: [(thumbnail's JPEG bytes, lines of text, whether the set was packed)]; written as one JPEG, scene camera on the left and wrist camera on the
    right of every pair, a set that was left out with a red bar above its text. Returns how many sets it shows."""
    from PIL import Image, ImageDraw
    items = list(items)
    if not items:
        raise SystemExit("no set to show yet")
    w, line, pad = 2 * CELL, 12, 6
    h = CELL + 5 * line + 2 * pad
    W = Image.new("RGB", (columns * (w + pad) + pad, -(-len(items) // columns) * (h + pad) + pad), "white")
    d = ImageDraw.Draw(W)
    for k, (jpeg, lines, packed) in enumerate(items):
        x, y = pad + (k % columns) * (w + pad), pad + (k // columns) * (h + pad)
        W.paste(Image.open(io.BytesIO(jpeg)).convert("RGB"), (x, y))
        d.rectangle([x, y + CELL, x + w - 1, y + CELL + 3], fill=(40, 140, 60) if packed else (200, 30, 30))
        for j, s in enumerate(lines[:5]):
            s = s.encode("latin-1", "replace").decode("latin-1")
            while s and d.textlength(s) > w:
                s = s[:-1]
            d.text((x, y + CELL + pad + j * line), s, fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    W.save(out, "JPEG", quality=88)
    return len(items)
