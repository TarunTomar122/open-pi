# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pillow>=10"]
# ///
"""Table photos for the practice runs, so none of them shows the test scene.

The four test tasks draw the robot and the objects over one photo of a real table
(real_inpainting/bridge_real_eval_1.png). The simulator's only other table photo,
bridge_real_eval_2.png, is almost the same picture. So the practice runs get their own: photos of
real surfaces (Poly Haven, CC0) laid on a table top, a wall behind it and a floor below it, seen
through the simulator's own camera (3rd_view_camera of the WidowX: position, direction and lens from
ManiSkill2_real2sim's widowx/defaults.py). The table plane is the plane the objects rest on, so they
sit on the surface at the right size and angle.

  uv run tools/sim_practice/backgrounds.py            # writes backgrounds/bg-00.jpg ... and a contact sheet
  uv run tools/sim_practice/backgrounds.py --cache D  # keep the downloaded photos in D
"""
from __future__ import annotations

import argparse
import io
import json
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "backgrounds"
W, H, F, CX, CY = 640, 480, 623.588, 319.501, 239.545
CAM = np.array([0.0, -0.16, 0.36])            # in the robot base frame; the table top is z = 0
LOOK = np.array([1.0, 0.553, -1.085])
FLOOR_Z = -0.75

# (table, metres one photo covers), wall, floor, far edge x, left edge y, near edge x, wall gap, light
# None of the tables is a reddish wood like the test table, and no wall is its grey-blue felt.
SCENES = [
    ("plywood", 0.9, "white_plaster_02", "laminate_floor_02", 0.62, 0.46, 0.12, 0.00, 1.05),
    ("wood_table_worn", 0.8, "red_brick_03", "concrete_floor_02", 0.56, 0.42, 0.10, 0.02, 0.95),
    ("marble_01", 0.8, "beige_wall_001", "dark_wood", 0.66, 0.50, 0.14, 0.00, 1.00),
    ("flamed_black_veneer", 0.9, "white_plaster_02", "marble_01", 0.58, 0.44, 0.08, 0.05, 1.05),
    ("rough_linen", 0.7, "beige_wall_001", "wood_table_worn", 0.60, 0.48, 0.12, 0.00, 0.95),
    ("denim_fabric", 0.6, "painted_plaster_wall", "laminate_floor_02", 0.54, 0.40, 0.10, 0.04, 1.10),
    ("oak_veneer_01", 0.9, "red_brick_03", "concrete_floor_02", 0.64, 0.46, 0.12, 0.00, 1.00),
    ("concrete_floor_02", 0.9, "plywood", "dark_wood", 0.60, 0.50, 0.14, 0.00, 1.10),
    ("blue_painted_planks", 0.9, "white_plaster_02", "wood_table_worn", 0.57, 0.43, 0.09, 0.03, 1.10),
    ("grey_oak_veneer_01", 0.9, "beige_wall_001", "marble_01", 0.63, 0.47, 0.12, 0.00, 1.00),
    ("green_rough_planks", 0.9, "painted_plaster_wall", "concrete_floor_02", 0.59, 0.45, 0.11, 0.02, 1.05),
    ("wood_table", 1.0, "plywood", "laminate_floor_02", 0.61, 0.49, 0.13, 0.00, 0.95),
    ("laminate_floor_02", 1.0, "red_brick_03", "dark_wood", 0.65, 0.41, 0.10, 0.00, 1.00),
    ("concrete_wall_008", 1.2, "beige_wall_001", "wood_table_worn", 0.55, 0.47, 0.12, 0.04, 1.00),
    ("ash_veneer", 0.9, "red_brick_03", "marble_01", 0.62, 0.44, 0.08, 0.00, 0.90),
    ("fabric_pattern_05", 0.6, "white_plaster_02", "dark_wood", 0.58, 0.50, 0.14, 0.02, 1.00),
]


def photo(name: str, cache: Path) -> np.ndarray:
    p = cache / f"{name}.jpg"
    if not p.exists():
        hdr = {"User-Agent": "Mozilla/5.0 (texture fetch)"}
        get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers=hdr), timeout=60).read()
        files = json.loads(get(f"https://api.polyhaven.com/files/{name}"))
        maps = next(files[k] for k in ("Diffuse", "diffuse", "col_01", "Color", "coll1", "col1") if k in files)
        p.write_bytes(get(maps["1k"]["jpg"]["url"]))
    return np.asarray(Image.open(io.BytesIO(p.read_bytes())).convert("RGB"), np.float32) / 255


def sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray, size: float) -> np.ndarray:
    """The photo tiled over a plane, `size` metres per tile, mirrored at the seams; bilinear."""
    h, w = tex.shape[:2]
    m = lambda t: 1 - np.abs((t / size) % 2 - 1)
    x, y = m(u) * (w - 1), m(v) * (h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    a, b = (x - x0)[..., None], (y - y0)[..., None]
    return (tex[y0, x0] * (1 - a) + tex[y0, x1] * a) * (1 - b) + (tex[y1, x0] * (1 - a) + tex[y1, x1] * a) * b


def render(scene, cache: Path, k: int) -> Image.Image:
    table, size, wall, floor, far, left, near, gap, light = scene
    ss = 3                                         # samples per pixel along each axis
    px = (np.arange(W * ss) + 0.5) / ss
    py = (np.arange(H * ss) + 0.5) / ss
    f = LOOK / np.linalg.norm(LOOK)
    lft = np.cross([0, 0, 1.0], f)
    lft /= np.linalg.norm(lft)
    up = np.cross(f, lft)
    X, Y = np.meshgrid(-(px - CX) / F, -(py - CY) / F)
    d = f + X[..., None] * lft + Y[..., None] * up       # each pixel's ray
    img = np.zeros((H * ss, W * ss, 3), np.float32)
    # the floor, then the wall, then the table top and its front edge, each over the last
    fl = d[..., 2] < -1e-6
    t = np.where(fl, (FLOOR_Z - CAM[2]) / np.where(fl, d[..., 2], -1), 0)
    P = CAM + t[..., None] * d
    img[fl] = 0.55 * sample(photo(floor, cache), P[..., 0], P[..., 1], 1.6)[fl]
    wx = far + gap
    t = (wx - CAM[0]) / np.where(np.abs(d[..., 0]) > 1e-6, d[..., 0], 1e-6)
    P = CAM + t[..., None] * d
    on = (t > 0) & (P[..., 2] > FLOOR_Z)
    shade = np.clip(0.80 + 0.35 * P[..., 2], 0.45, 1.0)[..., None]
    img[on] = (shade * sample(photo(wall, cache), P[..., 1], -P[..., 2], 1.2))[on]
    tex = photo(table, cache)
    for z, dim in ((-0.03, 0.55), (0.0, 1.0)):           # the 3 cm thick edge shows as a darker rim
        t = (z - CAM[2]) / np.where(fl, d[..., 2], -1)
        P = CAM + t[..., None] * d
        top = fl & (P[..., 0] < far) & (P[..., 0] > near - 0.35) & (P[..., 1] < left) & (P[..., 1] > -0.62)
        fall = 1.0 - 0.18 * np.clip(np.hypot(P[..., 0] - 0.35, P[..., 1] - 0.1) / 0.5, 0, 1)
        img[top] = (dim * fall[..., None] * sample(tex, P[..., 1] + 0.13 * k, P[..., 0] + 0.07 * k, size))[top]
    img = img.reshape(H, ss, W, ss, 3).mean((1, 3)) * light
    rng = np.random.default_rng(k)
    img = img * (1 + 0.015 * rng.standard_normal(3)) + 0.006 * rng.standard_normal(img.shape)   # white balance, grain
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default=None)
    ap.add_argument("--sheet", default=None, help="also write a contact sheet here")
    a = ap.parse_args()
    cache = Path(a.cache or tempfile.mkdtemp(prefix="textures-"))
    cache.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    ims = []
    for k, sc in enumerate(SCENES):
        im = render(sc, cache, k)
        im.save(OUT / f"bg-{k:02d}.jpg", quality=92)
        ims.append(im.resize((320, 240)))
    print(f"{len(ims)} backgrounds, {sum(p.stat().st_size for p in OUT.glob('*.jpg')) / 1e6:.1f} MB in {OUT}")
    if a.sheet:
        s = Image.new("RGB", (4 * 320, 240 * ((len(ims) + 3) // 4)))
        for i, im in enumerate(ims):
            s.paste(im, (320 * (i % 4), 240 * (i // 4)))
        s.save(a.sheet)


if __name__ == "__main__":
    main()
