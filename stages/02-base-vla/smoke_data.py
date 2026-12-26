"""A small fake data root for laptop tests of stage 2 (train.py --smoke, smoke_test.py).

It writes the same files as the stage-0 pipeline, in the same formats, so the real loaders
(stages/00-set-the-table/data/loader.py and imagetext_loader.py) read it unchanged:

  datasets/bridge_jpeg/meta/episode_table.parquet, meta/stats.json, meta/text_siglip2_base.{npy,parquet}
  datasets/bridge_jpeg/data/chunk-000.parquet, frames/chunk-000.tar   Bridge-like episodes
  derived/imagetext/index.parquet, images/smoke.tar                    image-text records
  derived/imagetext/records/d7/shard-00{0,1}.parquet, images/d7.tar    two extra Bridge grounding
                                                                       shards (the first repeats two
                                                                       ids of the index)
  datasets/bridge_latents/index.parquet, shards/shard-000.npy          a stage-3 latent cache of 16
                                                                       of the training episodes and 2
                                                                       of the validation episodes

The pictures are drawn, not real: a grey table with one coloured square. The image-text answers
are true for the picture (the square's colour, its box on the 0-1000 grid, a caption), so a model
that reads the image can learn them, and a shuffled image makes them wrong. The robot actions move
towards the square, so they depend on the image too. The made-up latents (16 x 32 x 32 per frame)
hold the episode's picture, pooled, and a blob where the arm is, which moves from frame to frame,
at a scale of about 0.4 like the real Wan latents. Nothing here is downloaded.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

COLOURS = {"red": (200, 40, 40), "green": (40, 160, 60), "blue": (40, 70, 200), "yellow": (220, 200, 40)}
OBJECTS = ["block", "cup", "sponge"]
INSTRUCTIONS = ["put the {c} {o} on the plate", "move the {c} {o} to the left", "pick up the {c} {o}"]
VERSION = 6
LATENT_EPISODES = dict(train=16, val=2)


def _picture(rng):
    colour = list(COLOURS)[rng.integers(len(COLOURS))]
    obj = OBJECTS[rng.integers(len(OBJECTS))]
    side = int(rng.integers(40, 90))
    x1, y1 = int(rng.integers(10, 246 - side)), int(rng.integers(10, 246 - side))
    im = Image.new("RGB", (256, 256), (150, 145, 140))
    d = ImageDraw.Draw(im)
    d.rectangle([x1, y1, x1 + side, y1 + side], fill=COLOURS[colour])
    noise = rng.integers(-12, 13, (256, 256, 3))
    arr = np.clip(np.asarray(im, np.int16) + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    box = [round(1000 * v / 256) for v in (x1, y1, x1 + side, y1 + side)]
    return buf.getvalue(), colour, obj, box, ((x1 + side / 2) / 256, (y1 + side / 2) / 256)


def make_root(root, n_train_eps=24, n_val_eps=4, ep_len=16, n_records=160, n_heldout=24, seed=0) -> Path:
    """Write the fake root (once; a later call with the same root reuses it)."""
    root = Path(root)
    stamp = root / "smoke.json"
    want = dict(version=VERSION, n_train_eps=n_train_eps, n_val_eps=n_val_eps, ep_len=ep_len, n_records=n_records,
                n_heldout=n_heldout, seed=seed)
    if stamp.exists() and json.loads(stamp.read_text()) == want:
        return root
    rng = np.random.default_rng(seed)
    store = root / "datasets" / "bridge_jpeg"
    for d in ("meta", "data", "frames"):
        (store / d).mkdir(parents=True, exist_ok=True)

    # ---- Bridge-like episodes: one picture per episode, the arm moves towards the square
    eps, rows, blob = [], [], bytearray()
    n_eps = n_train_eps + n_val_eps
    cached = set(range(LATENT_EPISODES["train"])) | set(range(n_train_eps, n_train_eps + LATENT_EPISODES["val"]))
    lat_rows, lat_index = [], []
    mix = np.random.default_rng(seed + 1).normal(0, 0.3, (16, 4))       # picture colours and arm blob -> 16 channels
    yy, xx = np.mgrid[0:32, 0:32] + 0.5
    for e in range(n_eps):
        jpeg, colour, obj, _, (cx, cy) = _picture(rng)
        pooled = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB").resize((32, 32)), np.float32) / 127.5 - 1
        instr = INSTRUCTIONS[rng.integers(len(INSTRUCTIONS))].format(c=colour, o=obj)
        eps.append(dict(episode_index=e, split="train" if e < n_train_eps else "val", src="bridge_teleop",
                        has_instruction=True, instruction=instr, length=ep_len))
        pos = rng.uniform(-0.1, 0.1, 3)
        goal = np.array([cx - 0.5, cy - 0.5, 0.0]) * 0.2
        for j in range(ep_len):
            step = (goal - pos) * 0.25 + rng.normal(0, 0.002, 3)
            grip = 1.0 if j < ep_len // 2 else 0.0
            action = np.r_[step, rng.normal(0, 0.01, 3), grip].astype(np.float32)
            state = np.r_[pos, np.zeros(3), 0.0, grip].astype(np.float32)   # index 6 is the padding number
            rows.append(dict(episode_index=e, frame_index=j, state=state, action=action, offset=len(blob), size=len(jpeg)))
            blob += jpeg
            if e in cached:
                ax, ay = np.clip((pos[:2] + 0.12) / 0.24 * 32, 0, 32)
                arm = np.exp(-((xx - ax) ** 2 + (yy - ay) ** 2) / 8.0)
                feats = np.concatenate([pooled.transpose(2, 0, 1), 2 * arm[None]], 0)      # [4, 32, 32]
                lat_rows.append(np.einsum("ck,khw->chw", mix, feats).astype(np.float16))
                lat_index.append((e, j, "train" if e < n_train_eps else "val"))
            pos = pos + step
    (store / "frames" / "chunk-000.tar").write_bytes(bytes(blob))
    lat = root / "datasets" / "bridge_latents"
    (lat / "shards").mkdir(parents=True, exist_ok=True)
    np.save(lat / "shards" / "shard-000.npy", np.stack(lat_rows))
    pq.write_table(pa.table({"episode_index": pa.array([r[0] for r in lat_index], pa.int64()),
                             "frame_index": pa.array([r[1] for r in lat_index], pa.int64()),
                             "split": [r[2] for r in lat_index],
                             "shard": pa.array(np.zeros(len(lat_index), np.int32)),
                             "row": pa.array(np.arange(len(lat_index), dtype=np.int64))}), lat / "index.parquet")
    pq.write_table(pa.table({k: [r[k] for r in eps] for k in eps[0]}), store / "meta" / "episode_table.parquet")
    # The instruction text embeddings of stage 0, P7 (768 random numbers per instruction, from their own
    # generator so the rest of the root is unchanged). The first training instruction is left out on
    # purpose, so its frames exercise the ViT head's null vector.
    left_out = sorted({r["instruction"] for r in eps if r["split"] == "train"})[0]
    texts = sorted({r["instruction"] for r in eps} - {left_out})
    np.save(store / "meta" / "text_siglip2_base.npy",
            np.random.default_rng(seed + 7).normal(0, 1, (len(texts), 768)).astype(np.float32))
    pq.write_table(pa.table({"row": pa.array(range(len(texts)), pa.int32()), "instruction": texts}),
                   store / "meta" / "text_siglip2_base.parquet")
    st = np.stack([r["state"] for r in rows])
    ac = np.stack([r["action"] for r in rows])
    pq.write_table(pa.table({
        "episode_index": pa.array([r["episode_index"] for r in rows], pa.int64()),
        "frame_index": pa.array([r["frame_index"] for r in rows], pa.int64()),
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(st.ravel(), pa.float32()), 8),
        "action": pa.FixedSizeListArray.from_arrays(pa.array(ac.ravel(), pa.float32()), 7),
        "jpeg_offset": pa.array([r["offset"] for r in rows], pa.int64()),
        "jpeg_size": pa.array([r["size"] for r in rows], pa.int64()),
    }), store / "data" / "chunk-000.parquet")
    train_rows = np.array([r["episode_index"] < n_train_eps for r in rows])
    q = lambda a, p: np.percentile(a[train_rows], p, axis=0).tolist()
    stats = dict(action=dict(p01=q(ac, 1), p99=q(ac, 99), mean=ac[train_rows].mean(0).tolist()),
                 state=dict(p01=q(st, 1), p99=q(st, 99), mean=st[train_rows].mean(0).tolist()))
    for part in stats.values():   # a dimension with no spread would divide by zero
        part["p99"] = [hi if hi > lo else lo + 1e-3 for lo, hi in zip(part["p01"], part["p99"])]
    (store / "meta" / "stats.json").write_text(json.dumps(stats))

    # ---- Image-text records in the six groups, plus held-out VQAv2 and Bridge box questions
    it = root / "derived" / "imagetext"
    (it / "images").mkdir(parents=True, exist_ok=True)
    kinds = [("A", "bridge", "box"), ("B", "vg", "point"), ("C", "sat", "spatial"), ("D", "vqav2", "vqa"),
             ("E", "localized_narratives", "caption"), ("F", "robopoint", "point")]
    recs, blob = [], bytearray()

    def turns_for(task, colour, obj, box, centre):
        if task == "box":
            return [dict(q=f"Where is the {colour} {obj}? Answer with a box.", a=f"[{box[0]}, {box[1]}, {box[2]}, {box[3]}]")]
        if task == "point":
            return [dict(q=f"Point to the {colour} {obj}.", a=f"({round(1000 * centre[0])}, {round(1000 * centre[1])})")]
        if task == "spatial":
            side = "left" if centre[0] < 0.5 else "right"
            return [dict(q=f"Is the {obj} on the left or the right?\nOptions: left, right.\nAnswer with one of the options.", a=side)]
        if task == "vqa":
            return [dict(q=f"What colour is the {obj}?", a=colour), dict(q="Is there a plate?", a="no")]
        return [dict(q="Describe the image.", a=f"A {colour} {obj} sits on a grey table, in the {'top' if centre[1] < 0.5 else 'bottom'} half of the picture.")]

    for i in range(n_records + n_heldout):
        heldout = i >= n_records
        group, source, task = kinds[i % len(kinds)] if not heldout else (kinds[3] if i % 2 else kinds[0])
        if group == "C":       # the spatial group holds three sources, as the real one does
            source = ("sat", "vsr", "clevr")[(i // len(kinds)) % 3]
        jpeg, colour, obj, box, centre = _picture(rng)
        recs.append(dict(id=f"smoke-{i}", source=source, group=group, task=task, split="heldout" if heldout else "train",
                         licence="none (made up)", turns=turns_for(task, colour, obj, box, centre),
                         image_tar="derived/imagetext/images/smoke.tar", image_offset=len(blob), image_size=len(jpeg)))
        blob += jpeg
    (it / "images" / "smoke.tar").write_bytes(bytes(blob))
    turn_type = pa.list_(pa.struct([("q", pa.string()), ("a", pa.string())]))
    cols = {k: [r[k] for r in recs] for k in recs[0]}
    pq.write_table(pa.table({**{k: v for k, v in cols.items() if k != "turns"},
                             "turns": pa.array(cols["turns"], turn_type)}), it / "index.parquet")
    # ---- Two extra D7 shards (Bridge grounding, group A) in the same record format
    d7, blob7 = it / "records" / "d7", bytearray()
    d7.mkdir(parents=True, exist_ok=True)
    for k in range(2):
        rows = []
        for j in range(20):
            jpeg, colour, obj, box, centre = _picture(rng)
            rid = f"smoke-{5 * j}" if k == 0 and j < 2 else f"d7-{k}-{j}"     # smoke-0 and smoke-5 are index ids
            rows.append(dict(id=rid, source="bridge", group="A", task="box", split="train", licence="none (made up)",
                             turns=turns_for("box", colour, obj, box, centre), image_tar="derived/imagetext/images/d7.tar",
                             image_offset=len(blob7), image_size=len(jpeg)))
            blob7 += jpeg
        c = {key: [r[key] for r in rows] for key in rows[0]}
        pq.write_table(pa.table({**{key: v for key, v in c.items() if key != "turns"},
                                 "turns": pa.array(c["turns"], turn_type)}), d7 / f"shard-{k:03d}.parquet")
    (it / "images" / "d7.tar").write_bytes(bytes(blob7))
    stamp.write_text(json.dumps(want))
    return root


V2_VERSION = 3       # 3 (24 Dec): the ViT head's instruction embeddings; 2: DROID's wrist sidecar
V2_DATA = Path(__file__).resolve().parents[1] / "06-v2-data"     # the v2 loader (v2_frames.py) and its test stores


def make_v2_root(root) -> Path:
    """Small packed v2 stores (pack_v2.py's layout) under root/datasets/v2, for run-v2 smoke runs with
    --v2-data v2_frames:source (with stages/06-v2-data on PYTHONPATH): DROID (15 Hz, a 5 Hz grid), Fractal
    (3 Hz) and one SO-100 set (30 Hz, a 5 Hz grid), 4 training and 1 validation episode each, 30 rows of
    distinct 256 x 256 frames, two instructions per source, with their statistics and instruction embeddings. DROID also has a wrist
    sidecar (wrist/, V2.md section 5e): a view on every row but every seventh, none on its third training
    episode. Written once per root, with the stage-06 tests' store writer."""
    import sys
    root = Path(root)
    out = root / "datasets" / "v2"
    stamp = out / "smoke_v2.json"
    if stamp.exists() and json.loads(stamp.read_text()) == dict(version=V2_VERSION):
        return root
    sys.path.insert(0, str(V2_DATA))
    import test_v2_fixes as TF
    big = lambda n, seed: [TF.jpeg(40 + (seed * 37 + r * 11) % 170, 25, seed * 100 + r, size=256) for r in range(n)]
    texts = ["Pick up the red block.", "Put the cup on the plate."]
    TF.make_store(out, "droid", [TF.eef_episode(30, frames=big(30, k), text=texts[k % 2], split="val" if k == 4 else "train")
                                 for k in range(5)])
    wrist = {(k, r): (None if k == 2 or r % 7 == 3 else TF.jpeg(200 - (k * 29 + r * 5) % 150, 40, 9000 + k * 100 + r, size=256))
             for k in range(5) for r in range(30)}
    TF.make_wrist(out / "droid", wrist, order_seed=1)
    TF.make_store(out, "fractal", [TF.eef_episode(30, robot="google_robot", fps=3.0, step=1, frames=big(30, 10 + k),
                                                  text=texts[k % 2], split="val" if k == 4 else "train") for k in range(5)])
    TF.make_store(out, "so100_v1", [TF.episode(30, set_name="smoke/one", frames=big(30, 20 + k), text=texts[k % 2],
                                               split="val" if k == 4 else "train") for k in range(5)])
    stamp.write_text(json.dumps(dict(version=V2_VERSION)))
    return root


def make_two_arm_root(root) -> Path:
    """A smoke root (make_root, make_v2_root) with two more v2 stores, of two-arm robots (14 numbers): yam_abc with a wrist
    pair, wrist_left/ and wrist_right/ (its first training episode's right camera dead, its second without any wrist
    view), and fineart with the old stitched wrist/ alone (its first episode's left half dead), which the loader
    cuts in two and train.py takes only with --allow-stitched-wrists. A root of its own, so
    the other smoke runs keep their mix."""
    import sys
    root = make_v2_root(make_root(root))
    out = root / "datasets" / "v2"
    stamp = out / "smoke_two_arms.json"
    if stamp.exists():
        return root
    sys.path.insert(0, str(V2_DATA))
    import test_v2_fixes as TF
    import test_yam as TY
    n = 30
    pic = lambda seed: TF.jpeg(60 + (seed * 53) % 140, 40, seed, size=256)
    eps = lambda first, robot: [TY.yam_episode(*TY.walk(n, first + k), frames=[pic(1000 * (first + k) + r) for r in range(n)], robot=robot,
                                               text=("Fold the towel.", "Put the cup on the plate.")[k % 2],     # two, as in make_v2_root
                                               split="val" if k >= 4 else "train") for k in range(6)]
    TF.make_store(out, "yam_abc", eps(30, "yam_bimanual"))
    for s, side in enumerate(("left", "right")):
        TF.make_wrist(out / "yam_abc", {(k, r): None if k == 1 else pic(50_000 + 5000 * s + 100 * k + r) for k in range(6) for r in range(n)},
                      std={(0, r): 1.0 for r in range(n)} if side == "right" else None, folder=f"wrist_{side}")
    TF.make_store(out, "fineart", eps(40, "aloha_bimanual"))

    def half_dead(blob):
        im = Image.open(io.BytesIO(blob)).convert("RGB")
        im.paste((2, 2, 2), (0, 0, 128, 256))
        b = io.BytesIO()
        im.save(b, "JPEG", quality=95, subsampling=0)
        return b.getvalue()
    TF.make_wrist(out / "fineart", {(k, r): (half_dead if k == 0 else bytes)(pic(70_000 + 100 * k + r)) for k in range(6) for r in range(n)})
    stamp.write_text("{}")
    return root


if __name__ == "__main__":
    import sys
    print(make_root(sys.argv[1] if len(sys.argv) > 1 else "outputs/smoke/data"))
