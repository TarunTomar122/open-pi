# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""P4 check: the checks of docs/data.md, step P4, over the whole JPEG store.

  1. The decoded frame count equals the Parquet length for all 53,192 episodes.
  2. Blank-view test: fewer than 0.1% of frames have a pixel standard deviation below 2.
  3. On 200 random frames the JPEG is within 38 dB PSNR of the decoded video frame. The frames
     are read back through the tar index and compared with a fresh decode of the video, so this
     also tests the index. The per-frame PSNR that P4 stored is summarised over all frames.
  4. The size of chunk 0, times 54, and the real total.
  5. A sheet of 20 random first frames to look at.
Also the image half of the alignment test in docs/data.md, 4.6: for 20 random episodes, a strip
of frames around the step where the gripper is commanded to close, to check by eye that the
gripper closes on those frames.

Run from the repo root:  uv run stages/00-set-the-table/data/p4_check.py
After every check passes and the sheets look right, delete the AV1 videos (11.34 GB) with
  uv run stages/00-set-the-table/data/p4_check.py --delete-videos
"""
import argparse
import json
import random
import shutil

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from common import N_CHUNKS, N_EPISODES, N_FRAMES, Checks, Paths, banner, contact_sheet
from loader import FrameStore

SEED = 0


def video_frame(paths, ep, j):
    with av.open(str(paths.ipec_video(ep))) as c:
        for k, f in enumerate(c.decode(video=0)):
            if k == j:
                return f.to_ndarray(format="rgb24")


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--partial", action="store_true", help="for tests: the store holds only some episodes")
    ap.add_argument("--delete-videos", action="store_true", help="delete raw/ipec/videos if every check passes")
    args = ap.parse_args()
    paths = Paths()
    banner("P4 check", paths)
    checks = Checks("p4_check", paths)
    rng = random.Random(SEED)

    reports = {c: json.load(open(paths.chunk_report(c))) for c in range(N_CHUNKS) if paths.chunk_report(c).exists()}
    tables = []
    for c in sorted(reports):
        t = pq.read_table(paths.chunk_table(c), columns=["episode_index", "frame_index", "action", "pixel_std",
                                                          "jpeg_psnr", "jpeg_offset", "jpeg_size"])
        tables.append(t.append_column("chunk", pa.array(np.full(len(t), c, np.int16))))
    t = pa.concat_tables(tables)
    ep, fr, ch = t["episode_index"].to_numpy(), t["frame_index"].to_numpy(), t["chunk"].to_numpy()
    off, size = t["jpeg_offset"].to_numpy(), t["jpeg_size"].to_numpy()
    std, ps = t["pixel_std"].to_numpy(), t["jpeg_psnr"].to_numpy()
    bad = [b for r in reports.values() for b in r["bad_episodes"]]
    n_eps = len(np.unique(ep))

    # 1. Counts.
    detail = dict(chunks=len(reports), episodes=n_eps, frames=len(ep), bad_episodes=len(bad), first_bad=bad[:5])
    if args.partial:
        checks.check("1. no episode's decoded frame count differs from its Parquet length (partial store)", not bad, detail)
    else:
        checks.check("1. 54 chunks, 53,192 episodes, 1,893,026 frames, and every decoded count equals the Parquet length",
                     len(reports) == N_CHUNKS and n_eps == N_EPISODES and len(ep) == N_FRAMES and not bad, detail)

    # 2. Blank views.
    blank = float(np.mean(std < 2))
    checks.check("2. fewer than 0.1% of frames have pixel standard deviation below 2", blank < 0.001,
                 dict(fraction=round(blank, 6), frames=int((std < 2).sum())))

    # 3. JPEG quality, read back through the tar index.
    store = FrameStore(paths)
    pick = rng.sample(range(len(ep)), min(200, len(ep)))
    have_videos = paths.ipec_video(int(ep[pick[0]])).exists()
    fresh = []
    for i in pick:
        img = store.image(int(ch[i]), int(off[i]), int(size[i]))
        assert img.shape == (256, 256, 3)
        if have_videos:
            fresh.append(psnr(img, video_frame(paths, int(ep[i]), int(fr[i]))))
    if have_videos:
        fresh = np.array(fresh)
        checks.check("3. 200 random frames, read through the tar index: PSNR to the video frame >= 38 dB",
                     fresh.min() >= 38, dict(min=round(fresh.min(), 2), mean=round(fresh.mean(), 2)))
        stored = ps[pick]
        checks.check("the PSNR stored by P4 agrees with the fresh measurement", np.allclose(stored, fresh, atol=0.01))
    else:
        checks.info("3. videos already deleted: only the stored PSNR is used", None)
        checks.check("3. 200 random frames: stored PSNR >= 38 dB", ps[pick].min() >= 38, round(float(ps[pick].min()), 2))
    checks.info("PSNR over all frames", dict(min=round(float(ps.min()), 2), p01=round(float(np.percentile(ps, 1)), 2),
                                            mean=round(float(ps.mean()), 2), below_38=int((ps < 38).sum())))

    # 4. Size.
    total = sum(r["tar_bytes"] for r in reports.values())
    kb = sum(r["jpeg_bytes"] for r in reports.values()) / max(1, len(ep)) / 1000
    if 0 in reports and not args.partial:
        checks.info("4. chunk 0 size x 54", f"{reports[0]['tar_bytes'] * 54 / 1e9:.1f} GB")
    checks.info("store size", dict(tar_gb=round(total / 1e9, 2), kb_per_frame=round(kb, 2),
                                   projected_full_gb=round(kb * 1000 * N_FRAMES * 1.035 / 1e9, 1)))
    checks.info("seconds per chunk (with copy)", sorted(r["seconds_with_copy"] for r in reports.values())[-3:])

    # 5. Sheets to look at.
    firsts = np.flatnonzero(fr == 0)
    sel = sorted(rng.sample(list(firsts), min(20, len(firsts))))
    contact_sheet([store.image(int(ch[i]), int(off[i]), int(size[i])) for i in sel],
                  [f"episode {ep[i]}" for i in sel], cols=5, out=paths.checks / "p4_first_frames.png")
    checks.look("5. 20 random first frames", "derived/checks/p4_first_frames.png")

    # Gripper-close strips (docs/data.md, 4.6): the first frame whose gripper command is "close" (0)
    # after "open" (1), with 2 frames before and 3 after, at half size.
    grip = pa.concat_arrays([c.flatten() for c in t["action"].chunks]).to_numpy().reshape(-1, 7)[:, 6]
    closes = [i for i in range(1, len(ep)) if ep[i] == ep[i - 1] and grip[i - 1] > 0.5 and grip[i] < 0.5]
    first_close = {}
    for i in closes:
        first_close.setdefault(int(ep[i]), i)
    strip_eps = sorted(rng.sample(sorted(first_close), min(20, len(first_close))))
    imgs, caps = [], []
    for e in strip_eps:
        i = first_close[e]
        for k in range(-2, 4):
            r = i + k
            if 0 <= r < len(ep) and ep[r] == e:
                imgs.append(Image.fromarray(store.image(int(ch[r]), int(off[r]), int(size[r]))).resize((128, 128)))
                caps.append(f"ep {e} f {fr[r]}" + (" CLOSE" if k == 0 else ""))
            else:
                imgs.append(Image.new("RGB", (128, 128), "white"))
                caps.append("")
    contact_sheet([np.asarray(x) for x in imgs], caps, cols=6, out=paths.checks / "p4_gripper_close_strips.png")
    checks.look("image alignment (4.6): does the gripper close at the frame marked CLOSE or just after?",
                "derived/checks/p4_gripper_close_strips.png")

    checks.finish(exit_on_fail=not args.delete_videos)
    if args.delete_videos:
        if checks.failed() or args.partial:
            raise SystemExit("not deleting the videos: a check failed, or this is a partial store")
        vids = paths.raw_ipec / "videos"
        print(f"deleting {vids}")
        shutil.rmtree(vids)


if __name__ == "__main__":
    main()
