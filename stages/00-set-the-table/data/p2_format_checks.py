# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""P2: the day-1 format checks of docs/data.md (small things that would quietly break everything later).

  1. The LeRobot format version of the IPEC copy is v2.0. No current LeRobot release reads v2.0,
     so the project uses its own loader (loader.py) instead of LeRobot's.
  2. The decoder: episode 0's image_0 video decodes to exactly 26 frames, the length of its
     Parquet file. This also shows that the machine can decode AV1.
  3. The aspect ratio: whether Bridge squashed its 640 x 480 frames to 256 x 256 or cropped them.
     This needs a person: the script saves a few frames for comparison with simulator frames.

Run from the repo root:  uv run stages/00-set-the-table/data/p2_format_checks.py
"""
import json
import time

import av
import numpy as np
import pyarrow.parquet as pq

from common import CAMERA, Checks, Paths, banner, contact_sheet


def decode(path):
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        codec = s.codec_context.codec.name
        return [f.to_ndarray(format="rgb24") for f in c.decode(s)], codec


def main():
    paths = Paths()
    banner("P2 format checks", paths)
    checks = Checks("p2_format_checks", paths)

    info = json.load(open(paths.raw_ipec / "meta" / "info.json"))
    checks.check("1. the IPEC copy is LeRobot format v2.0", info["codebase_version"] == "v2.0", info["codebase_version"])
    feat = info["features"][CAMERA]
    checks.check("image_0 is stored as 256 x 256 AV1 video at 5 frames per second",
                 feat["shape"] == [256, 256, 3] and feat["info"]["video.codec"] == "av1" and info["fps"] == 5,
                 dict(shape=feat["shape"], codec=feat["info"]["video.codec"], fps=info["fps"]))

    t0 = time.perf_counter()
    frames, codec = decode(paths.ipec_video(0))
    ms = 1000 * (time.perf_counter() - t0)
    n_rows = pq.read_metadata(paths.ipec_parquet(0)).num_rows
    checks.check("2. episode 0 decodes to 26 frames, equal to its Parquet length",
                 len(frames) == 26 == n_rows, dict(frames=len(frames), parquet_rows=n_rows, decoder=codec, ms=round(ms, 1)))
    checks.check("decoded frames are 256 x 256 RGB", frames[0].shape == (256, 256, 3), list(frames[0].shape))

    # 3. Frames for the squash-or-crop decision: episode 0 (frames 0, 10, 20) and the first frame
    # of a few more episodes, if they are on disk.
    imgs, caps = [frames[i] for i in (0, 10, 20)], ["episode 0 frame 0", "episode 0 frame 10", "episode 0 frame 20"]
    for ep in (1, 2, 1000, 20000, 40000):
        p = paths.ipec_video(ep)
        if p.exists():
            imgs.append(decode(p)[0][0])
            caps.append(f"episode {ep} frame 0")
    out = paths.checks / "p2_aspect_ratio_frames.png"
    contact_sheet(imgs, caps, cols=4, out=out)
    checks.look("3. aspect ratio: squashed or centre-cropped?",
                f"compare {out.name} with simulator frames of the same scene, both at 256 x 256")
    checks.info("mean pixel value of episode 0 frame 0", float(np.mean(frames[0])))
    checks.finish()


if __name__ == "__main__":
    main()
