# Runs on the box: dumps episode metadata, info and a few thumbnails per v2 source into ~/dataviz-out
import json, os, random, glob, io
import pyarrow.parquet as pq
from PIL import Image
R = os.path.expanduser("~/open-pi-data/datasets")
OUT = os.path.expanduser("~/dataviz-out"); os.makedirs(OUT + "/thumbs", exist_ok=True)
KEEP = ["episode", "set", "robot", "tag", "camera", "length", "fps", "split", "instruction", "instructions",
        "success", "policy_name", "partial_success", "label_source", "instruction_orig", "success_class", "policy_type"]
stores = {s: f"{R}/v2/{s}" for s in sorted(os.listdir(f"{R}/v2"))}
stores["bridge"] = f"{R}/bridge_jpeg"
summary = {}
for s, d in stores.items():
    try:
        ep_path = f"{d}/meta/episodes.parquet" if s != "bridge" else f"{d}/meta/episode_table.parquet"
        t = pq.read_table(ep_path)
        if s == "bridge":
            t = t.rename_columns(["episode" if c == "episode_index" else c for c in t.schema.names])
        cols = [c for c in KEEP if c in t.schema.names]
        if s == "bridge": cols += ["src", "scene_group", "env_key"]
        pq.write_table(t.select(cols), f"{OUT}/{s}.parquet")
        info = {}
        for f in ("info.json", "wrist.json", "relabel.json"):
            p = f"{d}/meta/{f}"
            if os.path.exists(p):
                j = json.load(open(p)); info[f] = {k: v for k, v in j.items() if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 4000}
        summary[s] = info
        # thumbnails: 8 random train episodes, middle frame
        rnd = random.Random(0); eps = t.to_pydict(); n = t.num_rows
        picks = rnd.sample(range(n), min(8, n)); got = 0
        for i in picks:
            ep = eps["episode"][i]
            shard = int(eps["shard"][i]) if "shard" in eps else None
            files = [f"{d}/data/shard-{shard:04d}.parquet"] if shard is not None else sorted(glob.glob(f"{d}/data/*.parquet"))
            for f in files:
                dt = pq.read_table(f, filters=[("episode", "=", ep)])
                if dt.num_rows == 0: continue
                rows = dt.to_pydict(); m = dt.num_rows // 2
                tar = f.replace("/data/", "/frames/").replace(".parquet", ".tar")
                with open(tar, "rb") as fh:
                    fh.seek(rows["jpeg_offset"][m]); b = fh.read(rows["jpeg_size"][m])
                im = Image.open(io.BytesIO(b)).convert("RGB"); im.thumbnail((256, 256))
                im.save(f"{OUT}/thumbs/{s}-{got}.jpg", quality=82)
                summary[s].setdefault("thumbs", []).append({"file": f"{s}-{got}.jpg", "instruction": eps["instruction"][i]})
                got += 1; break
            if got >= 6: break
        print(s, n, "episodes,", got, "thumbs", flush=True)
    except Exception as e:
        print(s, "ERROR", repr(e)[:300], flush=True)
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=str)
