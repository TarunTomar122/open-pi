# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0"]
# ///
"""Build so100_manifest.csv: every set inside the three LeRobot community aggregations, its robot,
rate, size, cameras and the licence of its original repository, and whether v2 keeps it.

The aggregations (HuggingFaceVLA/community_dataset_v1, _v2, _v3) carry an apache-2.0 card, but each
set inside them was uploaded by someone else under their own terms. So we read the licence tag of
every original repository (<user>/<set> on the Hub) and keep a set only if:
  - its robot is a single SO-100 or SO-101 arm (robot_type so100, so101, so100_follower, ...),
  - its state and action are the usual 6 joint numbers (5 arm joints and the gripper),
  - its original repository exists and states a permissive licence (PERMISSIVE below),
  - its rate is a whole multiple of 5 Hz (the model runs at 5 Hz),
  - it has a scene camera: so100_cameras.csv records, per set, what the camera named "image" shows and
    the camera we use instead when that is the wrist (main_camera); a set with no scene camera, or that
    nobody has looked at, is left out (see the v2 data note, section 9),
  - it is LeRobot v2.0 or v2.1.
Every other set is listed with the reason it is left out.

Run from the repo root:  uv run stages/06-v2-data/build_manifest.py      (about 15 minutes)
After editing so100_cameras.csv only:  uv run stages/06-v2-data/build_manifest.py --cameras  (a minute or two:
lists the repositories again for the camera sizes and leaves every other column as it is)
"""
import collections
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import MANIFEST, SOURCES, camera_check, choose_camera, read_token  # noqa: E402

PERMISSIVE = {"apache-2.0", "mit", "cc-by-4.0", "cc0-1.0", "bsd-2-clause", "bsd-3-clause", "odc-by",
              "cdla-permissive-2.0", "unlicense"}
SO_ROBOTS = {"so100", "so101", "so100_follower", "so101_follower", "so-100", "so100-blue", "so100-red"}
COLUMNS = ["source", "set", "robot", "codebase", "fps", "episodes", "frames", "cameras", "main_camera", "main_shape",
           "state_dim", "action_dim", "licence", "licence_status", "gb_main_camera", "gb_total", "keep", "reason"]


def retry(fn, tries=6):
    for a in range(tries):
        try:
            return fn()
        except Exception as e:                       # rate limits: wait and try again
            name = type(e).__name__
            if "NotFound" in name or "Gated" in name or a == tries - 1:
                raise
            time.sleep(5 * (a + 1))


def sizes(api: HfApi, source: str) -> dict[str, dict]:
    """Per set: GB in all, GB of the tables and meta, and GB of each camera's videos (short names)."""
    src = SOURCES[source]
    files = retry(lambda: [f for f in api.list_repo_tree(src.repo, repo_type="dataset", revision=src.revision,
                                                          recursive=True) if getattr(f, "size", None) is not None])
    sets = collections.defaultdict(lambda: dict(total=0.0, tables=0.0, cams=collections.Counter()))
    for f in files:
        p = f.path.split("/")
        if len(p) < 4:
            continue
        d = sets["/".join(p[:2])]
        d["total"] += f.size / 1e9
        cam = next((x for x in p[3:] if x.startswith("observation.images.")), None)
        if p[2] == "videos" and cam:
            d["cams"][cam.replace("observation.images.", "")] += f.size / 1e9
        elif p[2] in ("data", "meta"):
            d["tables"] += f.size / 1e9              # tables and meta come with the camera
    return sets


def camera_columns(source: str, key: str, cams: dict, size: dict, check: dict) -> tuple[dict, str]:
    """main_camera, main_shape and gb_main_camera of a set, and the reason to leave it out ('' if none).
    cams: the set's videos, short name -> shape."""
    cam, why = choose_camera(source, key, cams, check)
    shown = cam or "image"                            # sizes of a left-out set: as for the default camera
    return dict(main_camera=cam or "", main_shape="x".join(str(x) for x in (cams.get(shown) or [])),
                gb_main_camera=round(size["tables"] + size["cams"].get(shown, 0.0), 3)), why


def survey(api: HfApi, tok, source: str) -> list[dict]:
    src = SOURCES[source]
    sets = sizes(api, source)
    check = camera_check()

    def one(key):
        row = dict(source=source, set=key, gb_total=round(sets[key]["total"], 3),
                   gb_main_camera=round(sets[key]["tables"] + sets[key]["cams"].get("image", 0.0), 3))
        try:
            info = json.load(open(retry(lambda: hf_hub_download(src.repo, f"{key}/meta/info.json", repo_type="dataset",
                                                                 revision=src.revision, token=tok))))
        except Exception as e:
            return dict(row, keep="no", reason=f"no meta/info.json ({type(e).__name__})")
        feats = info.get("features", {})
        vids = {k: v.get("shape") for k, v in feats.items() if v.get("dtype") == "video"}
        row.update(robot=info.get("robot_type") or "", codebase=info.get("codebase_version"), fps=info.get("fps"),
                   episodes=info.get("total_episodes"), frames=info.get("total_frames"),
                   cameras=" ".join(k.replace("observation.images.", "") for k in vids),
                   state_dim=(feats.get("observation.state", {}).get("shape") or [None])[0],
                   action_dim=(feats.get("action", {}).get("shape") or [None])[0])
        try:
            o = retry(lambda: api.dataset_info(key))
            lic = [t[len("license:"):] for t in (o.tags or []) if t.startswith("license:")]
            row.update(licence=" ".join(lic), licence_status="stated" if lic else "none stated")
        except Exception as e:
            row.update(licence="", licence_status=f"original repository gone ({type(e).__name__})")
        reasons = []
        if row["robot"] not in SO_ROBOTS:
            reasons.append(f"robot {row['robot'] or 'unknown'}")
        if row["state_dim"] != 6 or row["action_dim"] != 6:
            reasons.append(f"state {row['state_dim']} / action {row['action_dim']}, not 6")
        if not row["licence"]:
            reasons.append(f"licence: {row['licence_status']}")
        elif not set(row["licence"].split()) <= PERMISSIVE:
            reasons.append(f"licence {row['licence']} not permissive")
        if not row["fps"] or row["fps"] % 5:
            reasons.append(f"{row['fps']} fps")
        if row["codebase"] not in ("v2.0", "v2.1"):
            reasons.append(f"format {row['codebase']}")
        cams = {k.replace("observation.images.", ""): v for k, v in vids.items()}
        cols, why = camera_columns(source, key, cams, sets[key], check)
        row.update(cols)
        if reasons:                                   # left out anyway: we did not look at its cameras
            if "image" not in cams:
                reasons.append("no main camera")
        elif why:
            reasons.append(why)
        return dict(row, keep="no" if reasons else "yes", reason="; ".join(reasons))

    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(one, sorted(sets)))


CAMERA_REASONS = ("main is wrist", "main camera blank", "camera not checked", "no main camera")


def recheck_cameras(api: HfApi, tok):
    """Apply so100_cameras.csv to the manifest as it is: new main_camera, main_shape, gb_main_camera,
    keep and reason; every other column stays. Reads info.json only of sets whose camera changes."""
    with open(MANIFEST, newline="") as f:
        rows = list(csv.DictReader(f))
    check = camera_check()
    for source in ("so100_v1", "so100_v2", "so100_v3"):
        src = SOURCES[source]
        sets = sizes(api, source)
        for row in rows:
            if row["source"] != source:
                continue
            if [x for x in row["reason"].split("; ") if x and x not in CAMERA_REASONS]:
                row.update(main_camera="")             # left out anyway: we did not look at its cameras
                continue
            cams = {c: None for c in row["cameras"].split()}
            if (choose_camera(source, row["set"], cams, check)[0] or "image") != "image":
                info = json.load(open(retry(lambda: hf_hub_download(src.repo, f"{row['set']}/meta/info.json",
                                                                     repo_type="dataset", revision=src.revision,
                                                                     token=tok))))
                cams = {k.replace("observation.images.", ""): v.get("shape")
                        for k, v in info["features"].items() if v.get("dtype") == "video"}
            elif "image" in cams:
                cams["image"] = [int(x) for x in row["main_shape"].split("x")] if row["main_shape"] else None
            cols, why = camera_columns(source, row["set"], cams, sets[row["set"]], check)
            row.update(cols, keep="no" if why else "yes", reason=why)
        kept = [r for r in rows if r["source"] == source and r["keep"] == "yes"]
        print(f"{source}: {len(kept)} kept, {sum(float(r['gb_main_camera']) for r in kept):.1f} GB to download",
              flush=True)
    return rows


def main():
    tok = read_token()
    api = HfApi(token=tok)
    if "--cameras" in sys.argv:
        write(recheck_cameras(api, tok))
        return
    rows = []
    for source in ("so100_v1", "so100_v2", "so100_v3"):
        r = survey(api, tok, source)
        kept = [x for x in r if x["keep"] == "yes"]
        print(f"{source}: {len(r)} sets, {len(kept)} kept, {sum(x['gb_main_camera'] for x in kept):.1f} GB to download",
              flush=True)
        rows += r
    write(rows)


def write(rows):
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    print(f"wrote {MANIFEST.name}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
