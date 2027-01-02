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
so100_v4 is another list, with rules of its own (v4_problems, v4_row): sets of other owners, each in its uploader's own repository, LeRobot v3.0 and the robot
type so_follower too. so100_v4_pack.py reads the candidate file, looks at every set and writes its manifest; to look at the file alone:
  uv run stages/06-v2-data/build_manifest.py --candidates so100_v4_candidates.csv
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
from sources import (MANIFEST, SOURCES, UNSEEN_OWNERS, WRIST_NAME, camera_check, choose_camera, manifest_rows, read_token,  # noqa: E402
                     v4_candidates, v4_robot, v4_test_owners, v4_train_rows)

PERMISSIVE = {"apache-2.0", "mit", "cc-by-4.0", "cc0-1.0", "bsd-2-clause", "bsd-3-clause", "odc-by",
              "cdla-permissive-2.0", "unlicense"}
SO_ROBOTS = {"so100", "so101", "so100_follower", "so101_follower", "so-100", "so100-blue", "so100-red"}
COLUMNS = ["source", "set", "robot", "codebase", "fps", "episodes", "frames", "cameras", "main_camera", "main_shape",
           "state_dim", "action_dim", "licence", "licence_status", "gb_main_camera", "gb_total", "keep", "reason"]


# ---------- so100_v4 ----------
V4_FORMATS = ("v2.0", "v2.1", "v3.0")
V4_ROBOTS = SO_ROBOTS | {"so_follower", "so-101"}
V4_MANIFEST = COLUMNS + ["revision", "role", "wrist_camera", "units"]
JOINTS = ("pan", "lift", "elbow", "wrist_flex", "wrist_roll", "gripper")
WRIST_FIRST = ("wrist", "grip", "hand", "eye", "arm", "ego")          # which of several gripper views, by a part of its name
SCENE_FIRST = ("front", "main", "scene", "external", "extern", "third", "context", "base", "side", "left", "right", "webcam", "top", "overhead", "up")


def joint_order(names) -> bool:
    """Whether a feature's six names are the arm's joints in our order; names that say nothing ("motor_1") pass."""
    while isinstance(names, dict):
        names = next(iter(names.values()), None)
    if not isinstance(names, (list, tuple)) or len(names) != 6:
        return True
    low = [str(n).lower().replace(".", "_") for n in names]
    found = [next((j for j in JOINTS if j in n), None) for n in low]
    return None in found or found == list(JOINTS)


def v4_problems(info: dict, licence: str) -> list[str]:
    """Why a set of the candidate file is left out, from its info.json and its repository's licence tags; [] if it is not."""
    f, out = info.get("features", {}), []
    robot = str(info.get("robot_type") or "")
    if robot.lower() not in V4_ROBOTS:
        out.append(f"robot {robot or 'unknown'}")
    dims = [(f.get(k, {}).get("shape") or [None])[0] for k in ("observation.state", "action")]
    if dims != [6, 6]:
        out.append(f"state {dims[0]} / action {dims[1]}, not 6")
    elif not all(joint_order(f[k].get("names")) for k in ("observation.state", "action")):
        out.append("joints in another order")
    if not licence:
        out.append("licence: none stated")
    elif not set(licence.split()) <= PERMISSIVE:
        out.append(f"licence {licence} not permissive")
    fps = float(info.get("fps") or 0)
    if not fps or fps % 5:
        out.append(f"{info.get('fps')} fps")
    if info.get("codebase_version") not in V4_FORMATS:
        out.append(f"format {info.get('codebase_version')}")
    return out


def v4_cameras(info: dict) -> tuple[str | None, str | None]:
    """(scene camera, gripper camera) of a set as whole feature keys, by their names alone: WRIST_NAME says which are gripper views, and of several
    the one named first in SCENE_FIRST or WRIST_FIRST is used. None when there is none. The pictures have to agree (so100_views.py)."""
    short = {k: k.split(".")[-1] for k, v in sorted(info.get("features", {}).items()) if v.get("dtype") == "video" and "depth" not in k.lower()}
    first = lambda keys, order: min(keys, default=None, key=lambda k: (next((i for i, n in enumerate(order) if n in short[k].lower()), len(order)), k))
    wrist = [k for k in short if WRIST_NAME.search(short[k])]
    return first([k for k in short if k not in wrist], SCENE_FIRST), first(wrist, WRIST_FIRST)


def v4_row(cand: dict, info: dict, scene, wrist, why: str = "", units: str = "") -> dict:
    """The manifest row of a candidate set; cameras are whole feature keys here. why: the reason it is left out."""
    f = info.get("features", {})
    dim = lambda k: (f.get(k, {}).get("shape") or [None])[0]
    return dict(source="so100_v4", set=cand["set"], robot=v4_robot(str(info.get("robot_type") or cand["robot"]), cand["set"]), codebase=info.get("codebase_version"),
                fps=info.get("fps"), episodes=info.get("total_episodes"), frames=info.get("total_frames"),
                cameras=" ".join(k for k, v in f.items() if v.get("dtype") == "video"), main_camera=scene or "",
                main_shape="x".join(str(x) for x in (f.get(scene, {}).get("shape") or [])), state_dim=dim("observation.state"), action_dim=dim("action"),
                licence=cand["licence"], licence_status="stated" if cand["licence"] else "none stated", keep="no" if why else "yes", reason=why,
                revision=cand["revision"], role=cand["role"], wrist_camera=wrist or "", units=units)


def show_candidates(path):
    rows = v4_candidates(path)
    train, test = v4_train_rows(rows), v4_test_owners(rows)
    known = {r["set"].split("/")[0].lower() for r in manifest_rows(keep_only=False)}
    owners = lambda rr: len({r["owner"] for r in rr})
    held = [r for r in rows if r["role"] == "heldout_test"]
    print(f"{len(rows)} sets of {owners(rows)} owners: {len(train)} to train on ({owners(train)} owners), {len(held)} held out for the test ({owners(held)} owners); "
          f"{len(rows) - len(train) - len(held)} listed for training but of a test owner, so left out; {len(test)} test owners in all with the {len(UNSEEN_OWNERS)} known ones")
    print(f"{owners([r for r in train if r['owner'] in known])} of the training owners are in so100_manifest.csv already")
    for c in ("codebase", "robot", "fps", "licence"):
        print(f"{c}: " + ", ".join(f"{k} {n}" for k, n in collections.Counter(r[c] for r in train).most_common()))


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
    if "--candidates" in sys.argv:
        show_candidates(sys.argv[sys.argv.index("--candidates") + 1])
        return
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
