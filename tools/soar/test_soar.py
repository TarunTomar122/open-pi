# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the SOAR source, and the check of a packed store through branch v2's own loader.

  SOAR_V2_CODE=<v2 checkout> uv run tools/soar/test_soar.py
      a made-up release zip -> index -> choose -> pack -> V2Frames, V2Source, V2Mix
  SOAR_V2_CODE=<v2 checkout> uv run tools/soar/test_soar.py --store $OPI_DATA/datasets/v2
      the same loader checks on the packed store, with the balance of every match_group

With soar_v2.patch on the checkout it also checks that no sample can train the policy; without it that check is
skipped and says so. The checkout is read, never written.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
V2 = Path(os.environ["SOAR_V2_CODE"]).expanduser().resolve()
import soar_index  # noqa: E402
import soar_pack  # noqa: E402
import soar_select as Q  # noqa: E402

soar_pack.use_v2(V2)
import convert  # noqa: E402
import sources  # noqa: E402
import v2_frames as F  # noqa: E402


def motion(kind: str, T: int = 60, rng=None):
    """State and action of a made-up episode: "carry" (grasp, 15 cm, release), "hold" (never lets go),
    "miss" (closes on nothing), "stay" (closes on something, does not move)."""
    rng = rng or np.random.default_rng(0)
    s = np.zeros((T, 7))
    s[:, :3] = [0.3, 0.0, 0.1]
    s[:, :6] += rng.normal(0, 1e-4, (T, 6))
    g = np.ones(T)
    g[15:40 if kind != "hold" else T] = dict(carry=0.6, hold=0.6, miss=0.07, stay=0.6)[kind]
    if kind != "stay":
        s[15:, 1] += np.linspace(0, 0.15, T - 15)
    s[:, 6] = g
    a = np.zeros((T, 7))
    a[:, 6] = g > 0.9
    return s, a


def video(T: int, shade: int) -> bytes:
    import av
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as c:
        st = c.add_stream("mpeg4", rate=15)
        st.codec_context.width = st.codec_context.height = 256
        st.codec_context.pix_fmt, st.codec_context.bit_rate = "yuv420p", 2_000_000
        for t in range(T):
            im = np.full((256, 256, 3), shade, np.uint8)
            im[:, : 4 * t + 1] = 255 - shade
            for p in st.encode(av.VideoFrame.from_ndarray(im, format="rgb24")):
                c.mux(p)
        for p in st.encode():
            c.mux(p)
    return buf.getvalue()


def fake_zip(path: Path):
    """Two scenes with both outcomes, one with failures only, and one of each thing the rules drop."""
    rng, n = np.random.default_rng(1), 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        def ep(scene, ok, kind, text="put the block in the bowl", grip=None, copy=1):
            nonlocal n
            s, a = motion(kind, rng=rng)
            if grip is not None:
                s[:, 6] = grip
            v = video(len(s), 20 + 3 * n)
            for c in range(copy):
                d = f"soar-dataset-local/berkeley_robot_9/{scene}/gcbc/0101{'/again' * c}/{'success' if ok else 'failure'}/traj{n}"
                z.writestr(f"{d}/trajectory.mp4", v)
                for name, x in (("eef_poses", s), ("actions", a)):
                    b = io.BytesIO()
                    np.save(b, x)
                    z.writestr(f"{d}/{name}.npy", b.getvalue())
                z.writestr(f"{d}/language_task.txt", text)
                z.writestr(f"{d}/success.txt", str(ok))
            n += 1
        for scene, k in (("scene_a", 6), ("scene_b", 3)):
            for i in range(k):
                ep(scene, True, "carry", copy=2 if i == 0 else 1)
            for i in range(2 * k):
                ep(scene, False, "carry" if i % 3 == 0 else "miss")
        ep("scene_a", True, "hold")
        ep("scene_a", True, "miss")
        ep("scene_a", True, "stay")
        ep("scene_a", True, "carry", text="open the drawer")
        ep("scene_a", False, "miss", text="someone@example.com")
        ep("scene_a", False, "miss", grip=40.0)
        ep("scene_a", False, "miss", grip=1.0)
        ep("scene_c", False, "miss")


def check_rules():
    assert Q.carried(motion("carry")[0]) and not any(Q.carried(motion(k)[0]) for k in ("hold", "miss", "stay"))
    print("rules: a carry with a release passes; holding on, closing on nothing and not moving do not")


def check_choice(raw: Path):
    rows, why, good, sel = Q.choose(raw)
    assert len(rows) == 35, len(rows)                 # 37 folders, two of them copies
    assert why["success", "kept"] == 9 and why["success", "success without a carry"] == 3
    assert why["success", "success not checkable (drawer)"] == 1
    assert why["failure", "text"] == why["failure", "gripper units"] == why["failure", "gripper stuck"] == 1
    assert not any("@" in r["instruction"] for r in rows)
    g = Counter((r["match_group"].split("/")[-1], r["success"]) for r in sel)
    assert g == {("scene_a", True): 6, ("scene_a", False): 6, ("scene_b", True): 3, ("scene_b", False): 3}, g
    assert Counter(r["carried"] for r in sel if not r["success"])[True] == 3        # a third of 9
    print("choice: 9 pairs in 2 scenes, the failure-only scene left out, one of each broken kind dropped")


def policy_role():
    """v2.policy_role, taken from the source so this needs no torch; None if the patch is not on the checkout."""
    src = (V2 / "stages" / "02-base-vla" / "v2.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "policy_role")
    ns: dict = {}
    exec(compile(ast.Module([fn], []), "v2.py", "exec"), ns)      # noqa: S102  (our own model code)
    return ns["policy_role"] if "value_only" in ast.unparse(fn) else None


def check_store(root: Path, n: int = 200):
    """The packed store through branch v2's loader."""
    info = json.load(open(root / "soar" / "meta" / "info.json"))
    assert info["role"] == "value" and info["value_only"] and not info["redistribute"] and info["family"] == "soar"
    assert info["bad_episodes"] == 0, info["bad_episodes"]
    import pyarrow.parquet as pq
    eps = pq.read_table(root / "soar" / "meta" / "episodes.parquet").to_pylist()
    g = defaultdict(Counter)
    for e in eps:
        g[e["match_group"]][e["success"]] += 1
        assert e["tag"] == "widowx" and e["instruction"] and "@" not in e["instruction"]
    assert all(c[True] == c[False] > 0 for c in g.values()), "a match_group is not balanced"
    print(f"store: {len(eps)} episodes, {info['frames']} frames, {info['jpeg_gb']} GB; {len(g)} match groups, each half "
          "successes and half failures")
    role, rng = policy_role(), np.random.default_rng(0)
    by_ep = {e["episode"]: e for e in eps}
    rows = {}
    for split in ("train", "val"):
        try:
            fr = F.V2Frames("soar", split, root=root)
        except ValueError:                            # a small test store may have no val episode
            continue
        src = F.V2Source(fr)
        ok_rows = sum(fr.ep_len[e] for e in fr.ep_len if fr.success[e])
        rows[split] = len(fr)
        for i in rng.integers(0, len(fr), min(n, len(fr))):
            s = src.get(int(i), int(rng.integers(1 << 20)))
            v, e = s["value"], by_ep[s["episode"]]
            assert s["image"].shape == (256, 256, 3) and s["past_images"].shape == (5, 256, 256, 3) and s["image"].std() > 2
            assert v["bc"] is False and v["success"] is e["success"] and v["key"] == "widowx/soar" and v["domain"] == "soar_paired"
            assert v["ep_len"] == e["n_rows"] and s["fps"] == 5.0 and 0 < v["t_ref"] < 60
            assert np.isfinite(s["actions"]).all() and np.abs(s["actions"]).max() <= 1 and np.isfinite(s["state"]).all()
            assert not s.get("has_wrist", False) and not s.get("has_video", False) and s["codes"] is None
            if role:
                assert v["value_only"] and v["match_group"] == e["match_group"]
                for mode in ("bc", "none", "low_q"):
                    assert role(v, dict(fail_policy=mode, quality=True)) == (False, False)
        mix = F.V2Mix({"soar": src}, {"soar": 1.0})
        pairs = [mix.partner(i) for i in range(0, len(mix), max(1, len(mix) // 500))]
        assert any(p >= 0 for p in pairs)
        print(f"  {split}: {len(fr)} rows load; {100 * ok_rows / len(fr):.1f}% of them from successes")
    print("  no sample trains the policy, at any --fail-policy" if role else
          "  SKIPPED the policy check: soar_v2.patch is not on this checkout")
    assert sources.SOURCES["soar"].role != "bc"       # so v2_frames.chunks leaves it out of the FAST tokenizer
    if not role:
        return
    mine, theirs = {}, sources.SOURCES["soar"]        # the patch's entry and soar_source's are the same source
    import soar_source
    keep = dict(sources.SOURCES)
    del sources.SOURCES["soar"]
    mine = soar_source.register()
    sources.SOURCES.update(keep)
    for f in ("name", "kind", "embodiment", "camera", "fps", "step", "horizon", "action", "role", "family", "stats_from",
              "redistribute"):
        assert getattr(mine, f) == getattr(theirs, f), f


def check_numbers(raw: Path, root: Path):
    """One packed episode against the release: actions relabelled as Bridge's, frames close to the video's."""
    import pyarrow.parquet as pq
    m = np.load(raw / "motion.npz")
    fr = F.V2Frames("soar", "train", root=root, normalise=False)
    ep = {e["episode"]: e for e in pq.read_table(root / "soar" / "meta" / "episodes.parquet").to_pylist()}
    e = int(fr.ep[0])
    a, b = m["start"][ep[e]["src_episode"]], m["start"][ep[e]["src_episode"] + 1]
    S, A = convert.bridge_relabel(m["state"][a:b], m["action"][a:b])
    L = fr.ep_len[e]
    assert L == b - a and np.allclose(fr.state[:L], S, atol=1e-5) and np.allclose(fr.action[:L], A, atol=1e-5)
    assert np.allclose(fr.action[: L - 1, :3], np.diff(m["state"][a:b, :3], axis=0), atol=1e-5)
    print("numbers: states and reached-change actions match the release")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store")
    ap.add_argument("--raw", help="with --store: the raw folder, to compare numbers with the release")
    a = ap.parse_args()
    check_rules()
    if a.store:
        check_store(Path(a.store).expanduser())
        if a.raw:
            check_numbers(Path(a.raw).expanduser(), Path(a.store).expanduser())
        print("all passed")
        return
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        raw, out = d / "raw" / "v2" / "soar", d / "datasets" / "v2"
        raw.mkdir(parents=True)
        fake_zip(raw / "soar.zip")
        for script, args in (("soar_index.py", ["--zip", raw / "soar.zip", "--out", raw]), ("soar_select.py", ["--raw", raw])):
            subprocess.run([sys.executable, HERE / script, *map(str, args)], check=True, stdout=subprocess.DEVNULL)
        check_choice(raw)
        from common import Paths                       # made-up Bridge statistics, where stats_v2 looks for them
        p = Paths(d).store_meta / "stats.json"
        p.parent.mkdir(parents=True)
        q = lambda lo, hi: dict(p01=[lo] * 7, p99=[hi] * 7)
        p.write_text(json.dumps(dict(state=q(-0.5, 0.5), action=q(-0.05, 0.05))))
        subprocess.run([sys.executable, HERE / "soar_pack.py", "--v2", str(V2), "--raw", str(raw), "--out", str(out),
                        "--workers", "2"], check=True)
        check_store(out)
        check_numbers(raw, out)
    print("all passed")


if __name__ == "__main__":
    main()
