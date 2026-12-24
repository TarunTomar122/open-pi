# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "requests"]
# ///
"""Tests of so100_v3's lists and its text check (no network, no store).

  uv run stages/06-v2-data/test_so100v3.py
"""
import collections
import csv
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "00-set-the-table" / "data")]
import pack_wrist  # noqa: E402
import so100_audit as A  # noqa: E402
import so100_sets as Q  # noqa: E402
from sources import manifest_rows  # noqa: E402


def test_wrist_list():
    """One wrist camera at most per kept set, a camera the set has, and never the one used as the scene view."""
    man = {r["set"]: r for r in manifest_rows("so100_v3")}
    with open(pack_wrist.WRIST_CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] == "so100_v3"]
    n = collections.Counter(r["set"] for r in rows if r["view"] == "wrist")
    assert len(n) > 300 and max(n.values()) == 1
    for r in rows:
        m = man[r["set"]]
        assert r["camera"] in m["cameras"].split(), r
        assert r["view"] != "wrist" or r["camera"] != m["main_camera"], r
    cams = pack_wrist.so100_wrist("so100_v3")
    assert set(cams) == set(n) and all(v.startswith("observation.images.") for v in cams.values())


def test_verdicts():
    v = A.set_verdict
    assert v(["yes"] * 3 + ["no"] * 2) == "label_ok" and v(["no"] * 3 + ["yes"] * 2) == "label_wrong"
    assert v(["no", "no", "partly", "yes", "yes"]) == "label_loose" and v(["yes", "yes", "unclear", "unclear"]) == "unclear"
    assert v(["yes", "yes", "no", "no"]) == "unclear" and v(["unclear"]) == "unclear"
    r = A.parse('```json\n{"does": "x", "fits": "Yes", "why": ""}\n```')
    assert r["fits"] == "yes"
    for bad in ('{"fits": "maybe"}', "no json", ""):
        try:
            A.parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_sets_file():
    """Answers to per-set rows to the rules file, which keeps the sources the answers do not cover."""
    d = Path(tempfile.mkdtemp(prefix="opi-so100v3-"))
    ans = [dict(source="so100_v3", set=s, episode=e, text="t", fits=f, does="d", label_source="original", episodes_in_set=9, model="m")
           for s, fits in (("a/ok", ["yes"] * 5), ("a/bad", ["no"] * 4 + ["yes"]), ("a/loose", ["partly"] * 3)) for e, f in enumerate(fits)]
    (d / "sets.json").write_text(json.dumps(A.build_sets(ans)))
    old = "source,set,verdict,rule,episodes,checked,fits_yes,fits_partly,fits_no,fits_unclear\n"
    (d / "out.csv").write_text(old + "so100_v1,b/x,label_ok,keep,5,5,5,0,0,0\nso100_v3,a/old,label_ok,keep,5,5,5,0,0,0\n")
    Q.build(d / "sets.json", d / "out.csv")
    assert Q.load_rules(str(d / "out.csv"), "so100_v3") == {"a/ok": "keep", "a/bad": "drop", "a/loose": "half"}
    assert Q.load_rules(str(d / "out.csv"), "so100_v1") == {"b/x": "keep"}
    assert (d / "out.csv").read_text().startswith(old)
    with open(Q.FILE, newline="") as f:                       # the changes made by eye are in the committed file
        got = {r["set"]: r["verdict"] for r in csv.DictReader(f) if r["source"] == "so100_v3"}
    assert all(got.get(s) == v for s, v in A.HAND.items()), [s for s, v in A.HAND.items() if got.get(s) != v]


def test_frames():
    d = Path(tempfile.mkdtemp(prefix="opi-so100v3-"))
    with tarfile.open(d / "frames.tar", "w") as t:
        for k in (1, 0, 10, 2):
            m = tarfile.TarInfo(f"so100_v3-7-{k}.jpg")
            m.size = 2
            t.addfile(m, io.BytesIO(f"{k:02d}".encode()))
    assert A.frames_of(d) == {("so100_v3", 7): [b"00", b"01", b"02", b"10"]}


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
