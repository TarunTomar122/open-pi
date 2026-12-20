# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pandas==3.1.2", "pillow==13.0.0", "av==19.1.0",
#                 "orjson==3.13.0", "huggingface_hub==2.8.0"]
# ///
"""P0: create the folders of docs/data.md, section 2, and check that the data libraries work.

This covers the data part of P0 only. The simulator packages that P0 also lists (mani_skill 3.0.1,
sapien 3.0.3) belong to the simulator setup and are not installed here.

Run from the repo root:  uv run stages/00-set-the-table/data/p0_setup.py
"""
import importlib.metadata as md
import sys

from common import REVISIONS, Checks, Paths, atomic_write_json, banner


def main():
    paths = Paths()
    banner("P0 setup", paths)
    for d in paths.all_dirs():
        d.mkdir(parents=True, exist_ok=True)
    checks = Checks("p0_setup", paths)
    checks.check("folders exist", all(d.is_dir() for d in paths.all_dirs()), f"{len(paths.all_dirs())} folders")

    versions = {p: md.version(p) for p in ["numpy", "pyarrow", "pandas", "pillow", "av", "orjson", "huggingface_hub"]}
    versions["python"] = sys.version.split()[0]
    checks.info("versions", versions)

    import av
    decoders = {}
    for name in ("libdav1d", "libaom-av1", "av1"):
        try:
            av.codec.Codec(name, "r")
            decoders[name] = True
        except Exception:
            decoders[name] = False
    # PyAV's wheels bundle FFmpeg with the dav1d AV1 decoder, so pip alone gives an AV1 decoder.
    checks.check("an AV1 decoder is available in PyAV", decoders["libdav1d"] or decoders["av1"], decoders)

    from PIL import features
    checks.check("Pillow can write JPEG", bool(features.check("jpg")), features.version("jpg"))

    atomic_write_json(paths.root / "versions.json", dict(revisions=REVISIONS, packages=versions))
    checks.finish()


if __name__ == "__main__":
    main()
