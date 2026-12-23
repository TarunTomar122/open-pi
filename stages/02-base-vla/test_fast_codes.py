# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pytest==8.4.2"]
# ///
"""FAST cache lookups without a model. Run with uv run stages/02-base-vla/test_fast_codes.py."""
import json
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import fast_codes as FC


def make_cache(tmp_path, cached):
    paths = FC.Paths(tmp_path)
    paths.store_meta.mkdir(parents=True)
    (paths.store_meta / "stats.json").write_text("{}")
    fast = FC.FT.Fast(tmp_path / "tokenizer")
    fast.folder.mkdir()
    info = dict(version=FC.VERSION, fingerprint=FC.fingerprint(fast.folder, paths))
    (tmp_path / "train.json").write_text(json.dumps(info))
    table = pa.table({"episode_index": pa.array([1] * len(cached), pa.int32()),
                      "frame_index": pa.array(cached, pa.int32()),
                      "codes": pa.array([[10 + i] for i in cached], pa.list_(pa.int16()))})
    pq.write_table(table, tmp_path / "train.parquet")
    return paths, fast


def test_empty_cache(tmp_path):
    paths, fast = make_cache(tmp_path, [])
    frames = SimpleNamespace(paths=paths, ep=[1], frame=[0])
    assert FC.load_checked(tmp_path, frames, fast, "train") is None


@pytest.mark.parametrize("cached", [[], [0, 2]])
def test_empty_request(tmp_path, cached):
    paths, fast = make_cache(tmp_path, cached)
    frames = SimpleNamespace(paths=paths, ep=[], frame=[])
    assert len(FC.load_checked(tmp_path, frames, fast, "train")) == 0


def test_partial_cache(tmp_path):
    paths, fast = make_cache(tmp_path, [0, 2])
    frames = SimpleNamespace(paths=paths, ep=[1, 1], frame=[2, 0])
    assert list(FC.load(tmp_path, frames, fast, "train")) == [[12], [10]]
    frames.frame = [1, 3]
    assert FC.load_checked(tmp_path, frames, fast, "train") is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
