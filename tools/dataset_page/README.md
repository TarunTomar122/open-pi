# The v2 dataset page (docs/dataset.html)

1. `extract.py` runs on the training box (`uv run --with pyarrow --with pillow`): it dumps each packed store's episode table, info and wrist sidecar summary, and 6 thumbnails per set, into `~/dataviz-out` (Bridge thumbnails need `episode_index` as the data key; see the filter line).
2. Copy that folder here as `out/` (add `droid_fail.parquet` from the Hub copy if the box lacks it).
3. `uv run --with pandas --with pyarrow python analyse.py <repo>/docs`, then `python extras.py <repo>/docs`, then `python insights.py <repo>/docs`. Run them in this order. They write `docs/dataset.json` and `docs/assets/dataset/*.jpg`.

Update the reasoning counts and wrist states at the top of `extras.py` before a rerun.

4. `python soar.py <repo>/docs` last: it adds SOAR, the reasoning counts, each set's share of training and the totals with SOAR (`totals_with_soar`).

The page is plain HTML with its numbers typed in, so after a rerun compare them with `docs/dataset.json` by hand. The example frames (`chain-*.jpg`, `future-*.jpg`) come from the public stores on Hugging Face: chain c016732 of `open-pi-bridge-reasoning`, Bridge episode 17019, DROID 272, RT-1 300 and SO-100 batch 1 458.
