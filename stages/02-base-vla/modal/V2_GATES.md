# The gates before run v2 (24 December 2026)

Every source of the mix was merged that day. These checks ran on Modal on the full stores, with the loader's default options (every quality filter on). `v2_gates.py` has the commands. All four pass.

| Gate | Result |
|---|---|
| FAST refit, cap 48 | One shared tokenizer passes for all 8 robots and for each of the 16 sources checked apart (5,000 held-out chunks each; `bridge_ivy` has no validation split). Largest round-trip error 0.120 (limit 0.15). Most chunks over 48 codes: 0.22%, `yam_abc` (limit 2%). |
| Latent statistics | All 26 sources besides Bridge have theirs, from the run's Wan encoder. The three human-video files are the ones made when those stores were packed. |
| Quality filter lists | Made again for all 23 robot sources. The SO-100 lists came out the same as before, and so did all 928 calibration verdicts. |
| `train.py --smoke` | 24 steps of the tiny model on every real store, with wrist views, reasoning and the cool-down. No guard was switched off: all filters on, every source at its exact share, FAST codes on all sampled chunks. It tests the code and the data, not learning or the 4B model's memory. |

The filter's spike rule drops more failures than wins in RoboColosseum: 102 of 758 against 48 of 758 (Franka), 55 of 518 against 30 of 518 (YAM). 2 of 44 YAM groups and 4 of 269 RoboArena groups are left with one outcome.

## Hours

Packed, then as the loader serves them after the filters (`stages/06-v2-data/hours.py`). "Drawn" is the share of served train rows that a sample can start from.

| Group | Source | Packed h | Train h | Val h | Drawn |
|---|---|---|---|---|---|
| **Clean BC** | | **2,981.5** | **2,798.4** | **58.8** | |
| Franka | droid | 368.2 | 347.2 | 7.0 | 98.1% |
| | fmb | 26.7 | 25.6 | 0.6 | 98.0% |
| | molmoact_household | 18.4 | 17.9 | 0.3 | 98.8% |
| | hydra | 10.0 | 9.0 | 0.5 | 99.8% |
| | molmoact_tabletop | 6.9 | 6.8 | 0.1 | 99.2% |
| | taco_play | 4.0 | 3.8 | 0.1 | 99.1% |
| Google | fractal | 350.6 | 340.8 | 6.8 | 96.3% |
| | bc_z | 152.7 | 134.2 | 2.7 | 97.5% |
| WidowX | bridge | 68.1 | 65.4 | 2.7 | 97.7% |
| | bridge_ivy | 6.9 | 6.9 | 0 | 98.0% |
| SO-100/101 | so100_v3 | 126.1 | 94.8 | 2.1 | 87.2% |
| | so100_v2 | 48.1 | 30.6 | 0.6 | 86.6% |
| | so100_v1 | 41.3 | 28.7 | 0.6 | 90.2% |
| | armnetbench | 3.5 | 3.4 | 0.1 | 96.8% |
| Two arms | yam_abc | 899.7 | 871.5 | 17.8 | 94.6% |
| | fineart | 448.3 | 428.0 | 8.3 | 98.7% |
| | agibot | 349.6 | 335.0 | 6.9 | 95.8% |
| | yam_molmoact | 52.4 | 49.1 | 1.6 | 97.4% |
| **Human video** | | **279.8** | **272.5** | **5.5** | |
| | egodex | 149.3 | 144.5 | 2.9 | 85.8% |
| | holoassist | 68.0 | 66.7 | 1.3 | 65.7% |
| | epic_kitchens | 62.6 | 61.3 | 1.3 | 74.0% |
| **Judge (value only)** | | **136.7** | **127.3** | **2.4** | |
| paired wins and failures | soar | 62.7 | 60.7 | 1.1 | 97.7% |
| | robocolosseum_franka | 22.3 | 19.7 | 0.3 | 99.0% |
| | roboarena_paired | 15.0 | 13.7 | 0.3 | 97.5% |
| | robocolosseum_yam | 7.6 | 6.5 | 0.1 | 90.7% |
| failures alone | droid_fail | 17.2 | 15.7 | 0.3 | 96.5% |
| | armnetbench_fail | 11.9 | 11.0 | 0.2 | 98.3% |
| **All** | | **3,398.0** | **3,198.2** | **66.7** | |

Clean BC is what the policy learns to copy. A sum can differ from its rows by 0.1 from rounding.

## What the training machine takes from here

In the `opi-data` volume, under `open-pi-data/v2-gates/`:

- `derived/v2-quality/`: the filter lists and `so100_calib.json`.
- `derived/fast/v2-scale10-v1024/`: the folder for `--fast-dir`.
- `latent-stats/datasets/v2/<source>/meta/latent_stats.json`: copy over the stores. Most stores on the Hub do not have this file, and `train.py` stops without it.
- `derived/reason/label-off/reasoning.parquet` (for `--reasoning-parquet`) and `derived/reason-v2/`.
- `derived/reports/`: the full logs.

These hold only while the loader options and the stores stay as they are. Setting `OPI_V2_UNLABELLED=0` changes the `yam_abc` draws, so refit FAST after it.

`datasets/v2/` there holds about 500 GB of stores copied from the Hub for these checks. Delete it when no Modal run needs it.
