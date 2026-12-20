# Earshot

Code for our ORCS E4200 final project (Mathis Doutre, Jules Charrier, Pauline Arrighi). Given an outdoor recording
and a claimed place and time, we check whether the aircraft heard in it match the ADS-B flight tracks for that place
and time. When the place is unknown, we search for it. The report is `report/earshot_final_report.pdf`.

## Rebuild the report

This uses the cached tables in `tables/` and `out/`, so it needs no raw data. You need Python 3.10 or later and
[uv](https://docs.astral.sh/uv/). Rebuilding the PDF also needs `pdflatex`.

```bash
uv sync
uv run python -m experiments.run_all_reports            # recompute statistics, redraw report/figs/, rebuild the PDF (about 1 min)
uv run python -m experiments.run_all_reports --no-pdf   # same, without LaTeX
uv run --with pytest pytest -q                          # tests
```

`decision_power`, `decision_rule`, `record_length`, `newsroom_sim` and `decision_layer` in `experiments/` also run
from the cached tables. Run `run_all_reports` after them, because it overwrites `fig4` and `fig5`.

## Rerun the experiments on the raw data

The audio and ADS-B files (about 14 GB) are in a private Hugging Face dataset, `matdou/earshot-data`. Log in with
your token or set `HF_TOKEN`, then sync. Each file is copied to the path the scripts read.

```bash
uv run hf auth login
uv run python -m earshot.datasets.sync_hf          # all datasets; use --only nyc batch2 for a subset, --list for the keys
```

| Key | Hugging Face folder | Local path |
|:--|:--|:--|
| `winterpark` | `winterpark_20261202` | `data/winterpark/` |
| `wp_dec7` | `winterpark_20261207` | `data/youtube_live/winterpark_eagle_fl/` |
| `manhattan` | `manhattan_street_20261107` | `data/manhattan/` |
| `a2o` | `a2o` | `data/a2o/` (includes `private_sites.json`) |
| `conus` | `conus_adsb` | `data/conus/` |
| `nyc` | `nyc_railcam_20251021` | `data/youtube/` |
| `batch2` | `batch2_20261212` | `data/youtube_live_b2/`, `data/batch2_adsb/`, `out/batch2_*.json` |

Then rescore from the audio. This needs [ffmpeg](https://ffmpeg.org) (`brew install ffmpeg` on macOS).

```bash
uv run python -m experiments.run_all_reports --rebuild-passes   # unlocked passes
uv run python -m experiments.run_all_reports --rebuild-decoys   # wrong-time and wrong-place decoys
uv run python -m experiments.run_all_reports --rebuild-bandit   # 0-10 km tail wall and the two-site bandit comparison
uv run python -m experiments.fit_report_models                  # US flight counts and waiting times (needs data/conus)
```

`data/` and `out/batch2_*.json` are gitignored. The A2O sensor coordinates and the wildlife camera positions are
private, so do not commit them. The NYC railcam and Manhattan clip coordinates are public and are in
`earshot/datasets/nyc.py`.

## Layout

| Path | Contents |
|:--|:--|
| `earshot/core/` | audio decoding and spectrograms, ADS-B track loading, Doppler prediction, the match score |
| `earshot/search/` | Doppler event detector, tile voting, zooming bandit |
| `earshot/datasets/` | data loaders (adsb.lol, A2O, NYC), ground truth, Hugging Face sync |
| `experiments/` | the scripts behind the report (below) |
| `report/` | `earshot_final_report.tex`, `.pdf`, and `figs/` |
| `tables/`, `out/` | cached tables and results; see `tables/README.md` |
| `tests/` | tests for the decision code |
| `tools/yt_recorder/` | recorder we used to collect the YouTube live audio |

Scripts in `experiments/`. `run_all_reports.py` is the entry point.
- Scoring passes from audio: `export_v2_passes.py`, `refit_unlocked.py`, with helpers `locate_audio.py`, `dataset.py`, `bench.py`.
- Detection models: `fit_detection_models.py`, `verify_detection_checks.py`, `report_eval.py`, `fit_report_models.py`.
- Decision layer: `decision_layer.py`, `decision_rule.py`, `decision_power.py`, `decision_common.py`, `record_length.py`, `newsroom_sim.py`.
- Localization: `run_bandit_benchmark.py`, `run_tail_wall_10km.py`.
