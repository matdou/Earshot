# Earshot

Acoustic verification and localization of outdoor audio recordings using public ADS-B aircraft flight tracks (Doppler pitch curves).

## Repository layout

- `earshot/core/` — core DSP, flight-track, Doppler physics, and Numba-accelerated match-scoring engine (~255 lines):
  - `audio.py` — audio decode (`8 kHz` mono) and STFT log-power spectrograms
  - `tracks.py` — multi-day ADS-B parquet loader to local ENU coordinates
  - `doppler.py` — retarded arrival time and Doppler frequency ratio prediction
  - `score.py` — Numba `@njit(parallel=True)` + `O(1)` frequency prefix-sum scanner
- `earshot/datasets/` — clean dataset definitions and loaders:
  - `a2o.py` — Australian Acoustic Observatory (A2O) API audio & ADS-B downloader
  - `nyc.py` — NYC YouTube railcam, team Manhattan clip, and US CONUS ADS-B paths & public coordinates
- `experiments/` — standalone evaluation, localization, and modeling scripts (`run_a2o.py`, `report_eval.py`, `fit_report_models.py`, `search_manhattan.py`, `locate_audio.py`, etc.)
- `report/` — ORCS E4200 progress report ([`progress_report.pdf`](report/progress_report.pdf), `progress_report.md`, `figures/`) by Mathis Doutre, Jules Charrier, and Pauline Arrighi
- `notes/` — chronological research notebook (`NOTEBOOK.md`)

*(The legacy v1 codebase is preserved on branch `legacy/v1-main`.)*

## Local `data/` setup (gitignored)

All audio and ADS-B files live under `data/`, which is ignored by Git:

```text
data/
├── a2o/
│   ├── private_sites.json          # PRIVATE — never commit; ask Mathis for this file
│   ├── audio/                      # auto-downloaded by earshot/datasets/a2o.py
│   └── adsb/                       # auto-downloaded by earshot/datasets/a2o.py
├── youtube/                        # extract shared youtube.zip here
│   ├── audio/                      # e.g. 81zxtE82Eik.opus
│   ├── adsb/                       # adsb_20251021_nyc.parquet, adsb_20251022_nyc.parquet
│   ├── clocks.csv
│   └── contrast_passes.csv
├── manhattan/
│   ├── audio/manhattan_street.m4a  # team 20-min Manhattan street recording
│   └── adsb/adsb_20261107_nyc.parquet
└── conus/
    └── adsb_20250715_conus_low.parquet
```

> **Privacy rule:** Public and team-owned coordinates (NYC railcam, Manhattan clip) are committed in `earshot/datasets/nyc.py`. **A2O sensor coordinates (`data/a2o/private_sites.json`) are strictly private and must never be committed.**

## Quick start

```bash
uv sync
uv run python -m experiments.run_a2o --site 137 --day 2025-07-15
uv run python -m experiments.search_manhattan
uv run python -m experiments.report_eval
uv run python -m experiments.fit_report_models
```
