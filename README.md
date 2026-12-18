# Earshot

Acoustic verification and localization of outdoor audio recordings using public ADS-B aircraft flight tracks (Doppler pitch curves).

## Repository layout

- `earshot/core/` — core DSP, flight-track, Doppler physics, and Numba-accelerated match-scoring engine (~255 lines):
  - `audio.py` — audio decode (`8 kHz` mono) and STFT log-power spectrograms
  - `tracks.py` — multi-day ADS-B parquet loader to local ENU coordinates
  - `doppler.py` — retarded arrival time and Doppler frequency ratio prediction
  - `score.py` — Numba `@njit(parallel=True)` + `O(1)` frequency prefix-sum scanner
- `earshot/search/` — wide-area blind localization pipeline:
  - `detect.py` — Action 1: blind Doppler S-curve detector (audio only)
  - `vote.py` — Action 2: traffic-normalized sparse `2 km` tile voting over ADS-B
  - `bandit.py` — Action 3: hierarchical zooming bandit (Successive Halving & Top-K LUCB)
- `earshot/datasets/` — clean dataset definitions and loaders:
  - `a2o.py` — Australian Acoustic Observatory (A2O) API audio & ADS-B downloader
  - `nyc.py` — NYC YouTube railcam, team Manhattan clip, and US CONUS ADS-B paths & public coordinates
  - `adsblol.py` — streaming ADS-B.lol archive downloader
  - `gt.py` — optional post-hoc `<site>/gt.json` loader (kept outside `earshot/search/`)
  - `sync_hf.py` — 1-command sync from private Hugging Face dataset (`matdou/earshot-data`)
- `tools/yt_recorder/` — crash- and Wi-Fi-resilient parallel YouTube Live audio recorder
- `experiments/` — standalone evaluation, localization, ablation, and modeling scripts (`run_pipeline.py`, `ablate_bandit.py`, `ablate_zoom_params.py`, `run_a2o.py`, `report_eval.py`, `fit_report_models.py`, `search_manhattan.py`, etc.)
- `report/` — ORCS E4200 final report ([`earshot_final_report.pdf`](report/earshot_final_report.pdf), `earshot_final_report.tex`, `figs/`) by Mathis Doutre, Jules Charrier, and Pauline Arrighi
- `tables/` and `out/` — small derived tables and cached results (no audio, no private coordinates) used to reproduce every number and figure of the report
- `notes/` — chronological research notebook (`NOTEBOOK.md`)

*(The legacy v1 codebase is preserved on branch `legacy/v1-main`.)*

## Reproducing the final report

The report's numbers and figures come from the committed tables in `out/` and `tables/`, so no raw data is needed to rebuild them:

```bash
uv sync
uv run python -m experiments.run_all_reports --no-pdf        # ~1 min: recomputes stats, regenerates report/figs/
cd report && pdflatex earshot_final_report.tex && pdflatex earshot_final_report.tex
```

Re-running the underlying experiments needs the raw audio and ADS-B files (see `data/` setup below, from the private Hugging Face dataset):

```bash
uv run python -m experiments.run_all_reports --rebuild-passes   # re-score unlocked passes from audio
uv run python -m experiments.run_all_reports --rebuild-decoys   # wrong-time / wrong-place decoy passes
uv run python -m experiments.run_all_reports --rebuild-bandit   # 0-10 km tail wall + 2-site bandit shootout
```

`export_v2_passes.py` and `refit_unlocked.py` read two wildlife-cam landmark positions from `out/batch2_landmarks.json` (gitignored, shipped in the Hugging Face dataset); without it they skip those two sites.

## Local `data/` setup (gitignored)

Sync directly from the private Hugging Face dataset (`matdou/earshot-data`):

```bash
uv sync
uv run hf auth login   # use the team read-only HF token
uv run python -m earshot.datasets.sync_hf
```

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
├── youtube_live_b2/                # December 2026 live-stream batch (audio chunks + manifest.jsonl)
├── batch2_adsb/                    # adsb_*_batch2.parquet
├── manhattan/
│   ├── audio/manhattan_street.m4a  # team 20-min Manhattan street recording
│   └── adsb/adsb_20261107_nyc.parquet
└── conus/
    └── adsb_20250715_conus_low.parquet
```

> **Privacy rule:** Public and team-owned coordinates (NYC railcam, Manhattan clip) are committed in `earshot/datasets/nyc.py`. **A2O sensor coordinates (`data/a2o/private_sites.json`) are strictly private and must never be committed.**

## Quick start

```bash
# 1. Install dependencies & sync datasets from Hugging Face (matdou/earshot-data)
uv sync
uv run hf auth login                                  # paste team read-only HF token
uv run python -m earshot.datasets.sync_hf             # all datasets (~3.7 GB), or --only winterpark manhattan

# 2. Run wide-area blind localization pipeline & experiments
uv run python -m experiments.run_pipeline
uv run python -m experiments.ablate_bandit
uv run python -m experiments.run_a2o --site 137 --day 2025-07-15
uv run python -m experiments.search_manhattan
uv run python -m experiments.report_eval
uv run python -m experiments.fit_report_models
```
