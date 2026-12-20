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

`export_v2_passes.py` and `refit_unlocked.py` read two wildlife-cam landmark positions from `out/batch2_landmarks.json` (gitignored; `sync_hf --only batch2` downloads it); without it they skip those two sites.

## Data setup (private Hugging Face dataset)

All raw audio, ADS-B files and the private ground truth live in the private dataset `matdou/earshot-data` (~14 GB).
One command downloads them **and puts every file where the scripts read it** (nothing to move by hand):

```bash
uv sync
uv run hf auth login        # paste the Hugging Face token you were given (or: export HF_TOKEN=...)
uv run python -m earshot.datasets.sync_hf               # everything, or e.g. --only nyc batch2   (--list shows the keys)
```

| Key | Hugging Face folder | Lands in |
|:--|:--|:--|
| `winterpark` | `winterpark_20261202` | `data/winterpark/` |
| `wp_dec7` | `winterpark_20261207` | `data/youtube_live/winterpark_eagle_fl/` |
| `manhattan` | `manhattan_street_20261107` | `data/manhattan/` |
| `a2o` | `a2o` | `data/a2o/` (includes the private `private_sites.json`) |
| `conus` | `conus_adsb` | `data/conus/` |
| `nyc` | `nyc_railcam_20251021` | `data/youtube/` (railcam audio, ADS-B, clocks) |
| `batch2` | `batch2_20261212` | `data/youtube_live_b2/` (recordings), `data/batch2_adsb/`, and `out/batch2_*.json` (private ground truth) |

`data/` and `out/batch2_*.json` are gitignored. Never commit them: the A2O sensor coordinates and the wildlife-cam
positions are private. Public coordinates (NYC railcam, Manhattan clip) are in `earshot/datasets/nyc.py`.

## Quick start

```bash
# 1. Install dependencies & sync datasets from Hugging Face (matdou/earshot-data)
uv sync
uv run hf auth login                                  # paste the HF token
uv run python -m earshot.datasets.sync_hf             # all datasets (~14 GB), or --only nyc manhattan

# 2. Run wide-area blind localization pipeline & experiments
uv run python -m experiments.run_pipeline
uv run python -m experiments.ablate_bandit
uv run python -m experiments.run_a2o --site 137 --day 2025-07-15
uv run python -m experiments.search_manhattan
uv run python -m experiments.report_eval
uv run python -m experiments.fit_report_models
```
