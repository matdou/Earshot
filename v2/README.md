# Earshot v2

Clean, modular rebuild of the Doppler acoustic localization pipeline (zero legacy `earshot/` imports).

## Structure

- **`v2/core/`** — Pure, general library (4 small modules, zero dataset hardcoding):
  - `audio.py` — `ffmpeg` decode (`8 kHz` mono) + STFT log-power spectrogram
  - `tracks.py` — multi-day ADS-B parquet loader → local ENU tracks
  - `doppler.py` — exact retarded-time Doppler curve `r(t) = f_obs(t) / f0`
  - `score.py` — multi-core (`prange`) Numba `O(1)` prefix-sum local-contrast scanner
- **`v2/experiments/`** — NYC benchmarks, ablations, and Manhattan localization scripts:
  - `bench.py` — 285-pass NYC benchmark + slant-distance breakdown + closest misses
  - `ablate_bins.py` — 2D STFT bin-size ablation (`nperseg`, `nfft`, `hop`)
  - `scan_hour.py`, `comb_hour.py`, `spatial_comb.py`, `ablate_comb.py` — 1-hour blind & rigid-comb tests
  - `localize_2d.py` — 2D spatial localization around Spuyten Duyvil
  - `locate_audio.py`, `search_manhattan.py` — general CLI + whole-Manhattan 2-stage search
- **`v2_notes/NOTEBOOK.md`** — Chronological research notebook with all plots and timings.

## Quick Commands

```bash
uv run python -m v2.experiments.bench
uv run python -m v2.experiments.comb_hour --hour 0
uv run python -m v2.experiments.localize_2d --hour 0
uv run python -m v2.experiments.search_manhattan --audio "/Users/matdou/Downloads/3155 Broadway 4.m4a" --adsb data/youtube/adsb/adsb_20261107_nyc.parquet
```
