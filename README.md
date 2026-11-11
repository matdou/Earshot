# Earshot

Locate where (and when) an outdoor recording was made, from the Doppler curves of aircraft in it,
matched against archived ADS-B flight tracks.

Status: research prototype. See `docs/feasibility.md` for what works, what does not, and the numbers.
The research plan is `docs/plan.md`.

## Quick start

```bash
pip install numpy scipy pandas pyarrow matplotlib soundfile pillow scikit-learn pytest

# 1. one day of ADS-B (adsb.lol, any day since 2023), cut to a region; ~4 GB download
scripts/history/fetch_adsblol_day.sh 2026.09.08 40.2,41.6,-74.7,-72.3 data/adsb_20260908_nyc.parquet 25000

# 2. everything else in one command: spectrogram, flyby events, loudness, blind place + time search
python scripts/history/run_pipeline.py recording.m4a data/adsb_20260908_nyc.parquet \
    --center 40.85 -73.5 --half-km 75 --t-from <unix> --t-to <unix> --out results/myrun
```

The result line gives the best location, start time, and a calibrated verdict
(`located` p < 0.05, `ambiguous`, or `no match`).

## How it works

1. **Audio** (`earshot/audio.py`): whitened 40–450 Hz spectrogram.
2. **Events** (`earshot/events.py`): Doppler sweeps of propeller aircraft and helicopters.
3. **Traffic** (`earshot/adsb.py`, `earshot/traffic.py`, `earshot/terrain.py`): flight tracks in a local
   frame, with an engine-class filter and ground elevation.
4. **Physics** (`earshot/physics.py`): exact retarded-time Doppler on real trajectories, with wind.
5. **Search** (`scripts/history/blind_time_search.py`): event pairs are joined to flight pairs, which gives
   candidate (place, start) pairs. These are scored cheaply, screened, refined, and scored with every
   piece of evidence:
   - Doppler fit (`earshot/search.py`);
   - jet loudness timing (`earshot/loudness.py`);
   - silence where loud props should be heard;
   - faint extra flybys found along predicted curves (`earshot/trackscore.py`).
6. **Verdict** (`earshot/verdict.py`): the winner's lead compared with the score tail of wrong candidates.

All thresholds live in `earshot/config.py` or in script arguments.

## Timings, repeat runs and profiling

`scripts/history/run_pipeline.py`, `scripts/history/blind_time_search.py` and `scripts/tbd_search.py` print progress and
write `OUT/timings.json` after each completed stage. Each entry reports wall
seconds and whether the stage ran, was cached, or failed. Search progress is
visible when launched through the pipeline.

Repeat the same command with the same `--out` directory to resume. Search
checkpoints cover prepared tracks, closest-approach tables, event-pair scores,
candidate screening and candidate refinement. An interrupted stage runs again;
completed stages are reused. Add `--no-cache` to recompute for comparison.
The event-based search checkpoints initial scoring every 10,000 candidates;
`--score-batch-size` changes that interval without dropping candidates.
Checkpoints are stored in `OUT/.cache/` and can be removed to reclaim disk space.
Use a separate output directory for simultaneous runs.

Cache keys include input content hashes, parameters, Python/numerical-library
versions, and source hashes for `earshot/` and `scripts/`. Changing code
conservatively invalidates all computation checkpoints. Pipeline audio features
remain reusable when only the search window changes. Existing output files
without a matching checkpoint are regenerated; modified output files are detected.
Local checkpoints use pickle and should only be loaded from directories you control.

The flight fetcher now obtains the actual archive-part list from the GitHub release,
verifies completed downloads by SHA-256, and caches regional extraction. It writes
timings under `OUT.parquet.work/timings.json`. Failed transfers are not treated as
complete archives. Use `--refresh` to fetch the release and archives again.
Old downloads without completion receipts are fetched once by the new downloader.
Activate the Python environment first, or set `PYTHON=.venv/bin/python` when using
the shell wrapper.

For a small repeatable benchmark, requiring no downloads:

```bash
python scripts/history/benchmark_search.py --out data/performance/run1 --search
```

This creates five minutes of synthetic spectral data with two flights, profiles
seven candidate scores, and runs both search CLIs twice on an 8 km box and a
20-second start window. Use a new output directory for cold/warm comparisons.
It writes `benchmark.json`, `profile.txt`, and `score.prof`. These are performance
and numerical checks, not a real-world accuracy benchmark. No search thresholds
or shortlist sizes were reduced in the production defaults.

Measured changes and limitations are in [the performance report](results/performance/REPORT.md).

## Experiments

| Script | Question |
|---|---|
| `e1_identifiability.py` | how precise can one flyby be (Cramér–Rao) |
| `e2_real_traffic.py` | how often a random US spot hears usable flybys, and is located (simulated audio) |
| `e3_real_audio.py`, `e4_codecs.py` | can tones be measured in real aircraft audio; do codecs remove them |
| `audit_flights.py`, `jet_loudness.py` | which aircraft are audible in a real recording |
| `gt_aerosonic.py`, `gt_tailor.py` | predicted against real curves on ground truth |
| `e5_blind_synthetic.py` | blind tests of the full pipeline on synthetic recordings |
| `negatives.py` | the same pipeline on recordings with no right answer (false "located" rate) |
| `rerun_evals.sh TAG` | all of the above for the current code; run it again after a crash to resume |
| `explain.py` | why one (place, start) beats another: per-flight score terms, unexplained sweeps, figure |
| `progress.py` | stage and % of each running search (`watch -n 30 python scripts/progress.py`) |

## Figures

Every figure is saved with the data it shows, so its look can change without recomputing: `NAME.png`, the
numbers in `NAME.json`, and everything drawn in `NAME_plot.npz` (committed; `results/**/*_plot.npz` is not
ignored). Redraw, e.g. `python scripts/plot_explain.py results/explain/denver_truth_vs_old_winner_plot.npz
--out new.png --cmap viridis --width 12`.

## Tests

```bash
python -m pytest -q tests
```
