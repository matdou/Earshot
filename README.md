# Earshot

Locate where (and when) an outdoor recording was made, from the Doppler curves of aircraft in it,
matched against archived ADS-B flight tracks.

Status: research prototype. See `docs/feasibility.md` for what works, what does not, and the numbers.
The research plan is `docs/plan.md`.

## Quick start

```bash
pip install numpy scipy pandas pyarrow matplotlib soundfile pillow scikit-learn pytest

# 1. one day of ADS-B (adsb.lol, any day since 2023), cut to a region; ~4 GB download
scripts/fetch_adsblol_day.sh 2026.09.08 40.2,41.6,-74.7,-72.3 data/adsb_20260908_nyc.parquet 25000

# 2. spectrogram and broadband loudness peaks
mkdir -p results/myrun
python -c "from earshot.audio import decode, from_file; from earshot.loudness import Loudness; from_file('recording.m4a').save('results/myrun/spec.npz'); Loudness.from_audio(decode('recording.m4a', 8000), 8000).save('results/myrun/loudness.npz')"

# 3. event-free blind place + time search and calibrated verdict
python scripts/tbd_search.py results/myrun/spec.npz results/myrun/loudness.npz data/adsb_20260908_nyc.parquet \
    --center 40.85 -73.5 --half-km 75 --t-from <unix> --t-to <unix> --dur 3600 --out results/myrun
```

The result line gives the best location, start time, and a calibrated verdict
(`located` p < 0.05, `ambiguous`, or `no match`).

## How it works

Main path: **audio** → **spectrogram + loudness** → **`scripts/tbd_search.py`** → **verdict**.

1. **Audio** (`earshot/audio.py`, `earshot/loudness.py`): whitened 40–450 Hz spectrogram (`spec.npz`) and
   300 Hz–3 kHz broadband loudness peaks (`loudness.npz`).
2. **Traffic** (`earshot/adsb.py`, `earshot/traffic.py`, `earshot/terrain.py`): flight tracks in a local
   frame, with an engine-class filter and ground elevation.
3. **Physics** (`earshot/physics.py`): exact retarded-time Doppler on real trajectories, with wind.
4. **Search** (`scripts/tbd_search.py`, `earshot/trackscore.py`, `earshot/loudness.py`): event-free
   track-before-detect search. A flyby curve-template map builds a cheap shortlist over all (cell, start)
   pairs; top distinct candidates are scored with spatial-contrast likelihood ratios along predicted
   propeller/rotor curves and jet loudness-peak timing, then refined with a local search.
5. **Verdict** (`earshot/verdict.py`): the winner's lead compared with the score tail of other locally
   searched candidates.
6. **Evaluation** (`scripts/benchmark.py`, `scripts/negatives.py`, `scripts/e5_blind_synthetic.py`):
   stage-by-stage diagnostic benchmark (scoring, shortlist survival, verification, pipeline refinement),
   full-pipeline negative calibration, and end-to-end blind synthetic batch tests.

The earlier event-detection search path (`earshot/events.py`, `earshot/search.py`) and one-off rescoring
scripts live under `scripts/legacy/`. All thresholds live in `earshot/config.py` or in script arguments.

## Timings, repeat runs and profiling

`scripts/tbd_search.py` (as well as `scripts/legacy/run_pipeline.py` and `scripts/legacy/blind_time_search.py`)
prints progress and writes `OUT/timings.json` after each completed stage. Each entry reports wall
seconds and whether the stage ran, was cached, or failed. Search progress is
visible when launched through the pipeline.

Repeat the same command with the same `--out` directory to resume. Search
checkpoints cover prepared tracks, closest-approach tables, shortlist proxies,
candidate scoring and candidate refinement. An interrupted stage runs again;
completed stages are reused. Add `--no-cache` to recompute for comparison.
The legacy event-based search checkpoints initial scoring every 10,000 candidates;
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
python scripts/benchmark_search.py --out data/performance/run1 --search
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
| `benchmark.py` | stage-by-stage diagnostic benchmark (scoring, shortlist, verification, local search) |
| `negatives.py` | full-pipeline negative runs (wrong time, wrong region, no-aircraft audio) |
| `e5_blind_synthetic.py` | blind tests of the full pipeline on synthetic recordings |

## Tests

```bash
python -m pytest -q tests
```
