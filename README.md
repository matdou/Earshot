# Earshot

Locate where (and when) an outdoor recording was made, from the Doppler curves of aircraft in it,
matched against archived ADS-B flight tracks.

Status: research prototype. See `docs/feasibility.md` for what works, what does not, and the numbers.
The research plan is `docs/plan.md`.

## Installation

System prerequisite: `ffmpeg` (required for decoding audio files to float32 PCM).
- macOS: `brew install ffmpeg`
- Debian/Ubuntu: `sudo apt install ffmpeg`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy pandas pyarrow matplotlib soundfile pillow scikit-learn pytest
```

## Quick start

The method is frozen at v6.2 and accessed through a single command-line interface (`python -m earshot verify | locate`).

### 1. Download ADS-B flight tracks

Download and extract one day of ADS-B data (adsb.lol archives, any day since 2023) cut to a regional bounding box:

```bash
# Example: 2025-07-15 for the NYC / Long Island region (lat_min,lat_max,lon_min,lon_max)
python scripts/fetch_adsblol_day.py 2025.07.15 40.2,41.6,-74.7,-72.3 data/adsb_20250715_nyc.parquet 25000
```

Alternatively, use `scripts/fetch_adsblol_day.sh 2025.07.15 40.2,41.6,-74.7,-72.3 data/adsb_20250715_nyc.parquet 25000` with the project environment activated.

### 2. Render or prepare a recording

Audio recordings (`.wav`, `.m4a`) or directories holding precomputed `spec.npz` and `loudness.npz` can be used.

To re-render one of the committed synthetic test cases from ground truth (`results/e5c/case*.json`):
```bash
# Download background audio clips (AeroSonicDB, Zenodo record 10215080)
mkdir -p data/aerosonicdb
curl -L -o data/aerosonicdb/audio.zip https://zenodo.org/api/records/10215080/files/audio.zip/content
unzip -q 'audio/0/*' -d data/aerosonicdb && rm data/aerosonicdb/audio.zip

# Render case 0 (Centre Island, NY)
python scripts/render_e5_cases.py data/adsb_20250715_nyc.parquet results/e5c --cases 1 --first 0
```

### 3. Verify a claimed location and time

Test whether the audio supports, contradicts, or leaves undetermined a claimed place and start time:

```bash
python -m earshot verify results/e5c/case000_centre_island_ny.wav data/adsb_20250715_nyc.parquet \
    --lat 40.82247 --lon -73.59838 --time 1752603468 --pos-tol 250 --time-tol 5
```

The output gives the verdict (`SUPPORTED`, `CONTRADICTED`, `UNDETERMINED`), the calibrated p-value, and matched aircraft.

### 4. Locate an unknown recording

Where was it recorded? Search within a region around a nominal point:

```bash
# Search using the file's timestamp (phone clock known within ±5 s)
python -m earshot locate results/e5c/case000_centre_island_ny.wav data/adsb_20250715_nyc.parquet \
    --near 40.85 -73.5 --radius-km 30 --time 1752603468 --time-tol 5

# Or blind time search over an interval
python -m earshot locate results/e5c/case000_centre_island_ny.wav data/adsb_20250715_nyc.parquet \
    --near 40.85 -73.5 --radius-km 30 --from 1752599868 --to 1752607068
```

The result gives the estimated coordinates, start time, margin, and calibrated verdict (`LOCATED` $p < 0.05$, `AMBIGUOUS`, or `NO MATCH`).

## How it works

1. **Audio** (`earshot/audio.py`): whitened 40–450 Hz spectrogram and broadband loudness envelopes (`earshot/loudness.py`).
2. **Traffic & Terrain** (`earshot/adsb.py`, `earshot/terrain.py`): flight tracks in a local tangent frame, with an engine-class filter and ground elevation.
3. **Physics** (`earshot/physics.py`): retarded-time Doppler curves on real 4D trajectories, accounting for sound speed and wind.
4. **Search** (`earshot/locate.py`, `earshot/evidence.py`): two-stage search over spatial grid cells and start times:
   - Coarse Doppler curve proxy to shortlist candidate (place, start) pairs;
   - Full likelihood evaluation combining:
     - Propeller and helicopter Doppler fit (`earshot/evidence.py`);
     - Jet broadband loudness peak timing (`earshot/loudness.py`);
     - Silence penalties where loud propeller passes should have been heard;
     - Faint flybys detected along predicted curves (`earshot/trackscore.py`).
5. **Verdict** (`earshot/verdict.py`): extreme-value calibrated probability bounding the chance of a false match over the tried hypotheses.

All thresholds live in `earshot/config.py` or command-line arguments.

## Timings, repeat runs and profiling

`python -m earshot locate` and `earshot/cli.py` print progress across search stages and
write `OUT/search/timings.json` and `tbd.json`. Each entry reports wall
seconds and whether the stage ran, was cached, or failed. Search progress is
visible on the terminal.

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

*Note:* Case report tests (`test_case_report.py`) expect synthetic test audio and spectrograms to be rendered first. On a fresh clone, run `python scripts/render_e5_cases.py data/adsb_20250715_nyc.parquet results/e5c --cases 10` before running the full test suite.
