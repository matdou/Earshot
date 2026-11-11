# README Verification on Clean Environment (Task T24)

This document records the step-by-step reproduction of the repository's setup and quick start workflow on a fresh clone and clean environment, following the instructions in `README.md`.

## 1. Environment & Setup

- **Platform:** macOS (Darwin arm64)
- **Python:** Python 3.14 / 3.12 (clean virtual environment created with `python3 -m venv .venv_clean`)
- **Git Commit:** `0757fe3` (`origin/claude/keen-johnson-npwf7r`)

---

## 2. Findings & Unclear / Failing Steps

### Finding 1: System Prerequisite `ffmpeg` Missing from Documentation
- **Observation:** Audio decoding in `earshot.audio` (`decode()` and `from_file()`) invokes `ffmpeg` via `subprocess.run(["ffmpeg", ...])` to resample and extract mono float32 PCM.
- **Issue:** The original README did not list `ffmpeg` as a system requirement. On a clean machine without `ffmpeg`, audio processing fails immediately with:
  ```text
  FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'
  ```
- **Resolution:** Explicitly document `ffmpeg` system package prerequisite (`brew install ffmpeg` on macOS, `apt install ffmpeg` on Debian/Ubuntu).

### Finding 2: Missing Virtual Environment Guidance
- **Observation:** The original README instructed:
  ```bash
  pip install numpy scipy pandas pyarrow matplotlib soundfile pillow scikit-learn pytest
  ```
- **Issue:** On modern Linux and macOS environments following PEP 668, running `pip install` without an activated virtual environment aborts with `error: externally-managed-environment`.
- **Resolution:** Document standard virtual environment creation (`python3 -m venv .venv && source .venv/bin/activate`).

### Finding 3: Obsolete Pipeline Script & Outdated Command-Line Usage
- **Observation:** The original Quick Start section showed:
  ```bash
  python scripts/run_pipeline.py recording.m4a data/adsb_20260908_nyc.parquet \
      --center 40.85 -73.5 --half-km 75 --t-from <unix> --t-to <unix> --out results/myrun
  ```
- **Issue:**
  1. `run_pipeline.py` is the legacy v1/v2 pipeline script, not the frozen v6.2 entrypoint.
  2. The input audio `recording.m4a` was referenced without providing it or explaining how to generate or obtain a sample recording.
  3. The current unified entrypoint is `python -m earshot verify` and `python -m earshot locate` (implemented in `earshot/cli.py`).
- **Resolution:** Update the Quick Start to document `python -m earshot verify` and `python -m earshot locate`, explaining required arguments (`--lat`, `--lon`, `--time`, `--pos-tol`, `--time-tol`, `--near`, `--radius-km`).

### Finding 4: Re-rendering Synthetic Cases Requires Undocumented AeroSonicDB Data
- **Observation:** Audio files (`.wav`) and arrays (`.npz`) are not committed to git (gitignored). To test the pipeline on the committed evaluation ground-truth cases (`results/e5c/case*.json`), users must run `scripts/render_e5_cases.py`.
- **Issue:** When running:
  ```bash
  python scripts/render_e5_cases.py data/adsb_20250715_conus_low.parquet results/e5c --cases 1 --first 0
  ```
  `scripts/synth_recording.py` searches for background audio clips in `data/aerosonicdb/audio/0/*.wav`. On a clean clone, `data/aerosonicdb/` is absent, causing `len(clips) == 0` and crashing with:
  ```text
  File ".../synth_recording.py", line 48, in background
    y, fs = sf.read(clips[rng.integers(len(clips))], dtype="float64")
  ValueError: high <= 0
  ```
  The README did not mention AeroSonicDB or where to obtain the background clips.
- **Resolution:** Document the Zenodo source and extraction commands for the AeroSonicDB background clips in the README:
  ```bash
  mkdir -p data/aerosonicdb
  curl -L -o data/aerosonicdb/audio.zip https://zenodo.org/api/records/10215080/files/audio.zip/content
  unzip -q 'audio/0/*' -d data/aerosonicdb
  rm data/aerosonicdb/audio.zip
  ```

### Finding 5: Test Suite Dependency on Rendered Cases
- **Observation:** Running `python -m pytest -q tests` on a freshly cloned repository produced 3 test failures:
  ```text
  FAILED tests/test_case_report.py::test_resolve_case_inputs_positive - FileNotFoundError: Could not locate spec.npz for results/e5c/case005_denver
  FAILED tests/test_case_report.py::test_resolve_case_inputs_negative - FileNotFoundError: Could not locate spec.npz for results/negatives/synth_wrong_time_case002_dallas
  FAILED tests/test_case_report.py::test_build_markdown_report - FileNotFoundError: Could not locate spec.npz for results/e5c/case005_denver
  ```
- **Issue:** `tests/test_case_report.py` tests report generation on actual case files, expecting `spec.npz` to exist.
- **Resolution:** After rendering cases using `scripts/render_e5_cases.py` (specifically covering `case002_dallas` and `case005_denver`), all tests pass (81/81 passed). Document this prerequisite in the Tests section.

---

## 3. End-to-End Execution Transcript

### Step 3.1: Environment Initialization & Package Installation
```bash
git clone https://github.com/matdou/Earshot.git earshot_fresh
cd earshot_fresh
python3 -m venv .venv_clean
source .venv_clean/bin/activate
pip install numpy scipy pandas pyarrow matplotlib soundfile pillow scikit-learn pytest
```
Output:
```text
Successfully installed cffi-2.1.1 cloudpickle-3.1.2 contourpy-1.4.0 cycler-0.12.1 fonttools-4.68.0 iniconfig-2.3.1 joblib-1.6.0 kiwisolver-1.5.1 matplotlib-3.11.2 narwhals-2.28.0 numpy-2.5.4 packaging-26.3 pandas-3.1.1 pillow-13.0.0 pluggy-1.7.0 pyarrow-26.0.1 pycparser-3.12 pygments-2.21.0 pyparsing-3.3.3 pytest-9.2.0 python-dateutil-4.0.0 scikit-learn-1.9.1 scipy-1.18.1 soundfile-0.14.0 threadpoolctl-3.8.0 typing-extensions-4.16.0 tzdata-2026.6
```

### Step 3.2: Re-render Test Case 000 (Centre Island, NY)
With AeroSonicDB background audio placed in `data/aerosonicdb/audio/0/` and ADS-B data for `2025-07-15`:
```bash
python scripts/render_e5_cases.py data/adsb_20250715_conus_low.parquet results/e5c --cases 1 --first 0
```
Output:
```text
{"case": 0, "region": "centre_island_ny", "matches_committed": true, "n_tonal": 2, "n_jets": 23}
```
Resulting artifacts:
- `results/e5c/case000_centre_island_ny.wav` (28.8 MB)
- `results/e5c/case000_centre_island_ny/spec.npz` (22.0 MB)
- `results/e5c/case000_centre_island_ny/loudness.npz` (58.4 kB)

### Step 3.3: Verify Mode End-to-End
Command:
```bash
python -m earshot verify results/e5c/case000_centre_island_ny.wav data/adsb_20250715_conus_low.parquet \
    --lat 40.82247 --lon -73.59838 --time 1752603468 --pos-tol 250 --time-tol 5
```
Output:
```text
SUPPORTED: the recording fits this place and time.
  claim: 40.82247, -73.59838, start 2025-07-15 18:17:48 UTC  (best fit 224 m and +2 s from it, 105 positions and starts tried)
  chance that a wrong place or time fits this well: 1 in 263,006,081 (p = 3.8e-09, score 24.0)
  propeller aircraft and helicopters heard where predicted: 0; predicted but not heard: 1; loudness peaks matched to jets: 14 (of 26 jets passing)
```
Result: True claim supported with high confidence ($p = 3.8 \times 10^{-9}$).

### Step 3.4: Locate Mode End-to-End (Timestamp Mode)
Command:
```bash
python -m earshot locate results/e5c/case000_centre_island_ny.wav data/adsb_20250715_conus_low.parquet \
    --near 40.85 -73.5 --radius-km 30 --time 1752603468 --time-tol 5
```
Output:
```text
[done] fingerprint inputs and code: 0.639s
[run] ground elevation
[done] ground elevation: 0.299s
[run] acoustic map
[done] acoustic map: 1.349s
[run] prepare flight tracks
[done] prepare flight tracks: 1.707s
[run] prop closest approach table
[done] prop closest approach table: 0.372s
[run] jet closest approach table
[done] jet closest approach table: 0.427s
[run] shortlist proxy
[done] shortlist proxy: 12.045s
191 props, 148 jets, 14641 cells x 2 starts; proxy done 17s
[run] chance rate of this recording
[done] chance rate of this recording: 28.034s
chance rate of one test by range (upper 95 %): 0.73% (3/2016)  0.81% (11/3348)  0.30% (1/3762)  0.22% (0/4221)  0.23% (0/3960)
...
[done] refine candidate 100/100: 0.043s

RESULT 40.81987, -73.59927  start 1752603470  verdict located (p = 0.000, lead 17.0)  [210s]

LOCATED
  best place 40.81987, -73.59927   start 2025-07-15 18:17:50 UTC
  chance that a wrong answer scores this high anywhere in the search: 1 in 876,524 (score 24.2, needed 13.5; 3.7e+04 hypotheses)
  lead over the next distinct place: 17.0 (needs 2.9)
  propeller aircraft and helicopters heard where predicted: 0; predicted but not heard: 1; loudness peaks matched to jets: 14 (of 26 jets passing)
  details: results/locate/search/tbd.json
```
Result: Successfully located at `40.81987, -73.59927`, `1752603470` (~290 m position error, 2 s start offset) with verdict `LOCATED` ($p = 1.1 \times 10^{-6}$).

### Step 3.5: Synthetic Search Benchmark
Command:
```bash
python scripts/benchmark_search.py --out data/performance/run1 --search
```
Output:
- Profiles 7 synthetic candidate scores in 0.067s.
- Evaluates search routines on synthetic data.
- Writes `data/performance/run1/benchmark.json`, `profile.txt`, and `score.prof`.
- Exited with code 0.

---

## 4. Summary of Changes Applied to README.md

1. **Prerequisites & Setup:** Added system requirement for `ffmpeg` and documented `.venv` environment setup.
2. **ADS-B Fetching:** Clarified usage of `fetch_adsblol_day.py` and `fetch_adsblol_day.sh` for downloading and extracting regional bounding boxes.
3. **Synthetic Case Reproduction:** Added step-by-step instructions on fetching AeroSonicDB background clips and running `render_e5_cases.py`.
4. **Command-Line Interface:** Updated Quick Start with `python -m earshot verify` and `python -m earshot locate` (both timestamp-guided and blind window modes).
5. **Testing Guidance:** Explained that tests depending on synthetic audio require `scripts/render_e5_cases.py` to be run first.
