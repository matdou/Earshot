# Result File Schemas

This document defines the schema, data types, units, and semantics for all persistent result files written by the Earshot pipeline, alongside their historical versions and the scripts responsible for producing them.

Schema validation is implemented in plain Python in [`earshot/schemas.py`](file:///Users/matdou/earshot/earshot/schemas.py) and enforced by [`tests/test_schemas.py`](file:///Users/matdou/earshot/tests/test_schemas.py).

---

## 1. `tbd.json` (Full Search Result and Verdict)

Written by [`earshot/locate.py`](file:///Users/matdou/earshot/earshot/locate.py) (`python -m earshot locate`) and [`scripts/tbd_search.py`](file:///Users/matdou/earshot/scripts/tbd_search.py).

The file stores the complete outcome of a blind or guided spatio-temporal search over acoustic recordings, including the top candidate, runner-up margins, statistical significance bounds, and the list of evaluated candidates.

### File Versions
- **`v6_bound` (Current, v6+)**: Uses union bounds over independent acoustic hypothesis cells (`n_hypotheses`, `threshold`, `p_chance`, `p_strict`, `timings`).
- **`legacy_tail` (v1-v4)**: Historical version using exponential tail fitting (`tail_rate`) from null background simulations.

### Schema Table

| Field | Type | Units | Version | Description |
| :--- | :--- | :--- | :--- | :--- |
| `verdict` | string | - | All | Classification verdict: `"found"`, `"ambiguous"`, or `"no_match"`. |
| `p_value` | float | [0, 1] | All | False-alarm probability of the winning candidate under the null traffic distribution. |
| `margin` | float | points | All | Score difference between the top candidate and the runner-up: $s_1 - s_2$. |
| `runtime_s` | float | seconds | All | Total execution runtime of the search pipeline. |
| `best` | object | - | All | Parameters and evidence breakdown for the top-scoring candidate (see sub-table below). |
| `all` | array[object] | - | All | List of top evaluated / refined candidates (each conforming to candidate schema). |
| `threshold` | float | points | v6+ | Score threshold required to declare a `"found"` verdict at current hypothesis count. |
| `threshold_strict` | float | points | v6+ | Conservative score threshold required for high-confidence strict verdict. |
| `n_hypotheses` | integer | count | v6+ | Effective number of independent spatio-temporal candidate cells searched. |
| `n_reachable` | integer | count | v6+ | Number of physical candidate cells within speed-of-sound / flight reachability bounds. |
| `p_chance` | object | - | v6+ | Breakdown of chance match probabilities per aircraft class (e.g., table of Poisson odds). |
| `p_strict` | float | [0, 1] | v6+ | Conservative p-value bound derived from worst-case hypothesis volume. |
| `p_tail_v5` | float | [0, 1] | v6+ | Tail probability under the v5 extreme-value fit (maintained for backwards comparison). |
| `posterior` | float | [0, 1] | v6+ | Empirical posterior probability that the winning location is physically correct. |
| `timings` | object | - | v6+ | Per-stage elapsed time dictionary (maps stage names to float seconds). |
| `tail_rate` | float | 1 / points | Legacy | Exponential decay parameter $\lambda$ fitted to background null distribution scores. |

### Candidate Object Sub-Table (`best` and elements of `all`)

| Field | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `score` | float | log-likelihood points | Total log-likelihood score combining tonal spatial contrast, jet loudness, and penalty terms. |
| `proxy` | float | points | Coarse shortlist proxy score computed during rapid Stage 2 screening. |
| `probe` | float | points | Fine grid probe score prior to local continuous optimization. |
| `refined` | boolean | - | True if candidate coordinates were refined using continuous local Nelder-Mead search. |
| `lat` | float | degrees North | Estimated WGS84 latitude of the acoustic recorder. |
| `lon` | float | degrees East | Estimated WGS84 longitude of the acoustic recorder. |
| `start` | float | seconds (Unix UTC) | Estimated recording start time. |
| `found` | array[string] | - | List of audible aircraft flybys matched to acoustic evidence (e.g., `"C152@675m z4.2"`). |
| `missed` | integer | count | Count of expected audible aircraft flybys whose predicted curves had no acoustic counterpart. |
| `shadowed` | integer | count | Count of expected flybys temporally shadowed by a significantly louder aircraft. |
| `jets` | string | ratio | Jet detections format: `"detected_points / total_expected_passes"`. |
| `loudness` | float | points | Jet point-process loudness likelihood ratio contribution. |
| `err_m` | float \| null | meters | Distance to ground truth location (present during validation and synthetic benchmarks). |
| `start_err_s` | float \| null | seconds | Difference between estimated start and ground truth start (validation only). |

---

## 2. `cases.jsonl` (Batch Evaluation and Synthesis Manifests)

Written by [`scripts/e5_blind_synthetic.py`](file:///Users/matdou/earshot/scripts/e5_blind_synthetic.py) and batch evaluation runners (e.g. `scripts/rerun_evals.sh`).

Files formatted with `.jsonl` contain one JSON object per line. The Earshot repository uses two distinct line schemas depending on whether the file records search evaluations or synthetic case manifests:

### Schema A: `eval_result` (`cases.jsonl`, `cases_dense_*.jsonl`)

Records the outcome of running the localization pipeline across a suite of test cases.

| Field | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `case` | string | - | Unique case identifier (e.g., `"case004_chicago"`). |
| `region` | string | - | Geographic region identifier matching `REGIONS` in `earshot/traffic.py`. |
| `lat` | float | degrees North | Ground truth recorder latitude. |
| `lon` | float | degrees East | Ground truth recorder longitude. |
| `start` | float | seconds (Unix UTC) | Ground truth recording start time. |
| `verdict` | string | - | Pipeline verdict: `"found"`, `"ambiguous"`, or `"no_match"`. |
| `p` | float | [0, 1] | False-alarm p-value of the winner. |
| `err_m` | float \| null | meters | Spatial error between winning candidate and true recorder coordinates. |
| `start_err_s` | float \| null | seconds | Temporal error between estimated start time and true start time. |
| `n_tonal` | integer | count | Number of propeller / tonal aircraft passing within search radius during the window. |
| `n_jets` | integer | count | Number of jet aircraft passing within search radius during the window. |
| `tonal_within_2km` | integer | count | Number of propeller aircraft passing within 2.0 km slant range of truth. |

### Schema B: `render_manifest` (`cases_rendered.jsonl`)

Records the physical ground truth and environmental metadata when synthetic audio cases are rendered.

| Field | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `case` | string | - | Unique case identifier (e.g., `"case010_centre_island_ny"`). |
| `region` | string | - | Geographic region identifier. |
| `date` | string | YYYY-MM-DD | Date of traffic and atmospheric conditions. |
| `season` | string | - | Atmospheric season: `"summer"` or `"winter"`. |
| `lat` | float | degrees North | Ground truth recorder latitude. |
| `lon` | float | degrees East | Ground truth recorder longitude. |
| `ground_m` | float | meters MSL | Ground elevation of the recorder location above sea level. |
| `start` | float | seconds (Unix UTC) | Ground truth recording start time. |
| `props_within_2_5km`| integer | count | Number of propeller aircraft within 2.5 km slant range. |
| `tonal_within_2km` | integer | count | Number of propeller aircraft within 2.0 km slant range. |
| `n_tonal` | integer | count | Total propeller aircraft in the regional bounding box. |
| `n_jets` | integer | count | Total jet aircraft in the regional bounding box. |

---

## 3. `negatives_*.json` (Null Hypothesis Calibration Runs)

Written by [`scripts/negatives.py`](file:///Users/matdou/earshot/scripts/negatives.py).

Stores the results of running blind searches against negative controls (recording paired with wrong day's ADS-B, wrong geographic bounding box, or wrong time window shifted by several hours). Used to measure look-elsewhere false-alarm rates.

### File Versions
- **`v3_full` (v3+)**: Records full candidate dictionaries (`best`) and stage `timings` for each negative test condition.
- **`v1_scores_only` (v1-v2)**: Compact format recording summary metrics (`best_score`, `margin`, `p`, `verdict`).

### Schema Table (per list entry)

| Field | Type | Units | Version | Description |
| :--- | :--- | :--- | :--- | :--- |
| `name` | string | - | All | Name of the negative condition (e.g., `"wrong_time_-3h"`, `"wrong_day_0712"`). |
| `verdict` | string | - | All | Verdict on negative data: `"no_match"`, `"ambiguous"`, `"found"`, or `"error"`. |
| `p` | float | [0, 1] | All | False-alarm p-value assigned to the top negative candidate. |
| `margin` | float | points | All | Margin between rank 1 and rank 2 candidates in the negative search. |
| `best_score` | float | points | All | Maximum score achieved by any false candidate in the negative search. |
| `best` | object | - | v3+ | Full candidate object for the highest-scoring false candidate (matches candidate schema). |
| `timings` | object | - | v3+ | Elapsed time breakdown across pipeline stages for this run. |
| `detail` | string | - | Error | Traceback or diagnostic message if a run failed (`verdict == "error"`). |

---

## 4. `benchmark_*.json` (Shortlist and Search Benchmarks)

Written by [`scripts/benchmark_search.py`](file:///Users/matdou/earshot/scripts/benchmark_search.py).

Stores performance metrics, accuracy ranks, and shortlist filtering efficiency across test cases.

### Schema Table (per case entry)

| Field | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `name` | string | - | Case identifier or scenario name. |
| `kind` | string | - | Acoustic scenario type (e.g., `"clean"`, `"road_clutter"`, `"wind"`). |
| `n_props` | integer | count | Propeller aircraft in the active search volume. |
| `n_jets` | integer | count | Jet aircraft in the active search volume. |
| `truth_score` | float | points | Acoustic log-likelihood score evaluated exactly at the ground truth location. |
| `truth_found` | integer | count | Number of aircraft flybys correctly detected at ground truth coordinates. |
| `shortlist_n_cells` | integer | count | Total candidate geographic cells evaluated in the Stage 2 shortlist. |
| `shortlist_cells_above_truth`| integer | count | Number of shortlist cells that scored higher than the true cell in coarse screening. |
| `region_in_shortlist`| boolean | - | True if the true geographic cell survived coarse shortlist pruning. |
| `verify_verdict` | string | - | Verdict when evaluating under verify mode (`python -m earshot verify`). |
| `verify_p` | float | [0, 1] | Significance p-value under verify mode. |
| `verify_margin` | float | points | Score margin under verify mode. |
| `verify_best_wrong`| float | points | Highest score among candidate locations $\ge 5$ km away from truth. |
| `random_max` | float | points | Maximum score observed among random unguided background locations. |
| `runtime_s` | float | seconds | Execution runtime for this benchmark case. |

---

## 5. `timings.json` (Stage Cache Checkpoint Timings)

Written by [`earshot/runtime.py`](file:///Users/matdou/earshot/earshot/runtime.py) (`StageCache.record()`).

Maintains checkpoint timings for every executed or cached step in pipeline search runs.

### Schema Table

| Field | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `elapsed_seconds` | float | seconds | Total cumulative wall-clock time elapsed across all stages. |
| `stages` | array[object] | - | Sequential list of pipeline stage records (see sub-table below). |

### Stage Record Sub-Table

| Field | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `stage` | string | - | Stage name: `"spec"`, `"loudness"`, `"shortlist"`, `"search"`, or `"refine"`. |
| `seconds` | float | seconds | Duration of this processing stage. |
| `status` | string | - | Execution status: `"done"` (computed fresh), `"cached"` (loaded from disk), or `"failed"`. |

---

## 6. `explain.json` and `*_plot.npz` (Visual Inspection Artifacts)

Written by [`scripts/explain.py`](file:///Users/matdou/earshot/scripts/explain.py) and [`scripts/simulate_compare.py`](file:///Users/matdou/earshot/scripts/simulate_compare.py).

Used to generate diagnostic figures comparing acoustic spectrogram evidence against predicted Doppler curves.

### Schema: `explain.json`

| Field | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `points` | array[object] | - | Evaluated locations (e.g., ground truth, winner, runner-up). |
| `strong_sweeps` | array[[float, float]] | `[s, z]` | List of detected high-prominence acoustic sweeps: `[time_s, prominence_z]`. |

Each object in `points` contains:
- `name`: string label (`"truth"`, `"winner"`, or candidate name).
- `lat`: float, latitude degrees North.
- `lon`: float, longitude degrees East.
- `start`: float, start timestamp Unix UTC.
- `score`: float, total log-likelihood score at this candidate.
- `terms`: array[object], per-aircraft score breakdown:
  * `flight`: string callsign or hex ID.
  * `kind`: aircraft class (`"prop"`, `"jet"`).
  * `rmin_m`: closest approach distance in meters.
  * `heard`: boolean, whether signal was acoustically detected.
  * `points`: float, score delta contributed by this flight.
- `unexplained`: array[object], sweeps remaining without any matching ADS-B flight.

### Schema: `explain_plot.npz` (`scripts/explain.py`)

A zipped numpy archive (`.npz`) containing the spectrogram background and candidate Doppler trajectories:

| Array Key | Data Type | Dimensions | Description |
| :--- | :--- | :--- | :--- |
| `meta` | string / object | scalar | JSON-serialized dictionary of plot metadata and case parameters. |
| `spec_f` | float32 / float64 | `(F,)` | Spectrogram frequency axis in Hertz (Hz). |
| `spec_t` | float32 / float64 | `(T,)` | Spectrogram time axis in seconds relative to recording start. |
| `spec_db` | float32 / float64 | `(F, T)` | Whitened spectral power matrix in decibels. |
| `c<p>_<k>_f`| float32 / float64 | `(N,)` | Frequency coordinates (Hz) for flight curve $k$ at candidate point $p$. |
| `c<p>_<k>_t`| float32 / float64 | `(N,)` | Time coordinates (s) for flight curve $k$ at candidate point $p$. |

### Schema: `simulate_plot.npz` (`scripts/simulate_compare.py`)

A zipped numpy archive containing comparison panels between observed and resynthesized acoustics:

| Array Key | Data Type | Dimensions | Description |
| :--- | :--- | :--- | :--- |
| `meta` | string / object | scalar | JSON-serialized metadata. |
| `f` | float32 / float64 | `(F,)` | Spectrogram frequency axis (Hz). |
| `t` | float32 / float64 | `(T,)` | Spectrogram time axis (s). |
| `x0` | float32 / float64 | `(F, T)` | Original recorded audio spectrogram (dB). |
| `x1` | float32 / float64 | `(F, T)` | Synthesized acoustic scene matching candidate flight paths (dB). |
| `x2` | float32 / float64 | `(F, T)` | Residual difference spectrogram ($x_0 - x_1$, dB). |

---

## 7. Python Validator Usage

```python
from earshot.schemas import validate_file, validate_tbd, validate_timings

# Validate any result file directly by path:
report = validate_file("results/e5c/case004_chicago/tbd.json")
assert report["valid"] is True
print(f"File: {report['file_type']}, Version: {report['version']}")

# Or validate in-memory structures:
errors = validate_timings({"elapsed_seconds": 12.4, "stages": []})
assert len(errors) == 0
```
