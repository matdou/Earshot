# Scripts: what is what

The method itself is in the package (`earshot/locate.py`, `earshot/evidence.py`, `earshot/verdict.py`) and is used
through `python -m earshot verify | locate` (`earshot/cli.py`). The scripts here evaluate it, fit its numbers,
explain its answers and fetch its data. Most of the others are the history of how we got here.

## Use
| Script | What it does |
|---|---|
| `fetch_adsblol_day.py` (calls `extract_adsblol.py`) | one day of ADS-B (adsb.lol) cut to a region, as a parquet file |
| `explain.py`, `plot_explain.py` | for one place and start: every aircraft's contribution to the score, and the figure |
| `case_report.py` | one-page report of a finished search |

## Evaluate (rendered test recordings with known truth)
| Script | What it does |
|---|---|
| `synth_recording.py`, `render_e5_cases.py` | render a recording from real traffic at a chosen place and time |
| `e5_blind_synthetic.py` | the test cases: search each one (`--time-tol 5` = start known from a timestamp) |
| `negatives.py` | the same searches where every answer is wrong (wrong time, other days' traffic) |
| `rerun_evals.sh` | cases, then nulls, in steps that fit the 2 h limit of a background job |
| `verify_eval.py` | "was it recorded here, at this time?": true claims, false claims, near misses |
| `quick_check.py` | one case in minutes: truth against the best false estimate, and the truth with errors |
| `progress.py` | progress of running searches |
| `rank_eval.py` | the rank p-value of `verify`: true claims and false claims (`--grade` = as the command line) |
| `tbd_search.py` | the batch wrapper around `earshot.locate.search` |

## Evaluate on real public recordings (Eclipse Soundscapes; no trusted position)
| Script | What it does |
|---|---|
| `fetch_eclipse_audio.py` | first N seconds of a site's daytime recording from Zenodo, as spectrogram and loudness |
| `eclipse_split.py` | cut a recording into pieces; search one piece, verify its place and clock on the others |
| `eclipse_joint.py` | all pieces on one map with one clock; leave one out: does the rest's best place fit it? |
| `real_passes.py`, `real_fit_map.py` | what the tonal test sees of each real flyby; where a single flyby fits |
| `eclipse_verify.py`, `detector_hit_rate.py` | intern's tests at the reported coordinates (which are not reliable) |

## Fit (every probability in the score is measured)
| Script | What it measures |
|---|---|
| `fit_likelihoods.py` | P(aircraft found | distance) for props and jets, on recordings rendered for the fit |
| `timing_error_law.py` | how far a heard flyby is from its ADS-B time (real recordings) |
| `chance_by_recording.py` | how often the tonal test matches a wrong flight, recording by recording |

## Studies (questions answered once, with their tests)
`eclipse_pilot.py`, `eclipse_heard.py` (real recordings: what is heard at what distance), `exposure_map.py`,
`flyby_dispersion.py` (where and how often aircraft pass close), `chance_hits.py` (are chance matches independent),
`simulate_compare.py` (render what a candidate place would have heard and compare), `e2_real_traffic.py` (holds
`REGIONS`, the test regions).

## History (the event-based method and earlier experiments; not used by the current method)
Moved to `scripts/history/`:
- **Old pipeline:** `run_pipeline.py`, `run_events.py`, `blind_time_search.py`, `locate_recording.py`, `oracle_known_point.py`, `benchmark.py`, `benchmark_search.py` (fixtures moved to `tests/helpers.py`), `smoke_search.py`
- **e1–e4 experiments:** `compare_local_search.py`, `e1_identifiability.py`, `e3_real_audio.py`, `e4_codecs.py`, `gt_aerosonic.py`, `gt_tailor.py`, `jet_loudness.py`, `summarize_e2.py`, `audit_flights.py`
- **Rescoring helpers:** `rescore_candidates.py`, `rescore_negative.py`, `rescore_nuisance.py`, `rescore_v6.py`, `summarize_v6.py`, `reverdict.py`, `score_candidates_full.py`, `null_calibration.py`
- **Old data fetchers:** `adsbx_to_parquet.py`, `fetch_adsbx.py`, `fetch_adsbx_curl.sh`, `fetch_a2o.sh`, `fetch_adsblol_day.sh`
