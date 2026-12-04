# Results index

Only small text outputs (json, csv, md) are committed; arrays, plots, audio and logs stay local (see `.gitignore`).
Recording-site coordinates are never committed: results give offsets (metres east/north of the reported point).

## Current

| Folder | What it is | Made by |
|---|---|---|
| `rank_eval_grade/` | **headline** verify on 10 rendered cases: true claims supported, false-claim rate (3 %) | `scripts/rank_eval.py --grade` |
| `locate_eval/` | **headline** locate on 10 rendered cases: true start and wrong start | `scripts/locate_eval.py` |
| `eclipse_joint/` | **headline** real Eclipse Soundscapes sites, 4 h each: do the hours agree on the place | `scripts/eclipse_joint.py` |
| `eclipse_more/` | 20 more Eclipse sites ranked by ADS-B prop traffic, then placed | `scripts/eclipse_more.py` |
| `eclipse_pilot/` | pilot site list (no coordinates), heard passes, recorder offsets | `scripts/fetch_eclipse_audio.py` and early notebooks |
| `likelihood_fit/` | the fitted laws read by `earshot/evidence.py` at import (do not move) | `scripts/fit_likelihoods.py`, `timing_error_law.py`, `chance_by_recording.py` |
| `real_flybys/` | every aircraft tested at placed sites: found or not (data of the detection model) | `scripts/real_flybys.py` |
| `detection_models/` | model selection for "is an aircraft at distance r found" on real flybys | `scripts/detection_models.py` |
| `ab_law/` | A/B test: rendered vs real-flyby detection law, 14 sites | `scripts/ab_detection_law.py` |
| `ab_law_alt292/` | same A/B with the law refitted on 292 flybys, 34 sites (read by `triage_model.py`, `site_failures.py`) | `scripts/ab_detection_law.py` |
| `triage/` | which site-hours confirm, from ADS-B traffic | `scripts/triage_model.py` |
| `site_failures/` | why whole Eclipse sites fail (clock, box, background) | `scripts/site_failures.py` |
| `a2o_locate/`, `a2o_targeted/` | Australian Acoustic Observatory (exact clocks), first and traffic-targeted site-days | `scripts/a2o_locate.py`, `scripts/archive/a2o_targeted.py` |
| `bench/` | standard detection benchmark of the contrast detector (v1 vs v2 and experimental variants), NYC and A2O | `scripts/bench_detection.py`, `scripts/ring_test.py` (`ring_test_nyc.json`: sharpness in position, chose v2.1) |
| `detect_v2/` | detection table out to 5 km with detector v2, one row per pass (registration, type, class, distance, height, speed, z at the true clock and 24 wrong offsets), NYC and A2O | `scripts/detect_v2.py` |
| `eclipse_search/` | Eclipse sites with detector v2, 4 h: clock scan and position grid per site | `scripts/eclipse_search.py` |
| `eclipse_compare/` | Eclipse places judged with v2 (volunteers, earlier joint search, ours), 100 m grid, **found GT** (`found_gt.csv`: 755) | `scripts/eclipse_compare.py`, `scripts/eclipse_finegrid.py` |
| `eclipse_v2/` | where was each Eclipse recording made, v2.1: `place_v2.1_<esid>.json` (margin and count scores, leave one hour out, vs the old detector in `place_v2.1_summary.csv`); `archive/`: superseded scores (distance-weighted B, fitted likelihood) | `scripts/eclipse_place.py` |
| `detection_model/` | detection model fits (coefficients with group-bootstrap SE, cross-validated log-loss per model, chance-rate model) | `scripts/detection_model.py` |
| `a2o_clock/`, `a2o_place/` | A2O recording clocks (per recording, leave one hour out) and blind placement of each sensor vs the exact coordinates (offsets in m) | `scripts/a2o_clock.py`, `scripts/a2o_place.py` |
| `youtube_eval/` | first batch of finished EarthCam streams | `scripts/youtube_data.py` (select, fetch), `scripts/archive/youtube_eval.py` (old detector) |
| `youtube_nyc20/` | 20 streams of one New York railcam: contrast detector, clocks, joint position + clock fit, verify, false detections; `clocks.csv`: the ground-truth start of every analysed hour (`scripts/archive/youtube_nyc_clocks.py`, read by `earshot.datasets.nyc`); `found_gt.csv`: clock and position (m from the building) found by audio per stream, no per-aircraft offset (all 20 streams are the same camera: spread = estimation error); likelihood-ratio score and decision rule (`llr_*.json`); pass table with registration and ICAO type (`passes_identified.csv`); jet detector tuning (`jettune.csv`, `jetwindow.csv`, `jettype_*`, `jetband_*`); report numbers (`report_numbers.json`); `streams.csv`: YouTube URL, camera position (public, same camera for all 20), recording start (UTC), hours, clock correction and audio-found position (m from the building) per stream | `scripts/youtube_eval.py --batch nyc20`, `youtube_heard.py`, `youtube_nyc_clockscan.py`, `youtube_nyc_jointscan.py`, `youtube_nyc_llr*.py`, `youtube_nyc_jet*.py`, `report_figures.py` |
| `exposure/`, `benchmark_v2.json` | where and how often prop aircraft pass close (CONUS map, dispersion counts) | `scripts/exposure_map.py`, `flyby_dispersion.py` |
| `count_models/` | count models of close flybys (Poisson, NBD, ...) | `scripts/count_models.py` |
| `timing_models/` | waiting time to the 1st / 3rd flyby (exponential, Weibull, ...) | `scripts/timing_models.py` |
| `e5c/`, `e5c_runs` | the 10 rendered evaluation cases (truth JSON; audio re-rendered locally) | `scripts/synth_recording.py`, `render_e5_cases.py` |
| `e5fit/` | 20 rendered cases used to fit the detection laws | `scripts/render_e5_cases.py --first 100` |
| `rank_eval/` | verify on rendered cases, non-graded run | `scripts/rank_eval.py` |
| `explain/` | per-flight breakdowns of chosen (place, start) pairs | `scripts/explain.py` |
| `icao_types/` | aircraft type table check (read by `tests/test_icao_types.py`) | — |
| `user_rec/`, `negatives/` | local only, ignored / untracked (private recordings, scratch) | — |

## Archive (`archive/`, superseded; kept because `docs/` cite them)

| Folder | What it was | Made by |
|---|---|---|
| `ab_law_alt/` | A/B with log r + altitude law on 116 flybys; superseded by `ab_law_alt292/` | `scripts/ab_detection_law.py` |
| `rank_eval_real_law/`, `rank_eval_alt_law/`, `rank_eval_alt292/` | verify on rendered cases under each real-flyby law (the score keeps the rendered law) | `scripts/rank_eval.py` / `ab_detection_law.py` |
| `locate_eval_real_law/`, `locate_eval_alt_law/`, `locate_eval_alt292/` | locate on rendered cases under each real-flyby law | `scripts/locate_eval.py` / `ab_detection_law.py` |
| `e5h/` | 40 extra rendered cases from an earlier score version | earlier pipeline |
| `eclipse_split/` | half-hour vs half-hour test, before `eclipse_joint` | removed `scripts/eclipse_split.py` (git history) |
| `eclipse_locate/` | one `locate` CLI run on site 912 | `python -m earshot locate` |
| `real_passes/` | early pass list and 5 km search at site 786 | earlier pipeline |
