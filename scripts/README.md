# Scripts

The method is in the package (`earshot/locate.py`, `earshot/evidence.py`, `earshot/kernel.py`) and is used through
`python -m earshot verify | locate` (`earshot/cli.py`). The scripts here fetch its data, fit its numbers, evaluate
it and explain its answers. `common.py` holds what several of them share (test regions, cached flight tracks).

## 1. Data fetching
| Script | What it does |
|---|---|
| `fetch_adsblol_day.py` | fetch one day of ADS-B (adsb.lol) once, verify the download, cache the regional extraction |
| `extract_adsblol.py` | stream an adsb.lol day tarball and keep the low-altitude CONUS trace points (called by the above); `BBOX` may hold several boxes separated by `;` |
| `fetch_eclipse_audio.py` | first hour of each Eclipse Soundscapes pilot site's daytime recording, as spectrogram and loudness |
| `youtube_sources.py` | finished YouTube live streams of fixed cameras: `channels` lists a channel's /streams tab (flat listing with approximate dates, so `--since-year` applies; `--preset ambient` = the channels ranked best on 2026-11-20), `download` streams the audio and the exact start (release_timestamp) on a home connection |
| `record_streams.py` | record live open-microphone streams in hourly, timestamped Opus chunks |
| `rank_live_cams.py` | close prop and rotor passes per hour at camera positions from one or more adsb.lol days (`--cams`, `--live`, `--out` for any camera list, anywhere in the world); a pass is one visit of one aircraft, so returning tour helicopters count again |

## 2. Rendered test recordings
| Script | What it does |
|---|---|
| `synth_recording.py` | render a synthetic outdoor recording from real ADS-B traffic at a chosen place and time |
| `render_e5_cases.py` | re-render the e5 case recordings (wav, spec.npz, loudness.npz) from their committed JSON |

## 3. Fit the probabilities
| Script | What it measures |
|---|---|
| `fit_likelihoods.py` | the detection model of the likelihood ratios, at the true place and start of rendered cases |
| `timing_error_law.py` | how far a heard flyby is from its ADS-B predicted time |
| `chance_by_recording.py` | the chance rate of the tonal test, recording by recording |

## 4. Evaluation (main pipeline: `rank_eval.py --grade`, `locate_eval.py`, `eclipse_joint.py`)
| Script | What it does |
|---|---|
| `rank_eval.py` | the rank p-value of `python -m earshot verify` on the rendered cases: true and false claims |
| `eclipse_joint.py` | real recordings: how precisely several hours of one fixed recorder agree on where it is |
| `eclipse_more.py` | more public sites for the real flybys: rank Eclipse Soundscapes sites by close propeller traffic (ADS-B only), fetch 4 h, place them (resumable driver) |
| `real_flybys.py` | real recordings: found or not, distance and type of every aircraft tested at the placed sites (data of the detection model) |
| `detection_models.py` | binary choice, model selection on the real flybys (`results/detection_models/`): rendered law, constant, logit ladder (log r, altitude, elevation, speed, type groups with Firth, interaction, extra columns), probit / cloglog / capped forms, chance mixture, site random intercept, beta site ceiling, 2 site classes; log-lik, AIC, BIC, LRT, leave-one-site-out log-lik and Brier, calibration, site bootstrap of the choice. Rerun when `flybys.csv` grows. `fit` is imported by `ab_detection_law.py` |
| `triage_model.py` | which site-hours confirm, from ADS-B traffic: logit ladder with site-clustered SEs, leave-one-site-out log-loss and AUC, failure decomposition, decision curve (`results/triage/`) |
| `youtube_data.py` | YouTube webcam streams, data steps: keep/drop each stream (`select`), its ADS-B days streamed from adsb.lol (`fetch`, `earshot/adsblol.py`); the files `earshot.datasets.nyc` reads |
| `ab_detection_law.py` | A/B test of the detection law (rendered vs refitted on real flybys) on Eclipse sites and rendered cases (`results/ab_law*/`) |
| `site_failures.py` | why whole Eclipse sites fail: clock, box size, background (`results/site_failures/`) |
| `a2o_locate.py` | Australian Acoustic Observatory sites with GPS clocks (`results/a2o_locate/`) |
| `bench_detection.py` | standard detection benchmark (v1 vs v2 of earshot.contrast) on 6 NYC streams and the A2O hours at exact coordinates; `--check` against benchmarks/detection_floor.json |
| `ring_test.py` | how sharp in position is the detector: z at the true point vs circles at 250 / 500 / 1000 m on NYC; chose v2.1 (`results/bench/ring_test_nyc.json`) |
| `progress_figures.py` | progress report numbers and figures from the detection table: detection vs distance (logit, leave one recording out), verify per hour and per clip length; `results/progress/` |
| `verify_wrong_place.py` | how often verify supports a wrong place (NYC, points 1 and 3 km from the building, true clock); `results/progress/` |
| `a2o_raw.py` | raw audio (Opus, 8 kHz) of the cached A2O hours, for the benchmark |
| `a2o_place.py` | blind placement of each A2O sensor (grid around the public point) with the contrast detector, compared with the exact coordinates |
| `a2o_clock.py` | clock offset of the A2O recordings (one offset for every aircraft, -10..+10 s), the correction used by the benchmark |
| `detect_v2.py` | detection table out to 5 km (one row per pass with registration, type, distance, height, speed, z at the true clock and 24 wrong offsets), NYC and A2O |
| `detection_model.py` | detection model on the 5 km table: P(heard) vs log distance (continuous), height, speed, aircraft type, day; grouped cross-validation; chance rate vs distance |
| `eclipse_search.py` | Eclipse sites: recorder clock (±20 min) and position (±3 km grid) found from the audio with detector v2 | |
| `eclipse_compare.py` | Eclipse: volunteers' point, earlier joint search and ours judged with detector v2 (clock -30..+30 s) |
| `eclipse_finegrid.py` | Eclipse: 100 m position grid (±1 km), common thresholds, leave one hour out; writes the found GT (`results/eclipse_compare/found_gt.csv`) |
| `eclipse_place.py` | Eclipse: where was it recorded? `verify` run at every cell of ±3 km (250 m), one clock, sum of z above threshold (margin), leave one hour out; `results/eclipse_v2/place_<version>_*` |
| `eclipse_clock_check.py` | Eclipse: are the scanned clocks real? Clock peak per hour (should agree) and spread of the headings of the passes that carry it |
| `eclipse_raw.py` | raw audio of the Eclipse sites (first N hours from Zenodo), stored as Opus 8 kHz, one site at a time |
| `locate_eval.py` | the `locate` command on the rendered cases: true start, and a wrong start that must give "no match" |

## 5. Figures and explanations
| Script | What it does |
|---|---|
| `explain.py` | why one (place, start) scores higher than another: per-flight breakdown and a picture |
| `plot_explain.py` | draw (or redraw) an explain figure from its saved plot data, without recomputing anything |

## 6. Where it can work (course models: count, timing)
| Script | What it does |
|---|---|
| `exposure_map.py` | CONUS 10 km map of how often prop aircraft pass close, and that exposure on the e5 cases |
| `flyby_dispersion.py` | counts distinct close prop flybys per 30 min on 200 sampled cells (`results/exposure/dispersion_counts.csv`, the data of the two below) and a first dispersion pass |
| `count_models.py` | count models of those flybys: Poisson, Poisson regression, latent classes, NBD, zero-inflated, NBD regression, place-level mixtures (log-likelihood, AIC, BIC, LRT) |
| `timing_models.py` | timing models of the wait to the 1st and 3rd flyby: exponential, Weibull, exponential-gamma, Weibull-gamma with censoring, against Kaplan-Meier |

## Archive

`scripts/archive/` holds finished one-off studies (listed below). Every script above is imported by
`tests/test_scripts_import.py` (add new scripts to its list). Older removed scripts (e.g. `eclipse_split.py`, the
unknown-hour search) live in git history (commit `1735228`).

### Archived scripts

Finished studies whose results are recorded (docs/lab_notebook.md, results/youtube_nyc20/); kept for reference, not
maintained, but they still import and run in place (`python -I scripts/archive/<name>.py`; tests/test_scripts_import.py
checks the imports). The NYC chain (`youtube_heard` → `youtube_nyc_diagnose` → `jets` → `shift` → …) is the old detector's
evaluation of the nyc20 streams; its result used by v2, the per-hour clocks, is frozen in `results/youtube_nyc20/clocks.csv`.

| script | what |
|---|---|
| `archive/eclipse_place_v2.py` | Eclipse: v2 placement score (frozen, tuned on 755, 756, 912, 921): distance-weighted margin at one clock, same passes at every cell, from the `eclipse_finegrid --tag place` caches; `results/eclipse_v2/archive/place_*` |
| `archive/eclipse_place_lik.py` | Eclipse: fitted likelihood of v2 z for placement (negative result: 3 of 14 sites, 90 % regions cover the truth at 7 of 14) |
| `archive/eclipse_v2_vs_old.py` | v2 vs old detector on the Eclipse sites from the `eclipse_finegrid --tag place` results (superseded by `eclipse_place.py`'s summary) |
| `archive/youtube_nyc_verify.py` | nyc20 batch: verify (stated clock vs offsets, ±2 h nulls) at the true position with the contrast detector (`earshot/contrast.py`) |
| `archive/youtube_nyc_jointfit.py` | nyc20 batch: joint position (±600 m, 50 m) + clock (±10 s, 0.5 s) fit per stream and pooled from the contrast z of tonally heard passes (selected at truth, or truth-blind from the old first guess), leave-one-hour-out spread and clocks |
| `archive/youtube_nyc_falsedet.py` | nyc20 batch: false detections of the contrast test at wrong places (1-8 km) and wrong times (±2 h, random moments), diagnosed causes (other / own aircraft, stationary line, transient, noise) and remedies (stationary / slope / transient vetoes, cross-aircraft exclusion, slack) |
| `archive/youtube_nyc_jetband.py` | one nyc20 stream: jet detection variants (f0 band 300-2000 vs 300-3800 Hz, 3 harmonics, frames within 12 s of closest approach), per ICAO type |
| `archive/youtube_nyc_jettune.py` | quick tuning of the jet test on cached audio: window x f0 band x frequency blur, thresholds from wrong offsets, per stream |
| `archive/youtube_nyc_jettype.py` | jet test with an f0 band per aircraft type learned on other streams, vs the wide band |
| `archive/youtube_nyc_jetwindow.py` | jet window scaled with the pass (k x slant / ground speed) vs fixed windows, and the best frequency blur |
| `archive/youtube_nyc_classtune.py` | do the jet settings (short window, frequency blur) help propellers and helicopters? thresholds pooled over streams |
| `archive/youtube_nyc_harmonics.py` | number of harmonics for propellers and helicopters: fixed 1, 2, 3, 6 or the best of them, thresholds re-fitted |
| `archive/youtube_nyc_contrast.py` | nyc20 batch: local-contrast tonal test of every close pass at the true position, thresholds per stream and class, ±2 h nulls (`results/youtube_nyc20/contrast_*`) |
| `archive/youtube_nyc_ablation.py` | nyc20 batch: the three contrast settings (window, f0 grid, clock slack) switched on one at a time (`ablation_contrast.*`) |
| `archive/youtube_eval.py` | old detector on finished YouTube webcam streams (select / fetch now in `youtube_data.py`): audio QC, clock scan + verify against ±2 h nulls, locate in the position's uncertainty box, close passes heard (tonal and loudness) (`results/youtube_eval/`); `--batch nyc20`: 20 streams of one New York camera, first 10 h each (`results/youtube_nyc20/`); `rotor`: helicopter / broadband tests (`earshot/rotor.py`: band-level rise and blade-passage modulation at the predicted closest approach, threshold = 5 % chance at random times) with heard and ±2 h null rates, clock scan and locate |
| `archive/a2o_targeted.py` | A2O site-days picked by ADS-B traffic (`results/a2o_targeted/`) |
| `archive/youtube_heard.py` | nyc20 batch: more close passes heard, against ±2 h nulls (`results/youtube_nyc20/`) |
| `archive/youtube_nyc_confusion.py` | one nyc20 stream: TP / FP / TN / FN of the contrast test against human labels (untracked), per-flight clock slack ±1 s vs ±4 s; negative run = ADS-B +1 h with the camera at the best point of a ±1 km square |
| `archive/youtube_nyc_clockscan.py` | one nyc20 stream at the true position: one clock for all aircraft (no per-flight slack) scanned over ±3 h; score, best / second best clock, TP / FN / FP / TN at the best clock |
| `archive/youtube_nyc_clocks.py` | freezes the nyc20 ground-truth clock per hour (stream start + leave-one-hour-out clock - jet residual + zero-offset clock scan) into `results/youtube_nyc20/clocks.csv`, read by `earshot.datasets.nyc` |
| `archive/youtube_nyc_jointscan.py` | one nyc20 stream: joint position (±R m) + clock (±W s) search with no per-flight slack, at the right time and +1 h; best / second best and chance |
| `archive/report_figures.py` | figures and count test of the progress report (drafts/figures/), from saved results |
| `archive/youtube_nyc_llr.py` | likelihood-ratio score (missed passes count against the claim) vs count of heard, for finding the clock; duration curve of both |
| `archive/youtube_nyc_llr_check.py` | checks of the likelihood-ratio score: stream-bootstrap CIs, tolerance and reference of the duration curve, calibration of p, empirical threshold vs KL |
| `archive/youtube_nyc_llr_decision.py` | decision rule of the likelihood-ratio score, checked out of sample per window of d hours |
| `archive/viewer_confusion.py` | viewer data for the confusion runs (positive, or negative at +1 h and best point), reusing an existing viewer's tiles and audio |
| `archive/youtube_nyc_shift.py` | nyc20 batch: per-stream clock from the jet residuals on top of the leave-one-hour-out clock (`shift_*`) |
| `archive/youtube_nyc_truth.py` | nyc20 batch: heard and locate at the first truth estimate (historical, `truth_*`) |
| `archive/youtube_nyc_jets.py`, `archive/youtube_nyc_diagnose.py` | nyc20 helpers: jet ridge test, position offsets, audio decoding; diagnosis of misses (`diagnosis.json`) |
| `archive/viewer_build.py` | builds the HTML viewer (rolling spectrogram, Doppler curves, map, audio) of one stream from a contrast passes CSV (`archive/viewer/index.html`) |
