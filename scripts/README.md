# Scripts

The method is in the package (`earshot/locate.py`, `earshot/evidence.py`, `earshot/kernel.py`) and is used through
`python -m earshot verify | locate` (`earshot/cli.py`). The scripts here fetch its data, fit its numbers, evaluate
it and explain its answers. `common.py` holds what several of them share (test regions, cached flight tracks).

## Data
| Script | What it does |
|---|---|
| `fetch_adsblol_day.py` | fetch one day of ADS-B (adsb.lol) once, verify the download, cache the regional extraction |
| `extract_adsblol.py` | stream an adsb.lol day tarball and keep the low-altitude CONUS trace points (called by the above); `BBOX` may hold several boxes separated by `;` |
| `fetch_eclipse_audio.py` | first hour of each Eclipse Soundscapes pilot site's daytime recording, as spectrogram and loudness |
| `youtube_sources.py` | finished YouTube live streams of fixed cameras: `channels` lists a channel's /streams tab (flat listing with approximate dates, so `--since-year` applies; `--preset ambient` = the channels ranked best on 2026-11-20), `download` streams the audio and the exact start (release_timestamp) on a home connection |
| `rank_live_cams.py` | close prop and rotor passes per hour at camera positions from one or more adsb.lol days (`--cams`, `--live`, `--out` for any camera list, anywhere in the world); a pass is one visit of one aircraft, so returning tour helicopters count again |

## Rendered test recordings
| Script | What it does |
|---|---|
| `synth_recording.py` | render a synthetic outdoor recording from real ADS-B traffic at a chosen place and time |
| `render_e5_cases.py` | re-render the e5 case recordings (wav, spec.npz, loudness.npz) from their committed JSON |

## Fit the probabilities
| Script | What it measures |
|---|---|
| `fit_likelihoods.py` | the detection model of the likelihood ratios, at the true place and start of rendered cases |
| `timing_error_law.py` | how far a heard flyby is from its ADS-B predicted time |
| `chance_by_recording.py` | the chance rate of the tonal test, recording by recording |

## Evaluate
| Script | What it does |
|---|---|
| `rank_eval.py` | the rank p-value of `python -m earshot verify` on the rendered cases: true and false claims |
| `eclipse_joint.py` | real recordings: how precisely several hours of one fixed recorder agree on where it is |
| `eclipse_more.py` | more public sites for the real flybys: rank Eclipse Soundscapes sites by close propeller traffic (ADS-B only), fetch 4 h, place them (resumable driver) |
| `real_flybys.py` | real recordings: found or not, distance and type of every aircraft tested at the placed sites (data of the detection model) |
| `detection_models.py` | binary choice, model selection on the real flybys (`results/detection_models/`): rendered law, constant, logit ladder (log r, altitude, elevation, speed, type groups with Firth, interaction, extra columns), probit / cloglog / capped forms, chance mixture, site random intercept, beta site ceiling, 2 site classes; log-lik, AIC, BIC, LRT, leave-one-site-out log-lik and Brier, calibration, site bootstrap of the choice. Rerun when `flybys.csv` grows. `fit` is imported by `ab_detection_law.py` |
| `triage_model.py` | which site-hours confirm, from ADS-B traffic: logit ladder with site-clustered SEs, leave-one-site-out log-loss and AUC, failure decomposition, decision curve (`results/triage/`) |
| `youtube_eval.py` | finished YouTube webcam streams: keep/drop, ADS-B days streamed from adsb.lol, audio QC, clock scan + verify against ±2 h nulls, locate in the position's uncertainty box, close passes heard (tonal and loudness) (`results/youtube_eval/`); `--batch nyc20`: 20 streams of one New York camera, first 10 h each (`results/youtube_nyc20/`); `rotor`: helicopter / broadband tests (`earshot/rotor.py`: band-level rise and blade-passage modulation at the predicted closest approach, threshold = 5 % chance at random times) with heard and ±2 h null rates, clock scan and locate |
| `locate_eval.py` | the `locate` command on the rendered cases: true start, and a wrong start that must give "no match" |

## Explain
| Script | What it does |
|---|---|
| `explain.py` | why one (place, start) scores higher than another: per-flight breakdown and a picture |
| `plot_explain.py` | draw (or redraw) an explain figure from its saved plot data, without recomputing anything |

## Where it can work
| Script | What it does |
|---|---|
| `exposure_map.py` | CONUS 10 km map of how often prop aircraft pass close, and that exposure on the e5 cases |
| `flyby_dispersion.py` | counts distinct close prop flybys per 30 min on 200 sampled cells (`results/exposure/dispersion_counts.csv`, the data of the two below) and a first dispersion pass |
| `count_models.py` | count models of those flybys: Poisson, Poisson regression, latent classes, NBD, zero-inflated, NBD regression, place-level mixtures (log-likelihood, AIC, BIC, LRT) |
| `timing_models.py` | timing models of the wait to the 1st and 3rd flyby: exponential, Weibull, exponential-gamma, Weibull-gamma with censoring, against Kaplan-Meier |
