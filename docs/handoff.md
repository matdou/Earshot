# Handoff (for the next session)

## Start here (new team members)
1. `../README.md`: what Earshot is, install, tests, the two commands, headline results.
2. `README.md` in this folder: which doc is which. `../results/README.md` and `../scripts/README.md`: what each folder and script is.
3. Below: the detailed state and history. "Numbers" and "Running things" are the most useful sections;
   "Next steps" is a long chronological log (newest updates at the end).
4. Rules: no audio, ADS-B data or site coordinates in git; `python -m pytest -q` before pushing (`../CONTRIBUTING.md`).

State on 2026-11-21 (YouTube batch 2); earlier sections as of 2026-11-12. `main` holds this state; the contrast detector and the NYC results at the exact building (2026-11-24) are on branch `claude/contrast-detector` (see `lab_notebook.md`).

## Goal
Given a recording and the time it started, say whether it was made at a claimed place (`verify`) or find the
place inside a box of a few kilometres (`locate`), with a p-value measured on that recording, from public data
only. The pipeline must be honest (false claims supported at most 5 % of the time), performant, quick, and data
based: every number in the score is a distribution fitted on data. It is also the project of a course on
probability models (ORCS E4200: count, timing and choice models, A/B tests and bandits); see "Course fit" below.

## What exists
- Package (`earshot/`, ~1,500 lines): `locate.py` (the score: `full_score`, `prop_tests`, `calibrate_chance`,
  `jet_score`), `evidence.py` (the likelihood ratios and the fitted laws), `kernel.py` (compiled inner loop,
  numba), `cli.py` (`verify`, `locate`, the permutation p-values), and the inputs (`audio`, `loudness`, `adsb`,
  `traffic`, `physics`, `terrain`, `score.predict_curve`).
- 17 scripts (`scripts/README.md`), 71 tests in 8 s (`python -m pytest -q tests`).
- Results in git: `results/rank_eval_grade/` (verify on rendered cases), `results/locate_eval/` (locate on
  rendered cases), `results/eclipse_joint/` (14 public sites), `results/likelihood_fit/` (the fitted laws, read
  by `earshot/evidence.py` at import), `results/exposure/` (where and how often aircraft pass close).
- The notebook `docs/data_science.md` has every measurement in order of discovery; its header says which
  sections are current.
- Removed on 2026-11-12: the search over an unknown hour with its union-bound verdict, the event-based pipeline
  before it, their scripts, tests and results (last commit with them: `1735228`).

## Numbers
- Honest: 9 of 300 false claims supported (3 %) on rendered recordings.
- Rendered (10 regions, 30 min): verify 10 of 10 true claims supported. locate (`results/locate_eval/`): 10 of
  10 located at the true start (71-711 m from the truth, median 152 m); 9 of 10 wrong starts rejected, 1 falsely
  located (chicago, p = 0.05, score 7.3 against 7.2; expected rate 1 in 20). 1-10 min per search on 4 cores.
- Real public recordings (Eclipse Soundscapes, 14 sites, 4 h each): 5 placed, 4 of them within 500 m of the
  volunteers' coordinates; 921 two hours of four; 8 not placed and nothing claimed (`docs/data_science.md` 4.8).
- Speed: one place and start scored in 0.14 s on one core (0.42 s before the kernel; same values). Fused Numba parallel grid search (`earshot/numba_grid.py`, PR #32) scores one aircraft over a 1,681-cell grid across all slack shifts in 336 ms on Apple Silicon (7.5x over one thread, extrapolated); `locate` does not use it yet, so no end-to-end speedup is measured (`docs/pipeline_performance.md`).

## Course fit (ORCS E4200): one decision question per topic
| Topic | Question here | Models to compare | Data | State |
|---|---|---|---|---|
| Count | How many propeller aircraft pass within 2.5 km of a place in 30 min? (Can the method work here?) | Poisson; Poisson regression (hour, region); latent classes; NBD (gamma mixing); zero-inflated; LRT, AIC, BIC | ADS-B, 3 days, 10 km grid | done: `results/count_models/` (Next steps 2) |
| Count | How often does the tonal test fire by chance, recording by recording? | binomial with one rate; beta-binomial across recordings (the rate varies 0.2x to 9x) | `results/likelihood_fit/chance_by_recording.json` | to do; would replace the per-recording upper limit by a shrunk estimate |
| Timing | How long must one record before k aircraft are found? | exponential; Weibull; exponential-gamma (Pareto II) across places | ADS-B waiting times; real finds at the placed sites | done on ADS-B passes: `results/timing_models/` (Next steps 2); real finds to do |
| Choice (binary) | Is an aircraft at distance r found? | logit in log r (now, fitted on rendered audio); + type, altitude, background level; site effect (beta-binomial) | real flybys at the 5 placed sites, place chosen without the hour being measured | **next**: this is also what limits performance (site 921) |
| Choice (multiple) | Which cell of the map holds the recorder? | multinomial logit with utility = score: P(cell) = softmax; is it calibrated? 95 % region | saved maps, rendered cases with known truth | to do |
| A/B test | Does the detection law refitted on real audio place more sites than the rendered one? | paired comparison over sites and hours, law fitted on other sites | 14 public sites | after the binary choice fit |
| Bandits | Which cell to score next? (speed) | cells as arms, one more aircraft tested as a pull; Thompson sampling or successive halving against the full grid | any map | to do |
| Regression | Recorder clock: offset and drift | heard time minus track time against time of day | finds at placed sites | small |

Not yet known: the project's own requirements (deliverable, length, deadline, which models are expected).

## Running things
- Data (not in git, on this machine under `data/`): ADS-B days `data/adsb_YYYYMMDD_conus_low.parquet`
  (`scripts/fetch_adsblol_day.py DAY 24,50,-125,-66 OUT 15000`; GitHub's CDN can give 504s for 20 minutes, retry),
  AeroSonicDB background clips for `synth_recording.py` (Zenodo record 10215080, `audio/0/*`), Eclipse
  Soundscapes audio (`scripts/fetch_eclipse_audio.py --sites N --seconds 14400 --tag 4h`; Zenodo resets
  connections, retry), terrain tiles (fetched on demand).
- Rendered cases: truth in `results/e5c/case*.json`; audio and spectrograms are re-rendered with
  `scripts/render_e5_cases.py data/adsb_20250715_conus_low.parquet results/e5c --cases 10` (fit cases:
  `results/e5fit`, `--first 100 --cases 20`).
- Evaluations: `scripts/rank_eval.py --grade` (verify), `scripts/locate_eval.py` (locate; 2-10 min per run on
  4 cores), `scripts/eclipse_joint.py --site N` (public sites).
- This container restarts every 2 hours and background jobs are limited to 2 hours: make long jobs resumable
  (the evaluation scripts skip what is done). At most 4 heavy processes.
- After changing `earshot/kernel.py`, the first call recompiles (2 s).

## Rules
- Privacy: never commit audio, ADS-B data, or anyone's recording results or coordinates (`results/user_rec/` is
  ignored by git). One phone recording with an exact position is kept locally there; nothing about it is in git.
- Do not publish exact Eclipse site coordinates outside the repository.
- A change to the score must leave `full_score` values unchanged unless that is its purpose; then refit
  (`scripts/fit_likelihoods.py`) and rerun the three evaluations.

## Next steps
0. Done on 2026-11-12: `results/real_flybys/flybys.csv` (116 aircraft tested at 6 sites, 31 found; place chosen
   without the hour of the flyby) and `detection_fit.json` (since replaced by `scripts/detection_models.py`). Log-likelihood on
   these flybys: rendered law -108.5; constant -67.3; logit in log r -61.4 (AIC 126.8); + log altitude -52.8
   (AIC 111.7, BIC 119.9, best BIC); + site -49.2 (AIC 112.4). Real law in log r: 0.62 at 1 km, 0.39 at 2 km,
   0.26 at 3 km, 0.12 at 6 km (rendered: 0.92, 0.92, 0.88, 0.04). Higher aircraft are found more often at the
   same distance (coefficient 1.58, se 0.47). 0 of 8 helicopters found (coefficient not identified). Site 755
   (jets): 0 of 11. Not yet used by the score: `earshot/evidence.py` still reads the rendered law.
   Make long scripts print one line per finished unit on stdout so progress shows in the task view.
1. A/B test of the detection law, three laws (`scripts/ab_detection_law.py [--law altitude]`; public sites: B fitted
   without the site tested; rendered cases: law fitted on all 116 flybys, `EARSHOT_PROP_LAW=<dir>/law_all.json`):
   | Law (log-lik on the flybys) | Public sites placed | Hours confirmed (vs rendered) | Verify true / false | Locate found / wrong starts |
   |---|---|---|---|---|
   | rendered (-108.5; default) | 5 of 14 | 21 of 56 | 10 of 10 / 9 of 300 | 10 of 10 / 1 of 10 |
   | log r (-61.4; `results/ab_law/`) | 6 (921 added) | 24 (+4, -1; sign p 0.38) | 10 of 10 / 4 of 120 | 9 of 10 (ames_ia lost) / 1 of 10 |
   | log r + log altitude (-52.8; `results/archive/ab_law_alt/`) | 6 (921 added) | 23 (+3, -1; p 0.63; vs log r +2, -3) | 10 of 10 / 2 of 120 | 9 of 10 (ames_ia lost) / 1 of 10 |
   Altitude law on all flybys: logit = 1.01 - 2.03 log r_km + 1.58 log(max(alt, 50 m) / 1 km), p_max 0.95
   (`results/archive/ab_law_alt/law_all.json`; c is 1.41-1.90 without each site); alt = height above the recorder at
   closest approach, passed by `locate.prop_tests` (7th field) to `evidence.p_prop(r, alt)`, used only when the
   law has key c. Rendered results: `results/archive/rank_eval_alt_law/`, `results/archive/locate_eval_alt_law/` (chicago wrong
   start located as with every law; ames_ia: 5.1 at the true start against 5.9 at a wrong one). Not adopted:
   neither real law places more than 921 in addition, the hour gains are within chance, and both lose ames_ia.
   The altitude law fits the flybys best and is the most cautious on false claims, so if a real law is adopted
   it should be this one, but only once more flybys (more placed sites) show a gain. Note: at 912 the centred
   grid confirms 3 hours of 4, the grid centred 1.5 km away 4 of 4.
   **Model selection on the flybys** (2026-11-16, `scripts/detection_models.py`, `results/detection_models/`; 23 models,
   leave-one-site-out log-lik): site random intercept + log r + log alt -56.5, log r + log alt -56.7, chance mixture
   -56.7 to -57.0, 2 site classes -58.1, capped logit -58.2 (best in-sample AIC 106.4 but p_max 0.49), + speed -58.7,
   + type (Firth; 0 of 9 helicopters) -59.3, log r x log alt -59.8, elevation instead of altitude -62.7, log r -66.4
   (probit, cloglog the same), constant -69.8, rendered -108.5. Candidate (fewest parameters within one SE of the best):
   **log r + log alt**, 1.01 - 2.03 log r_km + 1.58 log alt_km (se 0.54, 0.53, 0.47), i.e. the A/B altitude law; the
   random intercept is 0.2 better (SE 0.6) and altitude absorbs most of the site variance (sigma 1.41 -> 0.49). The
   fitted chance share goes to 0: the far finds are not explained as chance. With 116 rows and 6 sites the ranking is
   loose: over 200 site bootstraps the candidate is picked 61 %, the random intercept 20 %, the rendered law 7 % (it
   beats the fits at 756, 910, 917). Speed, type, interactions and site classes cannot be told apart yet. Rerun the
   script as-is whenever `flybys.csv` grows (new numeric columns such as a background level get their own model).
   **Update 2026-11-17, more sites** (`scripts/eclipse_more.py`: `candidates`, `run --n 20`, `flybys`; all
   resumable). The 98 unused Eclipse sites were ranked by close propeller traffic from ADS-B alone
   (`results/eclipse_more/candidates.csv`); the 20 busiest were run: 7 placed (115, 53, 918, 121, 928, 865, 146;
   `sites_run.csv`). Traffic-selected, so 7 of 20 says nothing about a random site. `flybys.csv` now has 292
   aircraft at 13 sites, 70 found (pilot rows unchanged; new columns elev_deg, bg_logpow). Model ladder rerun:
   same candidate, **log r + log alt**: 1.11 - 1.94 log r_km + 1.09 log alt_km (se 0.34, 0.30, 0.21), CV -129.1
   against log r -145.3, constant -162.3, rendered -240.8. Best CV is the capped logit with altitude (-128.3, AIC
   249.3 against 256.3), within one SE. Speed, type, background level, interaction, site effects: nothing
   (site random intercept LRT p 0.29). Bootstrap: candidate 26 %, same with rendered chance rate 27 %, capped 22 %,
   + not-piston 12 %: altitude is settled, the form (cap or not) is not. Next: sites 21-40 of the candidates
   (disk: 6 GB free, delete raw audio first), then the end-to-end test of the winner on all sites.
   **Update 2026-11-17, end-to-end test on 34 sites** (`ab_detection_law.py --law altitude`, refitted on 292 rows,
   `results/ab_law_alt292/`, `rank_eval_alt292/`, `locate_eval_alt292/`). Placed 12 against 12 for the rendered law
   (gained 921, 835, 861; lost 918, 53, 146; sign test p = 1), hours 51 against 53. Rendered cases: 10/10 true
   supported, 2/120 false; locate 9/10 (ames_ia lost, median error 90 m), 9/10 wrong starts rejected (Chicago again).
   Not adopted. The detection law is not what limits placing; look at detection (z threshold on faint real
   flybys) or which hours have enough traffic before refining the law further.
   **Triage model** (2026-11-18, `scripts/triage_model.py`, `results/triage/`; covariates cached in `data/triage/`).
   Question: from ADS-B alone, which (place, hour) will confirm? 136 hours, 34 sites, outcome = arm A ranks <= 0.05.
   Logit ladder (n within 1/2/3 km, closest approach, background, expected finds under the 292-flyby law, jets within
   2 km, other hours' traffic), site-clustered SEs, leave-one-site-out CV: constant chosen (CV log-loss 0.686); best
   log1p n2 + log1p jets2 0.662 (SE of diff 0.037, CV AUC 0.54; coefs 0.47 se 0.38, 1.41 se 0.56). Decision curve:
   90 % of confirmations need 96 % of hours analysed. Failures: hours with exp_found < 1 confirm 22/59, >= 1 31/77;
   at flyby sites unconfirmed hours found 9 of 11.4 expected (confirmed 61 of 58.7), so neither "no traffic" nor
   "missed detections" explains them. Confirmation clusters by site (0/4 at 13 sites, 4/4 at 4; independent hours
   would give 4.7 and 0.8): something about the site (recorder, coordinates, local noise, shielding) not in ADS-B.
   Caveat: traffic-selected sites (narrow range), 136 hours; flyby data only at placed sites.
   **Site failures** (2026-11-19, `scripts/site_failures.py`, resumable, cache `data/site_failures/`,
   `results/site_failures/`). 13 all-fail sites + 4 all-pass controls; each search rerun with the clock 2 h off (null).
   H1: clock chosen on the other 3 hours (reported point, 16 s scan + 2 s refine, maps ±5 km / 500 m) places 4 of 13
   at ±90 s (367, 783, 836, 903; clocks -14 to -42 s; null 0/13), same 4 at ±10 min, 3 at ±60 min (null hour rate
   1.5 %): nothing beyond ±90 s. Arm A's clock was stuck (±30 s scan at a place chosen at the wrong clock). Controls
   2/4 (53, 146 lost); null places 755 at ±90 s (hour rate 7.4 %). H2: ±15 km box 0/13, controls 3/4, null hour rate
   11.8 %, null places 836. H3: background equal (p 0.98); at reported point + arm A clock, all-fail sites find 1 of
   44.3 expected props within 2 km (placed 12 of 45.2). Next: make the clock search joint with place (fixes 4 sites),
   check the 9 deaf sites' audio (spectra, gain, shielding) by ear.
   **A2O with GPS clocks** (2026-11-19, `scripts/a2o_locate.py`, `results/a2o_locate/`, cache `data/a2o/`).
   Public API gives obfuscated positions for 295 of 352 sites (76 regions). Australian low-level ADS-B is thin:
   median 0 close props per hour, 24.7 % of hours have >= 2. 11 site-days in 4 regions, ±5 km box, exact clock:
   3/11 placed (both Samford recorders on their public points; Townsville 137 on the box edge, not credible),
   14/44 hours; null 0/11 placed, 5/44 hours (11 %). An exact clock does not rescue thin traffic.
   **A2O targeted by traffic** (2026-11-21, `scripts/a2o_targeted.py`, `results/a2o_targeted/`, caches
   `data/a2o/targeted/`). All 295 public sites ranked by props / rotors / untyped <= 3 km and <= 1,500 m above the site,
   local 07-19, on 14 adsb.lol days 2023-05 to 2026-04: median 0 per hour (q90 0.05, q95 0.36), top 10 0.62-0.89/h, all
   in Samford (64), region 53 and region 86; 0 of 4,130 sampled site-days reach 3 per hour (229 of 49,560 hours do;
   upper 95 % about 29 of ~39,700 A2O site-days since 2023-03). 22 site-days at 13 top sites, 4 busiest hours each:
   locate 5/22 placed (4 off the box edge, 0-1.1 km from the public point), 27/88 hours; +2 h null 2/22, 14/88.
   Verify (true clock among clocks >= 5 min away) 11/22, null 2/21. The random set, verified the same way: 5/11,
   null 1/7; locate 3/11. No gain (Fisher p 0.77 placed, 0.55 verify): the random regions were already the busiest.
   Townsville (35) never verifies (p 0.77-0.99). Targeting is not worth scaling on A2O; verify is the usable output.
   **Other sources probed** (2026-11-19). Raspberry Shake (FDSN "AM", 6,317 active, 696 with infrasound):
   some Doppler lines visible by eye at NYC passes, but the automatic detector fires as often on controls and
   positions are snapped to ~1 km; not a ground-truth source. Silent Cities (OSF h285u, 316 sites, 4.8 TB, CC-BY):
   downloads redirect to an object-storage host the proxy blocks. Locus Sonus live mics (44 active): recorder
   `scripts/record_streams.py`, streams on non-443 ports blocked here. YouTube: `scripts/youtube_sources.py
   channels` lists 471 finished webcam streams >= 1 h (2,497 h; SkylineWebcams, EarthCam), start time from
   release_timestamp at download; YouTube blocks audio from cloud IPs, so download runs on a home connection.
   Prior work to cite: AircraftWitness (arXiv 2611.08791, NYU): same method on A2O, Eclipse and live mics;
   best locator places 4 of 24 new places within 1 km (chance 0.57); 6-8 % of A2O clips. Our angle is the
   decisions (thresholds, recording length, when it can work), not the locating itself.
   **YouTube webcams, batch 1** (2026-11-20, `scripts/youtube_eval.py`, `results/youtube_eval/`; caches and camera
   estimates under `data/youtube/`). 59 EarthCam archives: 7 kept (Spirit Lake, Warrenton, Brown County, New Orleans x3,
   Allegiant Stadium; 27 h), 52 dropped (montages, night, pre-2023, no coverage; 5 single cams have no audio at all:
   Greenville, Ruidoso, Scrub Island, Rick's at -93..-96 dB noise floor, Warhol cam gated). Warrenton audio is dead
   (stationary noise). 70 close passes (<= 3 km) in 27 h, 49 of them Las Vegas EC130 tours; tonal test finds 2 (2/60 on
   live audio, rendered law expects 54.5). Verify: 0 of 7 supported (null 1 of 14); locate: 1 placed (New Orleans
   Aug 5, 3/4 hours, 1.1 km from the estimate) and 1 placed by the null (Allegiant, box corner): no signal. Why: EC130
   fenestron Doppler combs sit at 200-1500 Hz, above the 40-450 Hz band; helicopters elsewhere are broadband bursts.
   Loudness peaks match 7 of 20 Allegiant tours at +16.6 s (null 3-4 of 24); all tours fly south on one line, so this is
   a clock offset or an ~800 m position error along the route. Next: a rotor band (200-1500 Hz) or broadband test for
   helicopters, and download streams near GA airports with audio checked first.
   **YouTube webcams, batch 2: one New York camera** (2026-11-21, `python -I scripts/youtube_eval.py
   select|fetch|prep|run|rotor|report --batch nyc20 [--drop-spec --only-ready]`, `results/youtube_nyc20/`; driver
   `data/youtube/logs/nyc_driver.sh`; caches `data/youtube/eval_nyc20/`, ADS-B `data/youtube/adsb/*_nyc_spuyten_duyvil`).
   20 finished streams of the EIGHTYSGUY railcam (Spuyten Duyvil swing bridge, Hudson / Harlem; sound ear-checked), first
   <= 10 h each, 186 h, 2023-12 to 2026-10. Camera estimate in `data/youtube/cams.json` (key nyc_spuyten_duyvil, from the
   titles: Spuyten Duyvil / Marble Hill / north Inwood), radius 1.5 km. ADS-B: 40 adsb.lol days streamed (+-0.3 deg box,
   ~10 MB per day); the 2026-04-30 archive has a corrupt stretch, so `extract_adsblol.py` now reads the tar stream itself
   and resyncs (1 resync, 1 trace lost). Run: ~15 min per 10 h stream on 4 cores; spectrograms (44 MB/h) are deleted after
   each stream (`--drop-spec`).
   Traffic: 1,186 close (<= 3 km horizontal) low (<= 1,500 m above the camera) passes, 6.4 per hour (median 84 per stream,
   1-147): 805 helicopters (68 %, mostly B407 / S76 tours at ~400 m, closest approach ~700-1,000 m from the estimate), 333
   props, 44 untyped; plus ~4,800 LGA arrivals (jets at ~1 km) within 3 km.
   Heard (null = passes predicted at clock -2 h / +2 h against the same audio):
   | Detector | props | helicopters | all low | jets |
   |---|---|---|---|---|
   | tonal (z > 4, 40-450 Hz) | 55/333, 16.5 % (null 1.3 %) | 45/805, 5.6 % (3.4 %) | 104/1186, 8.8 % (3.0 %) | not tested |
   | broadband 200-1000 Hz (`loud_mid`) | 24/376, 6.4 % (4.2 %) | 106/1134, 9.3 % (4.9 %) | 136/1559, 8.7 % (4.8 %) | 357/4808, 7.4 % (5.3 %) |
   | broadband 50-200 Hz (`loud_lo`) | 6.6 % (4.4 %) | 6.7 % (4.2 %) | 6.6 % (4.4 %) | 5.8 % (5.0 %) |
   | blade-passage modulation (`mod`) | 6.1 % (5.2 %) | 4.7 % (4.9 %) | 5.1 % (5.0 %) | 4.0 % (5.1 %) |
   | `loud_mid` or `mod` | 11.2 % (8.8 %) | 12.8 % (9.1 %) | 12.6 % (9.2 %) | 10.8 % (9.7 %) |
   Rotor-test counts come from `rotor_passes.csv` (an aircraft passing twice > 10 min apart counts twice, so the counts
   differ from the tonal table). Thresholds: 95th percentile of the statistic at every frame of the stream (no ADS-B used),
   i.e. 5 % chance at a random time. Helicopter `loud_mid` by slant: <= 500 m 34/52 (null 8/99), 500-1,000 m 40/547 (46/957),
   1-1.5 km 18/335 (27/601), nothing above chance beyond 1.5 km. AUC of the excess, true against null clocks: helicopters loud_mid
   0.61 (p 3e-24), loud_lo 0.60, loud_hi 0.56, mod 0.47. So helicopters are heard when they pass within ~500 m; the bulk of
   the tours pass 700-1,000 m away and are lost in city noise (trains, traffic). The modulation test does not work on this
   audio (no envelope line at the blade-passage rate is visible at real passes); the harmonic lines that are visible
   (Doppler-shifted rotor combs at 100-450 Hz) are what the tonal test catches.
   Verify (full score at the estimate, rank of the stated start among clocks >= 5 min away): 14/20 supported (null 4/40);
   with the clock searched in +-5 min (window rank, `verify_window_*`): 10/20 (null 1/40). Measured clocks -10..0 s in 16
   streams, +18 s in one (4x83QGldqrk; at the stated start its verify fails, p 0.85), -30 / -116 s in streams without a
   clear peak. Rotor-only verify (low passes, loud_mid): 7/20 (null 2/40); window 1/20 (2/40). Locate (+-1.5 km, 17 x 17,
   leave one hour out): placed 2/20 at the stated clock, both near the box edge and in different directions (4x83QGldqrk 9/10
   hours at 2.0 km SE, but its clock is 18 s off and at the measured clock it confirms 5/10, as does its null;
   dpeogq3Rifs 8/10 at 1.5 km NW, its null confirms 6/10), null 0/20 placed; hours 48/186 against 22/186 for the null.
   Not a credible position. Rotor-score locate: nothing above its null (best:
   mod 1 placed at the box corner, null 0-1). Verdict: yes as a source of >= 1,000 labelled close passes (1,186 predicted
   in 20 streams, ADS-B type, distance and height known, camera fixed), no as a source of >= 1,000 heard ones: ~100 heard
   per 20 streams by the tonal test (~68 above chance) and ~60 above chance by `loud_mid` (partly the same passes), so ~170-300 streams (8-15x
   this batch; the channel lists 1,034) for 1,000 heard. Next: fix the camera position (the tours' closest approaches
   suggest the camera sits nearer the river than the estimate), a tonal test in the rotor-harmonic band with type-specific
   blade-pass combs, and the clock offset per stream as a known nuisance.
2. Count and timing models in the course's notation, from the ADS-B days already on disk.
   **Count and timing models** (done 2026-11-13, rerun 2026-11-14 after the counting fix below; `scripts/count_models.py`,
   `scripts/timing_models.py`, results in `results/count_models/`, `results/timing_models/`). Data: close prop counts per
   30 min, 200 busy cells (>= 1 per hour, none dropped) x 60 daytime windows. Fitted: Poisson, Poisson regression, 2-3 latent
   classes, NBD, zero-inflated Poisson / NBD, NBD regression, and the same with the rate belonging to the place. Winner (AIC
   and BIC): place rate gamma (r 3.58, alpha 3.04) times hour, region and day multipliers (10:00 x1.23, 17:00 x0.66, west
   x1.22), windows NBD around it (r_w 3.15); log-lik -16,316 against -19,116 Poisson, -17,547 NBD; zero inflation adds
   nothing. A random busy place sees >= 1 close prop in 30 min 55 % of the time, >= 3 13 % (Poisson says 67 % and 10 %);
   3.5 % of these places have >= 3 per 30 min on average (gamma tail 0.9-1.1 %, 3 classes 5.7 %: not well determined).
   Waits (30-min resolution, censored at 18:00): Weibull (c 0.62) and exponential-gamma (r 1.52, alpha 0.77) tie,
   exponential rejected; first pass seen with 50/80/95 % after about 25/90/270 min at a random busy place, 9/38/130 min in
   the top quartile; third pass 93/232/639 min. A pass is not a detection (real law 0.39 at 2 km), windows of a day are
   correlated (lag-1 0.35), and the sample is busy cells only.
   Bug fixed 2026-11-14: `exposure_map.py` and `flyby_dispersion.py` counted in 5-degree latitude tiles that overlapped by
   0.05 deg and added them, so aircraft near 29.5, 34.5, 39.5, 44.5 N were counted twice (a cell near Denver: 29 counted for
   15 aircraft). Points now go to a tile by their cell's row (`exposure_map.tile_masks`; test in
   `tests/test_flyby_dispersion.py`); both scripts rerun on the 3 days. The terrain cache was gone and was rebuilt from
   today's OurAirports file, which alone moves a quarter of the busy cells by 1-3 %. Headlines, before -> after: share of
   the US with >= 1 close prop per 30 min at 09:00 (2025-07-15, cell mean) 4.98 -> 4.83 % (fix alone: 5.00 -> 4.83 %),
   daytime 2.06 -> 2.01 %; share of (cell, window) pairs with >= 1 6.49 -> 6.52 % (not affected by double counting);
   P(>= 1) 53 -> 55 %, P(>= 3) 12 -> 13 %; same winning model, r 3.98 -> 3.58, alpha 4.43 -> 3.04, r_w 2.64 -> 3.15, west
   x1.51 -> x1.22; recording length for 50/80/95 % 25/85/230 -> 25/90/270 min. Most of the count-model change is a new
   draw of the 200 cells (the eligible pool changed, 3,953 -> 3,886 cells, so the same seed picks other cells), not the fix:
   on the old 200 cells it halves the 5 cells at the edges and changes no other. No conclusion changes.
3. Softmax over cells as the confidence region of `locate`; check calibration on the rendered cases.
4. Faster maps: the ring of 8 comparison places costs 8 of 9 evaluations per aircraft; a per-aircraft null from
   the map itself would cut that (changes the statistic: refit and re-evaluate), then the bandit search.
5. Accuracy against a surveyed position (the public test shows agreement with volunteer coordinates only).

**YouTube (2026-11-20, revised 2026-11-21).** Dropped as a general source, except channels checked by ear (batch 2
above). A by-ear check of 10 finished SkylineWebcams streams (city and coast cams) found none with live sound; with half the EarthCam single cameras also silent, YouTube webcams are not pursued.
