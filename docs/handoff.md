# Handoff (for the next session)

State on 2026-11-12. Everything is committed on branch `claude/keen-johnson-npwf7r`.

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
- Speed: one place and start scored in 0.14 s on one core (0.42 s before the kernel; same values).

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
   without the hour of the flyby) and `detection_fit.json` (`scripts/fit_real_detection.py`). Log-likelihood on
   these flybys: rendered law -108.5; constant -67.3; logit in log r -61.4 (AIC 126.8); + log altitude -52.8
   (AIC 111.7, BIC 119.9, best BIC); + site -49.2 (AIC 112.4). Real law in log r: 0.62 at 1 km, 0.39 at 2 km,
   0.26 at 3 km, 0.12 at 6 km (rendered: 0.92, 0.92, 0.88, 0.04). Higher aircraft are found more often at the
   same distance (coefficient 1.58, se 0.47). 0 of 8 helicopters found (coefficient not identified). Site 755
   (jets): 0 of 11. Not yet used by the score: `earshot/evidence.py` still reads the rendered law.
   Make long scripts print one line per finished unit on stdout so progress shows in the task view.
1. A/B test done on the public sites (`results/ab_law/summary.json`): real law in log r, fitted without the site
   tested, places 6 of 14 against 5 (921 added), 24 hours confirmed against 21 (4 gained, 1 lost, sign test
   p = 0.38). False-claim check with the law fitted on all 116 flybys (`results/ab_law/law_all.json`), rendered
   cases: verify 10 of 10 true claims supported, 4 of 120 false ones (3.3 %; `results/rank_eval_real_law/`);
   locate 9 of 10 located (10 with the rendered law; same places, same errors), 1 of 10 wrong starts located
   (chicago, as before; `results/locate_eval_real_law/`). Honest, but one rendered case lost for one public
   site gained: not adopted. To adopt: `EARSHOT_PROP_LAW=results/ab_law/law_all.json` (to write: fit on all
   116 flybys, keys a, b, p_max, r_max) then `scripts/rank_eval.py --grade --out results/rank_eval_real_law` and
   `scripts/locate_eval.py`; adopt only if false claims stay at or under 5 %. Then try log r + altitude (needs
   the altitude passed to `evidence.prop_llr`). Note: at 912 the centred grid confirms 3 hours of 4, the grid
   centred 1.5 km away 4 of 4.
2. Count and timing models in the course's notation, from the ADS-B days already on disk.
   **Count and timing models** (done 2026-11-13; `scripts/count_models.py`, `scripts/timing_models.py`, results in
   `results/count_models/`, `results/timing_models/`). Data: close prop counts per 30 min, 195 busy cells (>= 1 per hour; 5 cells
   dropped for a counting bug, below) x 60 daytime windows. Fitted: Poisson, Poisson regression, 2-3 latent classes, NBD,
   zero-inflated Poisson / NBD, NBD regression, and the same with the rate belonging to the place. Winner (AIC and BIC): place
   rate gamma (r 3.98, alpha 4.43) times hour, region and day multipliers (10:00 x1.21, 17:00 x0.69, west x1.51), windows NBD
   around it (r_w 2.64); log-lik -15,606 against -18,104 Poisson, -16,639 NBD; zero inflation adds nothing. A random busy place
   sees >= 1 close prop in 30 min 53 % of the time, >= 3 12 % (Poisson says 65 % and 9 %); 3-4 % of these places have >= 3 per
   30 min on average (gamma tail 0.5 %, 3 classes 8 %: not well determined). Waits (30-min resolution, censored at 18:00):
   Weibull (c 0.67) and exponential-gamma (r 1.82, alpha 0.97) tie, exponential rejected; first pass seen with 50/80/95 % after
   about 25/85/230 min at a random busy place, 12/47/154 min in the top quartile; third pass 95/223/557 min. A pass is not a
   detection (real law 0.39 at 2 km), windows of a day are correlated (lag-1 0.36), and the sample is busy cells only.
   Bug found: `exposure_map.py` and `flyby_dispersion.py` count in 5-degree latitude tiles that overlap by 0.05 deg and add
   them, so aircraft near 29.5, 34.5, 39.5, 44.5 N are counted twice (a cell near Denver: 29 counted for 15 aircraft); select
   points by their cell's latitude instead, then rerun both.
3. Softmax over cells as the confidence region of `locate`; check calibration on the rendered cases.
4. Faster maps: the ring of 8 comparison places costs 8 of 9 evaluations per aircraft; a per-aircraft null from
   the map itself would cut that (changes the statistic: refit and re-evaluate), then the bandit search.
5. Accuracy against a surveyed position (the public test shows agreement with volunteer coordinates only).
