# Next tasks for the intern: data science

Same rules as `docs/intern_tasks.md`: one PR per task against `claude/focused-pasteur-t7yn72`, tests pass,
no audio or parquet files committed, at most 2 CONUS-sized processes in parallel. These tasks produce
numbers and evidence, not search code. Do not change `scripts/tbd_search.py` or `earshot/`; deliver the
analysis and the proposed values, and Claude will put them in the scoring.

Order: finish T4 first (labels must come from the sound: `t_in_file` = time seen in the spectrogram, plus a
`source` column `spectrogram` / `adsb_only`). T5 needs those labels. T6 can start now.

For every task, write a short `SUMMARY.md` with: the question, the hypothesis, the sample (what was
included, what was excluded and why, how many), the method, the result with uncertainty, and what could
bias it. A number without a sample size and an interval does not count.

## T5. How often is a flyby heard, by distance? (Eclipse data)

Why: `full_score` uses guessed constants. A flight passing the true place is "heard" with probability 0.8
under 2.5 km slant range, 0.3 beyond (`p_heard` in `scripts/tbd_search.py`); the jet loudness test uses
0.8 / 0.15 within 3 km (`earshot/loudness.py`). These drive the found / not-found likelihoods. We need
measured values.

Question: P(heard | slant range, altitude, engine class, background noise).

Sample:
- the T4 sites with ADS-B coverage, using the long continuous files (several hours per site, not only the
  5-20 min excerpts), daytime;
- every ADS-B aircraft whose closest slant range to the site is under 8 km during the audio, prop and jet,
  **including the ones you cannot see in the spectrogram**. This is the key point: the sample is defined by
  ADS-B, then each pass gets heard yes/no. Taking only the visible ones gives P(heard) = 1;
- for each pass, decide "heard" from the spectrogram alone, around the ADS-B time ± 2 min (allow for the
  clock offset). Decide before looking at the distance if you can (sort the passes in random order, hide the
  range column). A human should check a random 20 % of the decisions; report agreement.

Method: logistic regression of heard on log slant range, plus altitude, engine class, and the background
level of the minute (median spectrogram power). Report the fitted curve with a 95 % interval (bootstrap
over sites, not over passes: passes at the same site are not independent).

Also measure, on the matched passes:
- clock offset: acoustic closest-approach time minus ADS-B time (account for the sound travel time r / 343 s),
  per pass and per site. Is it one constant per recorder (drift), or random?
- f0 per aircraft type, against the table in `earshot/adsb.py`.

Deliverable: `results/eclipse_pilot/passes.csv` (one row per ADS-B pass: site, hex, type, class,
slant_range_m, alt_m, background, heard, source, offset_s, f0_hz), `scripts/eclipse_heard.py` that rebuilds
the fit from that CSV, and `results/eclipse_pilot/heard_SUMMARY.md` with the curve (plot), proposed
replacements for 0.8 / 0.3 / 2.5 km, and the clock-offset distribution.

Acceptance: `passes.csv` has at least 100 passes from at least 5 sites; the script regenerates the numbers in
the summary; intervals are by site.

## T6. Where and when could this work? (ADS-B exposure)

Why: the method needs aircraft passing close to the recorder. Of 10 synthetic US cases only 3 are found
(Chicago, Phoenix, Wichita). Hypothesis H1: a recording is only locatable when it contains at least k
distinct prop flybys within about 2.5 km. If true, it tells us where and when claims can be made.

Part A, test H1 on what we have:
- per case in `results/e5c/case*.json`, the `rendered` list gives each aircraft's class and closest range
  (`rmin`, m). Count props / rotors / unknowns under 1.5, 2.5 and 4 km, and jets under 2 km;
- outcome per case from `results/e5c_runs/cases_dense_v2_one_per_aircraft.jsonl` (correct = top answer within
  1 km and 60 s of the truth);
- 10 cases is small: report it as a table, do not fit a model on 10 points. Say which count separates found
  from not found, if any.

Part B, exposure map:
- from `data/adsb_20250715_conus_low.parquet` (and `20250712`, `20250115` for a second summer day and a
  winter day), on a 10 km grid over CONUS, the expected number of distinct prop aircraft per hour passing
  within 2.5 km slant range of a ground point, by local hour;
- reuse `earshot/adsb.py` (`load_day`, `flights`, `engine_class`) and `earshot/traffic.py`; process the
  country in tiles to stay under ~3 GB;
- note that ADS-B coverage is not traffic: low aircraft in rural areas can be missing. Mark grid cells where
  coverage is doubtful (for example no track below 1,000 m within 30 km all day).

Deliverable: `scripts/exposure_map.py`, `results/exposure/` with the per-cell table (CSV, small enough to
commit; otherwise commit a coarser version), a PNG map for 3 hours of the day, and `SUMMARY.md` with part A,
the share of CONUS area (and of population if you find a public grid) with at least 1, 2 and 4 close prop
flybys per 30 min, and the summer / winter difference.

Acceptance: the script reruns from the parquet files; part A table covers all 10 cases; the summary states
the sample and the coverage caveat.

## T7. Are close-flyby counts Poisson? (exposure, follows T6)

Why: T6 turns a mean rate into "share of CONUS with at least 1 / 2 / 4 close prop flybys per 30 min". That
step assumes Poisson counts. Traffic is bursty (training circuits, peaks, weekends, weather), so counts are
probably overdispersed. See `docs/data_science.md` section 5.

First fix T6's altitude: slant range needs height above ground (`earshot.terrain.elevation`), not above sea
level.

Sample: 200 grid cells drawn at random among cells with mean rate >= 0.5 close props per 30 min (stratify by
region), on the three days; for each cell, the count of distinct props within 2.5 km slant range in every
30 min window from 08:00 to 18:00 local (20 windows per day).

Method: per cell, variance / mean (dispersion index) with an interval; Poisson vs negative binomial by
likelihood ratio, with the windows of one cell treated as one cluster. Report how P(>= 2 per 30 min) changes
between the two at the same mean. Check whether hour of day explains the overdispersion (fit with an hourly
mean).

Deliverable: `scripts/flyby_dispersion.py`, `results/exposure/dispersion_SUMMARY.md` with the dispersion
distribution, the model comparison and corrected shares for T6's table.

Acceptance: reruns from the parquet files; every number traced to a CSV in `results/exposure/`.

## T8. Are chance hits independent? (diagnostic of the score)

Why: at a wrong place each flight test should be an independent chance hit (z > 4) with probability
`P_CHANCE` = 0.019, so hits per candidate ~ Binomial(n flights, 0.019). Four of the five false "located" so far
came from the same sound counted several times (circling aircraft, a formation; also ADS-B / TIS-B
duplicates). We need to know whether more such correlation remains. See `docs/data_science.md` sections 1-2.

Sample: the 10 synthetic recordings (`results/e5c/case*/spec.npz`, `loudness.npz`) against their own day
(`data/adsb_20250715_conus_low.parquet`); per recording 200 random wrong (place, start) pairs at least 5 km and
5 min from the truth, inside the search box and window. Use `full_score` from `scripts/tbd_search.py` as it is
(do not change it); its details give the found flights and the tested count.

Method:
- per candidate: n tested, k found. Compare the distribution of k with Binomial(n, p) at the pooled p:
  dispersion index, and a goodness-of-fit test with candidates clustered by recording;
- clustering: do hits concentrate on a few aircraft (the same hex found at many wrong places), on certain
  times, or on certain areas? List the aircraft found at the most wrong places with their track type
  (circling, straight, formation, duplicate id);
- the pooled p per recording, and its spread across recordings (is 0.019 from one real recording typical?).

Deliverable: `scripts/chance_hits.py`, `results/chance_hits/SUMMARY.md` with the table per recording, the
dispersion result, the top repeat aircraft and what makes them repeat.

Acceptance: at least 1,500 candidates in total; at most 2 CONUS processes; numbers traced to a CSV.

## Not for the intern

Verdict calibration, the negative runs and the scoring rules (in progress by Claude). T1 (two-stage dense
search) in `docs/intern_tasks.md` is still open; it is a coding task, lower priority than T5 and T6.

## Review notes (2026-11-08, after PRs #5-#9)

Important change on the base branch: commit 5a69dc0 fixed a bug in `full_score` (spatial baselines were
cached per aircraft, so the pieces of a multi-piece track reused the first piece's baseline). Every result
that calls `full_score` and was computed before it is stale. Rebase on `claude/focused-pasteur-t7yn72`
before rerunning. Details: `docs/data_science.md` section 2.1.

- **T8 (#9)**: good analysis. Rerun `scripts/chance_hits.py` on the rebased branch and update the summary: the
  repeat aircraft you found (17-25 track pieces, circling trainers) are exactly what the bug inflated, so the
  overdispersion and the 4-6 % chance rates in busy recordings may shrink. Report old vs new side by side.
- **T7 (#8)**: merge-ready after T6. Fix the links in `dispersion_SUMMARY.md` (`file:///Users/...` -> relative
  paths). The useful number is the window share (P(>= 2 close props in a daytime 30 min window) = 1.9 % of
  CONUS cell-windows), not the T6 mean-threshold share.
- **T5 (#7)**: per-recorder offsets are right. Merge as preliminary. Next (optional): measure `p_heard` as the
  hit rate of our own detector, `flight_z` > 4 from `scripts/tbd_search.py`, at the true site position for each
  pass in `passes.csv` (rebased code), next to your automated-detector labels.
- **T1 (#5)**: the comparison table is what was needed. Claude merges it after the running evaluation, then
  reruns the benchmark on the fixed scoring.
- General: keep doing what worked this round (every number traced to a CSV, tests that recompute the
  summary's figures, provenance statement).

## Next tasks (2026-11-08, after the baseline fix)

Rebase on `claude/focused-pasteur-t7yn72` first (commit 5a69dc0 or later). Same rules as above: every number
traced to a committed CSV, a test that recomputes the summary's figures, a provenance line (automated vs human).

### T9. Hit rate of our own detector at the true place (calibrates `p_heard`)

Why: `p_heard(r)` (0.8 under 2.5 km, 0.3 beyond, `scripts/tbd_search.py`) is the probability that **our**
detector finds a flight at the right place: `flight_z(...) > Z_FOUND` (4). T5 measured an automated
ADS-B-guided detector, not this one. Now that the baseline bug is fixed, measure ours.

Sample: (a) every pass in `results/eclipse_pilot/passes.csv` (126 passes, 14 sites, true site position, recorder
clock offset from `recorder_offsets.csv` applied to the start time); (b) every prop/rotor/unknown aircraft within
9 km of the truth in the 10 synthetic cases (`results/e5c/case*.json`, `rendered`; use `full_score`'s own track
pieces: `flights(...)` + `trim`, one evidence per sound source as in `full_score`).

Method: for each pass, z = `flight_z` at the true (place, start); found = z > 4. Fit P(found | slant range) (logistic
on log range, site/case bootstrap), separately for real (a) and synthetic (b). Report the step values that would
replace 0.8 / 0.3 and the 2.5 km cut, and how (a) compares with (b) (is the synthetic audio easier?).

Deliverable: `scripts/detector_hit_rate.py`, `results/detector_hit_rate/` (per-pass CSV, fit, plot with its plot
data, SUMMARY.md).

### T10. How many strong sounds have no ADS-B aircraft? (prior for an "unexplained sound" term)

Why: the score never penalises a candidate place for leaving a strong sweep in the recording unexplained
(`docs/data_science.md` sections 1 and 5; at Denver's wrong winner the strongest sweep, z 26, was unexplained).
A penalty needs the base rate: at the **true** place, what share of strong sweeps come from aircraft that ADS-B
does not show (no transponder, outside coverage, or not aircraft at all)?

Sample: the 14 Eclipse sites of T5 (1 h each) and the 10 synthetic cases. Strong sweeps: `curve_map(sp)` maxima
with z > 10, at least 20 s apart (as `strong_sweeps` in `scripts/explain.py`).

Method: for each strong sweep, is there an ADS-B prop/rotor whose heard closest approach at the true place (with
the recorder offset) is within 10 s, and is it found by `flight_z` > 4? Classify: explained-and-found, explained-
not-found, unexplained. For unexplained ones, look at the spectrogram (save the panel images, label by eye:
aircraft-like / road vehicle / other) and say who looked. Report the unexplained share per site with a site
bootstrap, and by sweep strength (z 10-20, 20+).

Deliverable: `scripts/unexplained_sweeps.py`, `results/unexplained_sweeps/` (per-sweep CSV with labels, panels,
SUMMARY.md).

### T11. First blind runs on real recordings (Eclipse)

Why: everything so far is synthetic audio. The 6 T4 sites with a matched prop flyby are our first real test.

Setup: for each of the 6 sites (`results/eclipse_pilot/labels.csv`, source `spectrogram`), a 30 min excerpt that
contains the matched flyby; spectrogram and loudness as in `scripts/e5_blind_synthetic.py`; ADS-B of the day for a
box of 30 km half-width centred on a point **15 km from the site in a random direction** (so the box centre is
not the answer); start window +-1 h around the file's nominal time. Run `scripts/tbd_search.py` with `--truth`
and `--true-start` only for the error columns.

Report per site: verdict, p, position error, start error (compare with the recorder offset), and the explain
figure (`python scripts/explain.py SPEC LOUD DAY --center ... --point truth ... --point winner ...`, which saves
its plot data). Do not tune anything on these 6: they are a test set. At most 2 parallel runs.

Deliverable: `scripts/eclipse_blind.py`, `results/eclipse_blind/` (per-site JSON lines, explain figures + data,
SUMMARY.md).

Order: T9 and T10 first (they feed the scoring), T11 after (wait for Claude's message that the code is frozen
for the test, since the shortlist may still change).

### T12. Bug hunt: caches and keys (review + tests, no behaviour change unless a bug is proven)

The baseline bug was a cache keyed by the wrong thing (aircraft hex instead of track piece). Look for the same
class of bug everywhere: dicts and caches keyed by hex, `id()`, rounded floats or names (`earshot/trackscore.py`
`_MAX3`, `bases` in `scripts/tbd_search.py`, `StageCache` keys in `earshot/runtime.py`, `mark_formations`, the
per-hex dedupe in `full_score`, `nearest_templates`), mutable defaults, pieces of one aircraft treated as one,
off-by-one in time windows (`inside`, `trim`, `tol`). For each suspect: a failing test that shows the bug, or a
short note why it is fine. Fixes in separate commits, each with its test. Deliverable: `docs/bug_hunt.md` (table:
place, suspicion, verdict, test) + tests. Do not change scoring constants.

### T13. Refactor: split `scripts/tbd_search.py` (identical results)

It holds the acoustic maps, the shortlist proxy, the score, the local search and the CLI (~470 lines). Move the
library parts into `earshot/search.py` (maps + proxy + score + local search); keep `scripts/tbd_search.py` as the
CLI only, importing from there (keep the old names importable from `tbd_search` for the other scripts). Prove
"identical": a test that runs `full_score`, `shortlist` and `local_search` on a fixture before/after and compares
exactly, and one e5c case end to end with the same result. Wait until T1 (#5) is merged.

### T14. Result schemas

The pipeline writes `tbd.json`, `cases.jsonl`, `negatives_*.json`, `benchmark_*.json`, `timings.json`, explain
`.json` / `_plot.npz`. Their fields are only defined by the code that writes them. Write `docs/schemas.md` (one
table per file: field, type, unit, meaning, which script writes it) and `earshot/schemas.py` with a small
validator (plain Python, no new dependency) plus a test that validates every committed results file of each kind
(report, do not "fix", files that fail; old versions may differ: say which).

### T15. Writing: the method in two pages, with one figure

`docs/method.md` for a reader who has not seen the code: what goes in (audio, day of ADS-B, a box and a time
window), the acoustic maps, the shortlist proxy, the score (the per-flight table in `docs/data_science.md`
section 1), the local search, the verdict, and the evaluation (synthetic cases, null runs). One pipeline diagram
(SVG, drawn by a script with its data kept, as for the other figures). Every number cited from a file. No
results claims beyond `docs/data_science.md` and the latest `results/e5c_runs/*`.

Suggested order for the intern: T9, T10, T12, T14, T15; T13 after #5 is merged; T11 when Claude freezes the code.

### T16. Sweep features: time, speed, distance and symmetry of each flyby (solving + data science)

Why: the cheap first pass matches each flight to 15 coarse curve templates within +-15 s, and misses the true
area at Denver (rank 2011), Seattle (106), Ames (205). A clean flyby sweep carries more: its steepest point is
the closest approach (time t_cpa, loudest there); the pitch ratio before/after gives the speed,
f_before / f_after = (c + v) / (c - v); the steepest log-slope gives the distance, |d ln f / dt|max = v^2 / (c r);
and a straight constant-speed pass is point-symmetric around t_cpa (asymmetry = turning, climbing, or a road
vehicle). Claude will use these to match flights in the first pass; you build and validate the extractor.

Build `earshot/sweeps.py`: from a `Spectrogram`, list strong sweeps (start from `curve_map` maxima z > 10, as
`strong_sweeps` in `scripts/explain.py`), trace each ridge (`earshot/ridges.py` has ridge tools), and return per
sweep: t_cpa, f_centre, v, r, symmetry score, harmonic count, strength, and an uncertainty for t_cpa, v, r.

Validate (the core of the task): on the 10 synthetic cases, every rendered prop within 6 km has a known truth
(`results/e5c/case*.json` `rendered`: hex, type, rmin; speed and t_cpa from the ADS-B track with
`earshot.score.predict_curve` at the true position and start). Match sweeps to rendered aircraft and report
errors of t_cpa (s), v (m/s), r (m) against slant range, with the uncertainty calibration (do 68 % of truths fall
within +-1 sigma?). Then the same on the 8 matched Eclipse flybys (`results/eclipse_pilot/labels.csv`, recorder
offset applied). Also: share of strong sweeps that are not aircraft (road clutter in the synthetic audio is
rendered too: check its symmetry scores).

Deliverable: `earshot/sweeps.py` with tests on a rendered single flyby (known v, r, t_cpa), `scripts/sweep_accuracy.py`,
`results/sweep_accuracy/` (per-sweep CSV, error plots with plot data, SUMMARY.md).

### T17. Helper: one-command case report

`python scripts/case_report.py results/e5c/case005_denver` writes `results/reports/case005_denver.md` (+ figures):
verdict, error, the top candidates, the explain figure and per-flight table (`scripts/explain.py`), the
simulate-and-compare figure (`scripts/simulate_compare.py`), the true area's rank in the shortlist, timings.
Reuse the existing scripts (call them, do not copy their code). Make it work for a negative run directory
(`results/negatives/...`) too (no truth: compare the winner with the runner-up).

### T18. More synthetic test cases (data; no search code involved)

10 cases is too few. Generate 40 more recordings with `scripts/e5_blind_synthetic.py`'s rendering step only
(wav -> `spec.npz`, `loudness.npz`, truth json): cases 10-49, the 10 existing regions plus 10 new ones you add
to `REGIONS` in `scripts/e2_real_traffic.py` (mix: busy metro, small-town GA airport, rural; give lat, lon,
elevation and why chosen), on 2025-07-15 and, for half of them, 2025-01-15. Add a `--render-only` flag to
`e5_blind_synthetic.py` (no search). Commit the truth jsons and a table of the cases (region, n tonal / jets,
props within 2.5 km); the audio and .npz stay local (gitignored), give their location. Claude runs the search on
them once the code is frozen.

### T19. Real recordings with ground truth: what else exists? (survey)

Beyond Eclipse Soundscapes: find public outdoor recordings with exact position and UTC time near GA traffic in
the US, 2022 or later (ADS-B archives exist from then): research datasets (bioacoustics networks with
AudioMoths, noise-monitoring stations near airports, citizen science), licence, how many hours, recorder,
clock accuracy, how to download. Rank by usefulness for a blind test. `docs/real_data_survey.md`; do not
download more than a sample per source. Do not collect anything that identifies private people.

Suggested order now: T16 first (it unblocks the shortlist work), T9, T10, T18, T12, T17, T14, T19, T15; T13
after #5 is merged; T11 when the code is frozen.

### T20. Research task: a complete error model of the pipeline

Goal: every random quantity in the method written down as a probability model with measured parameters and
uncertainties, then combined into a prediction of when localization works, checked against what happened.
This becomes the statistics chapter of the final report. Work on the rebased branch (after commit 9d76028).
Output: `docs/error_model.md` (the model, one section per quantity, each with: definition, how measured,
sample, estimate with CI, dependence on range / aircraft type / noise, file), `earshot/error_model.py` (the
fitted parameters and the functions below, no search code), `results/error_model/` (CSVs, figures with plot
data), tests that recompute every number in the doc.

Quantities (reuse T8, T9, T10, T16, T5 results where they exist; say which, and re-measure where the code changed):

1. **Measurement errors of one flyby** (from sweeps, T16): standard error of closest-approach time, speed,
   distance and pitch, as functions of slant range and signal strength; bias; are the stated sigmas
   calibrated (coverage of +-1 / +-2 sigma)? Synthetic and real separately. Include the octave-error rate.
2. **P(not hearing a plane that is there)**: 1 - P(found) of our detector (`flight_z > 4`) at the true place, by
   slant range, aircraft class, altitude, background level (T9). Logistic fit with site/case bootstrap.
3. **P(hearing a plane that is not there)** (false hit): P(`flight_z > 4`) at a wrong place, per flight (T8 after
   the baseline fix: 0.12 %), and at the search's own winners (look-elsewhere: the rate among flights credited
   at wrong winners of the e5c and null runs, `results/e5c_runs/*v5*`). Is it constant or does it depend on
   traffic density, range, aircraft type?
4. **P(a strong sound has no ADS-B aircraft)** (T10): unexplained sweeps at the true place, by strength.
5. **P(an aircraft is missing from ADS-B or mispositioned)**: compare `adsb.lol` with the rendered/expected
   traffic where possible (TIS-B duplicates, gaps, coverage holes from T6); position and time error of ADS-B
   points (jitter between consecutive reports).
6. **Recorder clock offset**: distribution (T4/T5), per recorder constant vs drift.
7. **P(another place matches better than the truth)**: the look-elsewhere probability. Model the maximum score
   over wrong (place, start) pairs as a function of the number of flights in the box, the size of the search
   (cells x starts, effective number of independent candidates given the ~300 m / ~5 s peak width), and the
   false-hit rate (3). Fit its distribution from the null runs (`results/e5c_runs/negatives_v5*.json`) and from
   wrong candidates in the e5c runs; give P(max wrong >= s) as a function of s. Then for each e5c case: the
   truth's score s_true (from `scripts/explain.py`) and the predicted P(some wrong place >= s_true).
8. **Prediction and check**: from 2, 3 and 7, a formula/simulation for P(correct and located) given a recording's
   traffic (number of props within 1, 2.5, 5 km, jets within 3 km, search size). Validate on the 10 e5c cases,
   the 40 T18 cases once run, and the null runs: calibration plot (predicted vs observed), Brier score. Combine
   with T7's flyby-count distribution to predict the share of US daytime 30 min recordings that would be
   located.

Rules: define every sample from the data you have, not from what the method found; intervals by site / case /
recording, not by pass; separate synthetic from real; say what is assumed (independence, constant rates) and
test it where possible (T8 did this well). Every number traced to a committed CSV. Start with 2, 3 and 7.

## Tasks of 2026-11-10 (after v6.2 and the command line)

State: the method is frozen at v6.2 and has one front door, `python -m earshot verify | locate`
(`earshot/cli.py`; README). Work against `claude/keen-johnson-npwf7r`, one PR per task. These tasks are
repetitive on purpose: follow the steps, change no scoring code (`earshot/locate.py`, `earshot/evidence.py`,
`earshot/verdict.py`), and when something fails, report it with the output instead of working around it.
At most 4 searches in parallel (each uses ~0.6 GB); a background job may run 2 hours, so run batches in
steps (`scripts/rerun_evals.sh` shows how; every runner has `--resume`).

### T21. Move the history scripts out of the way (no behaviour change)
`scripts/README.md` lists 30 scripts under "History". Move them to `scripts/history/` with `git mv`, one commit
per group (old pipeline; e1-e4 experiments; rescoring helpers; old data fetchers).
- Each moved script finds the package through `sys.path.insert(0, <repo root>)`: after the move the path is one
  level deeper; also add `scripts/` to the path, since several import each other or `e2_real_traffic.REGIONS`.
- `benchmark_search.py`: tests import its `fixture` and `write_fixture`. Move those two functions to
  `tests/helpers.py` first (own commit), then move the script.
- Fix every reference: `grep -rn "<script name>" tests docs README.md scripts`.
- Check: `python -m pytest tests -q` passes with the same number of tests as before; for each moved script,
  `python scripts/history/NAME.py --help` (or importing it) does not fail on an import.
Deliverable: the PR, with a table script -> new path -> how it was checked.

### T22. Held-out test: 40 recordings the method has never seen (the first honest success rate)
The 10 cases in `results/e5c` were used to develop every version. Cases 10-49 are new places and times in the
same 10 regions (`e5_blind_synthetic.py` picks them from the case number). Do not look at intermediate results
to change anything; this is a test.
1. Blind, start unknown within +-1 h (renders each recording first, ~3 min each; a search takes 10-60 min):
   `python scripts/e5_blind_synthetic.py data/adsb_20250715_conus_low.parquet results/e5h --first 10 --cases 10 --resume`
   and the same with `--first 20`, `30`, `40` in parallel; repeat the command after a time limit, it resumes.
2. Start known from a timestamp: the same four commands with `--time-tol 5`.
3. Claims: `python scripts/verify_eval.py --cases results/e5h --out results/verify_eval_heldout`
   (the glob in `main` reads `case0*.json`; extend it to all cases in a small first commit).
4. Nulls for these recordings are not needed yet.
Deliverable: `results/e5h/cases.jsonl`, `cases_time5.jsonl`, the truth JSONs, `results/verify_eval_heldout/`
(no audio, no .npz), and `results/e5h/SUMMARY.md`: per case the number of props within 2.5 km, the three
verdicts and position errors; then the rates (located and correct, located and wrong, ambiguous, no match) with
Wilson 95 % intervals, next to the 10 development cases. A "located" more than 1 km from the truth is the most
important thing to report: list each one with its explain figure
(`python scripts/explain.py --case results/e5h/caseNNN_REGION`).

### T23. Real recordings: verify and locate on the Eclipse sites (test set, do not tune)
The first real-data test of the command line. For every site of `results/eclipse_pilot/passes.csv` with at
least one prop heard within 2.5 km (T5), take the 30 min of audio around that pass and the ADS-B of the day.
1. True claim: `python -m earshot verify AUDIO DAY --lat SITE_LAT --lon SITE_LON --time START --time-tol 60`
   (recorder clocks are off by up to a minute; with the recorder's offset from `recorder_offsets.csv` applied,
   also run it with `--time-tol 5`).
2. False claims, same audio: 20 claims per recording, 5-25 km away and/or 10-45 min off (fixed seed).
3. Locate with the timestamp: `python -m earshot locate AUDIO DAY --near LAT LON --radius-km 30 --time START
   --time-tol 60`, with `--near` 15 km from the site in a random direction.
Deliverable: `scripts/eclipse_verify.py`, `results/eclipse_verify/` (JSON per run, no audio) and `SUMMARY.md`:
per recording the verdict, p, score, the aircraft line the command prints, position error for locate; then how
many true claims are supported / undetermined / contradicted, and how many false claims are supported. A
contradicted true claim or a supported false claim gets its explain figure and one paragraph on what happened.

### T24. Follow the README on a clean machine
Fresh clone, fresh Python environment, only what the README says. Note every step that fails or is unclear
(missing package, wrong path, a command that needs data the README does not explain how to get). Run the
example end to end on one case of `results/e5c` (render it with `scripts/render_e5_cases.py`).
Deliverable: a PR that fixes the README only, and `docs/readme_check.md` with the transcript.

### T25. Aircraft type table from ICAO Doc 8643 (data entry, no behaviour change)
`earshot/adsb.py` decides jet / prop / rotor with two regular expressions ("rough working list"). Build
`earshot/data/icao_types.csv` (designator, engine type J / T / P / E, engine count, class L / H / G / A, a
source column) for every type that appears in the three ADS-B days we have, and `engine_class_8643(type)`
beside the existing `engine_class` (do not replace it). Report: how many types and how many flights change
class between the two, as a table (`results/icao_types/diff.csv`), with the 20 most frequent changes.
Claude decides afterwards whether to switch: it changes results.

Suggested order: T22 (the number we most need), T23, T21, T24, T25.
