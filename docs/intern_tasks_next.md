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

## Not for the intern

Verdict calibration, the negative runs and the scoring rules (in progress by Claude). T1 (two-stage dense
search) in `docs/intern_tasks.md` is still open; it is a coding task, lower priority than T5 and T6.
