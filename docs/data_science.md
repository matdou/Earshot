# Data science notes: assumptions, distributions, findings

The lab notebook, in order of discovery: which assumptions the score rests on, what the data said about them,
and what broke. Each finding cites its source.

**Read this first (2026-11-12).** The code was cut down to one pipeline: `verify` and `locate` with a p-value
counted on the recording (sections 4.8 and 4.9, both current). Sections 2, 3.3, 3.6 and 4.1-4.6 are about the
earlier blind search and its union-bound verdict; that code, its scripts and its result files were removed and
are in git history (last commit with them: `1735228`). Section 3 (measured distributions), 4.7 (real flybys),
5 and 6 still describe the score as it is. Paths such as `scripts/tbd_search.py` now mean `earshot/locate.py`.

## 1. What the score assumes

`full_score` (`scripts/tbd_search.py`) is a sum of log likelihood ratios, one per flight passing a candidate
place, plus jet loudness timing. It treats each flight as an independent trial:
- at the right place, a flight is "found" (spatial-contrast z > 4) with probability `p_heard(r)`: 0.8 under
  2.5 km slant range, 0.3 beyond (guessed, see 3.1);
- at a wrong place, with probability `P_CHANCE` = 0.019 (measured: 733 flight tests at 50 wrong candidates,
  Oyster Bay, real recording);
- so at a wrong place the number of chance hits among n flights should be about Binomial(n, 0.019).

The verdict compares the winner with the other refined candidates (exponential tail fit, `final_verdict`).

What each tested flight adds (natural log units):

| Flight passing the candidate | heard | not heard |
|---|---|---|
| prop within 2.5 km slant range | +3.74 | -1.59 |
| prop at 2.5-9 km | +2.76 | -0.34 |
| jet within 3 km (loudness peak within 10 s) | +1.67 | -1.45 |

So absence is counted, but weakly: one heard flight outweighs two close misses, so a 2-plane recording can
still match a place where 3 planes pass (+7.5 - 1.6). And absence is only counted one way: a strong sound
in the recording that the candidate's flights do not explain costs nothing (section 5).

## 2. False "located": what caused them

| Batch | False "located" | Cause | Fix |
|---|---|---|---|
| e5c synthetic, true windows (`results/e5c_runs/cases_dense_v1.jsonl`) | 3 | one circling trainer split into several track pieces, credited 4-6 times | one piece of evidence per aircraft |
| other-day traffic, Seattle vs 2025-07-12 (`results/e5c_runs/negatives_otherday.json`) | 1 | three P51s flying 70-100 m apart (airshow formation) credited as three flights; lead 10.9 | one evidence per sound source (`mark_formations`, 150 m median separation) |
| other-day traffic, Atlanta vs 2025-07-12 (same file) | 1 | plain coincidence: two prop hits (DA40 at 5 km z 10.1, C172 at 1 km z 6.1), best score only 5.1, lead 3.3; the tail fit gave p 0.011 | open: verdict calibration (section 4) |

Lesson: 4 of 5 came from **broken independence**: the same sound source counted several times. The
binomial assumption in section 1 is only as good as the definition of "one flight". Found while fixing the
formation: many aircraft appear twice in ADS-B (an ICAO hex and a `~` TIS-B id), so they were also
double-counted; the same fix merges them. There may be more such correlations (section 5, T8).
The fifth shows the other weakness: the p-value of the winner is too optimistic.

### 2.1 The baseline bug (2026-11-08): the biggest single cause of wrong winners
`flight_z` compares a flight's brightness at the candidate with the same flight seen from 8 points 1.5 km
away (the spatial baseline). `full_score` cached that baseline under the aircraft's hex, so an aircraft split
into several track pieces (circuits, ADS-B gaps) reused the first piece's baseline for the others, which fly
different paths. Found with `scripts/explain.py` on Denver (truth vs winner, `results/explain/`).
Rescoring the old top-10 candidates with one baseline per piece (`results/e5c` checkpoints, before the rerun):

| Case | truth, old -> fixed | old winner, old -> fixed | best of old top-10 wrong, fixed |
|---|---|---|---|
| Los Angeles | 26.6 -> 32.4 | 5.4 -> -15.1 | 1.4 |
| Seattle | 17.6 -> 23.7 | 7.3 -> -1.8 | 3.7 |
| Denver | 7.1 -> 7.1 | 6.3 -> -0.9 | -0.9 |
| Ames | 7.1 -> 7.1 | 5.5 -> -2.9 | 3.4 |
| Atlanta | 0.8 -> 5.2 | 2.4 -> -5.2 | 1.5 |
| Wichita (correct) | 9.9 -> 20.7 | same point | 1.7 |
| Chicago, Dallas | unchanged | unchanged | |
| NY | 1.6 -> 1.6 | 13.9 -> 2.7 | 10.3 (near the truth area) |

Wrong winners were made of coincidences on aircraft with several pieces, exactly the busy circling traffic.

Independent confirmation (intern T8, PR #9 at 16b569e, `results/chance_hits/`): the same 2,000 random wrong
(place, start) candidates on the 10 synthetic recordings, before and after the fix: chance hits 331 -> 13,
per-flight chance rate 3.1 % -> 0.12 % (CI 0.04-0.21 %), candidates with >= 3 hits 15 -> 0, and the hit count
per candidate now fits Binomial independence (chi2 p = 0.96; before p = 3e-9). Spot check by Claude: 8 of 13
candidates rescored to the same value with our code; the other 5 differ because T8 cut the flight tracks over
a different time window (same conclusion).
Consequence: `P_CHANCE` = 0.019 was measured with the bug. At random wrong places the rate is now ~0.1 %;
the relevant rate is at the search's own refined winners (look-elsewhere), to be re-measured on the v4
null runs before changing the constant.
Fixed in commit 5a69dc0 (baseline key = hex and piece start).

**End to end it got worse first** (`results/e5c_runs/cases_dense_v4_piece_baseline.jsonl`): Chicago correct
(93 m), Phoenix correct (237 m, was 73 m), **Wichita lost** (correct 146 m -> 20 km off), and **two false
"located"**: Ames (score 3.4, p 0.027, 20.6 km off) and Los Angeles (score 2.1, p 0.034, 48 km off). Two causes:
1. Choosing which 10 candidates get the local search by the score at the shortlist cell centre fails: the
   score peak is a few hundred metres wide and the centre can be 1-1.5 km from the truth. Wichita: the true
   area's centre scores -2.4 (1.4 km off), rank 67 of 100, never refined, while the truth scores 20.7. The
   bug used to hide this by inflating scores everywhere, near the truth too. Fix in test: a cheap probe
   around each shortlisted point (5 x 5 at 750 m, +-10 s) to choose the 10.
2. The verdict's tail fit now sees mostly negative runner-up scores, so a winner at +2 looks exceptional.
   A score of 2-3 (one heard flight) cannot be "located". Needs the empirical null (v4 negatives running)
   and a floor on the score.

### 2.2 v5 (probe, +-5 s proxy, two-stage local search) and the width of the score peak
`results/e5c_runs/cases_dense_v5_probe.jsonl`: **4 of 10 correct, 3 "located", 0 false located**: LA 79 m (p
0.001, lead 32.8; first busy-metro success), Wichita 218 m (lead 17.3), Chicago 209 m (lead 9.3), Phoenix 222 m
(no match, lead 1.0). Seattle and Ames now reach the shortlist (67th) but the probe misses them: their
shortlist points are 1.4-1.5 km and (Ames) 30 s from the truth.
Peak width at the Seattle truth (score 23.7; mean over 8 directions): 19.2 at 125 m, 12.4 at 250 m, -2.8 at
500 m, -7.4 at 1 km; 11.2 / -0.7 at +-5 s, about -10 at +-10 s. A peak ~250 m and ~5 s wide.
**Test artifact found:** the search tries starts every 10 s from `--t-from`, and `e5_blind_synthetic.py` set
`--t-from` = true start - 1 h, so the true start was always exactly on the grid. With a real recording it can be
5 s off, where the score has already halved. Every timing result so far is flattered by this. Fixed: a random
0-10 s shift of the start grid per case (commit after v5). To do: the same in `benchmark.py`; a search that
does not need to land within 5 s (finer start steps where it matters, and a smoothed score for the coarse
stages, e.g. each flight allowed a few seconds of slack, then the exact score at the end).
Slack test at the Seattle truth (each flight's curve may shift +-S s, brightness = max over shifts, baselines
the same): S = 0: 250 m 12.4, 500 m -2.8, 10 s -9.6; S = 12 s: 250 m 7.0, 500 m -0.1, 10 s 22.2. Wrong places
unchanged (-4.0, -3.5, -10.7). Slack removes the time sensitivity, not the spatial one: 500 m changes each
flight's closest-approach distance and so its Doppler shape. The spatial peak (~300 m) needs the shortlist
point to land closer (sweep features, T16) or a denser probe (375 m: ~3x cost).

### 2.3 First real recording (a phone memo in New York City, 2026-11-07; position known afterwards, not stored)
Blind search (80 km box, start +-1 h, then +-2 min around the file's timestamp as start or end): "no match"
every time, best scores 4.9-6.9. Diagnosis at the true position (`scripts/explain.py`, results kept out of git):
- the file timestamp is the recording **start** (the clear sweep at 385 s is a Cirrus SR22 passing 1.1 km away,
  heard at 388 s, z 9.3 at the true point: the model matches the one tracked flyby correctly);
- the truth scores only 3.1: one tracked aircraft within 3 km in 20 min; of the 6 loud events, 2 have no ADS-B
  aircraft within 10 km (probably helicopters over the Hudson), 3 are jets 6-10 km away (outside the 3 km jet test);
- the search's answer (4.9) wins on 4 coincidental jet times and leaves the z 27 sweep unexplained, for free.
Lessons: penalise strong sounds a candidate does not explain (here it would likely have put the truth first,
still "ambiguous", which is right with one flyby); trust a phone clock (search +-2 min); one tracked flyby in
20 min is typical outside busy airspace (T7), so this recording is near the method's floor.

## 3. Measured distributions and rates

### 3.1 Detection probability vs distance (preliminary)
Intern T5 (PR #7 at 2da94e9, `results/eclipse_pilot/passes.csv`: 126 ADS-B passes within 8 km at 14 Eclipse
sites, automated ADS-B-guided detector with a +-30 s window, not yet our own detector). Props (70 passes):
7/7 heard under 1.5 km, 8/16 at 1.5-2.5 km, 1/1 at 2.5-3.5 km, 8/13 at 3.5-5 km, 10/33 at 5-8 km; logistic fit:
93 % at 1 km, 70 % at 2.5 km, 37 % at 5 km, 50 % range 3.8 km (site bootstrap 2.8-5.9 km). Jets (56): 15/15
under 3.5 km. Compared with our guesses (props 0.8 under 2.5 km, 0.3 beyond; jets 0.8 / 0.15 within 3 km):
props roughly in line, jets detected more often than assumed. Small samples per bin; the first draft's bin
table (5/5 at 2.5-3.5 km) was wrong, as checked against the CSV.
Caveat on the window: a fixed +-30 s window around ADS-B time drops real matches at a recorder whose clock
drifts (ESID 426: three props at +54..+71 s in the first draft, consistent with a ~+57 s clock, now "not
heard"). Better: estimate each recorder's offset from its close passes, then match tightly around it.
Caveat: the quantity `p_heard` stands for is the hit rate of **our** detector (`flight_z` > 4) at the true
place; the next measurement should run that directly on these recordings.

### 3.2 Chance hit rate and the look-elsewhere effect
(Both numbers below were measured before the baseline fix, section 2.1; to be re-measured.)
- `P_CHANCE` = 0.019 at unrefined wrong candidates (Oyster Bay).
- At refined wrong **winners** the chance "found" rate is 19.6 % (`docs/feasibility.md`, chance-rate
  section): searching hard for the best place selects coincidences. Any per-flight rate must say at which
  stage it was measured. Re-scoring with 19.6 % was too blunt (it also killed the true positives); not used.

### 3.3 Null distribution of the winner's lead
Lead = winner's score minus the next distinct candidate's (same search effort).
- correct winners (3 of 10 synthetic cases): 7.8 (Chicago), 6.1 (Phoenix), 2.8 (Wichita);
- wrong winners on true windows (7): at most 2.1;
- nulls, wrong time -4 h (10, `results/e5c_runs/negatives_dense_v2.json`): at most 6.0;
- nulls, other-day traffic (20, before the per-source fix): 10.9 (Seattle formation), 5.9, 3.3, the rest
  under 3.
With 30 nulls the smallest attainable empirical p is about 1/31 = 0.03, and two nulls (6.0, 5.9) sit just
under Phoenix's 6.1. More nulls are needed before the lead alone can carry a verdict. Rerun with the
per-source rule in progress (`results/e5c_runs/negatives_v3_one_per_source.json`).

### 3.4 Exposure: how often close prop flybys happen
Intern T6 (PR #6, 10 km CONUS grid, 2025-07-15): about 4 % of CONUS area (7 % of the area with low-altitude
ADS-B coverage) gets on average at least 1 distinct prop within 2.5 km slant range per 30 min, about 1 % at
least 2. Caveat: altitude used above sea level, not above ground (undercounts high terrain, e.g. Denver);
the conversion "mean rate -> P(at least k)" assumes Poisson, untested (section 5, T7).
On the 10 synthetic cases no close-prop count separates found from not found: Los Angeles and Seattle
have the most close props (7 and 6 within 2.5 km) and fail because the true area never reaches the
shortlist. Shortlist recall, not exposure, is the gate there.

### 3.5 Recorder clocks
Intern T4 (PR #4, `results/eclipse_pilot/labels.csv`): acoustic minus ADS-B closest-approach time is within
-3.1 to +2.0 s on close passes at 4 of 6 sites; one recorder (ESID 377) about +52 s. Blind searches must allow
about a minute of clock error. T5 measured different offsets for some of the same sites (e.g. 910: +37 s vs
0.0 s); its wide matching window (+-95 s) likely admits coincidences. Treat T4's values as the reference.

### 3.6 Shortlist recall (first pass)
Rank of the true area among distinct shortlist picks (100 are scored), from each case's cached first-pass
tables (`results/e5c/*/tbd/.cache`, scratch analysis): Chicago 0, Wichita 0, NY 3, Phoenix 5, Dallas 7, LA 44,
Seattle 106, Ames 205, Atlanta 251, Denver 2011. The first pass counts a tone above z 3 within +-15 s of a
flight's predicted time; 16-40 % of moments have one, so z 33 counts like z 3. Denver: graded strength
(chance of a tone at least that strong) 2011 -> 1035; with a +-5 s window 675; both 326. Other cases pending.

## 4. Open: calibrating the verdict

Evidence the tail-fit p is fragile: with one evidence per sound source (`results/e5c_runs/cases_dense_v3_one_per_source.jsonl`)
every winner of the 10 synthetic cases is unchanged (same places, same 3 correct at 73-146 m), Chicago's lead
moves only from 7.8 to 7.4, yet its p goes from 0.011 ("located") to 0.063 ("ambiguous"): the p depends on
the scores of the runner-up candidates, not only on the winner's margin.

The winner is the maximum over thousands of correlated (place, start) scores. An exponential tail fitted to
the other refined candidates is not a valid null for it: Atlanta-vs-07-12 got p 0.011 with no aircraft at the
answer. Plan: an empirical p-value from full-pipeline null runs (wrong time, other days' traffic), on the
lead and on the score, with the same search effort as the real run. Extreme-value (Gumbel) fits only if the
empirical tail is too thin.

### 4.1 v5 null runs: 30 full-pipeline nulls (2026-11-09)
`results/e5c_runs/negatives_v5_probe.json`, compared with the true cases by `scripts/history/null_calibration.py`.
Each of the 10 synthetic recordings searched exactly as in e5 (same 60 km box, 2 h window), three ways with every
answer wrong: window 4 h early (10), traffic of 2025-07-12 (10) and of 2025-01-15 (10), same clock time.
- Null winning score: max 18.9, 90th percentile 10.3, median 5.5. Lead: max 6.9.
- The busy-jet regions dominate the tail: the three Chicago nulls are the top three (18.9, 14.8, 13.6), then
  Dallas 9.9 and New York 9.6. Their winners are jet/loudness matches (`found` empty, `jets` 7/8 to 13/16), not
  prop hits. Their score is almost all the loudness term (18.9 of 18.9, 17.4 of 14.8 with a negative rest,
  13.6 of 13.6, 10.3 of 9.9, 10.3 of 9.6): in dense jet traffic the loudness-vs-jets agreement alone reaches
  ~19 by chance. A cap or a null-calibrated weight on the loudness term (T10 area) is the direct fix.
- The old tail-fit verdict gave **1 false "located" in 30** (Dallas -4 h: score 8.4, p 0.021), and "ambiguous"
  on the 18.9 Chicago null (p 0.076). It is not calibrated: p 0.02 at a score below the null median of busy
  regions.
- True cases (v5): LA 35.5 (79 m), Chicago 34.8 (209 m), Wichita 20.7 (218 m) are above every null in both
  score and lead (empirical p = 1/31 = 0.032 each, the floor with 30 nulls). Next: Dallas 15.9 (wrong, 2.8 km),
  Phoenix 11.5 (correct, 222 m, lead 1.0), New York 10.3 (wrong, 1.9 km): all inside the null range.

| rule for "located" | correct / wrong cases | false located in 30 nulls |
|---|---|---|
| old tail-fit p < 0.05 | 3 / 0 | 1 |
| score > 10 | 4 / 2 | 3 |
| score > 15 | 3 / 1 | 1 |
| **score > 20** | **3 / 0** | **0** |
| score > max null score and lead > max null lead | 3 / 0 | 0 |

Decision for v6: "located" requires score > 20 (above the null maximum 18.9 with a small margin) **and** an
empirical p <= 0.05 on the score against the null set; report p_emp = (1 + #nulls >= s) / (N + 1) instead of the
tail fit. Phoenix (correct, 11.5) becomes "ambiguous": the price of the floor. Caveats: 30 nulls bound the
false-located rate per run only to about 0-10 % (95 % upper limit 3/30 by the rule of three); the null tail
is region-dependent (busy jet airspace scores higher by chance), so a single global floor is conservative in
quiet regions and may be too low in busier ones than Chicago (New York at -4 h only reached 9.6, but
heavier hubs are untested). A per-region null (or a jet-density covariate) is the next refinement; the
50-case set (T18) will tell whether 20 holds.

### 4.2 v6: honest likelihood ratios and the union bound (2026-11-09)
Instead of a floor read off the nulls, the verdict now follows from probability: if every score is log LR with
E[LR | wrong answer] = 1, Markov gives P(LR >= t) <= 1/t per hypothesis and the union bound gives
P(best wrong LR >= t) <= N/t over the N hypotheses a search tries, whatever their correlation. So
p = N exp(-score) (`earshot.verdict.bound_verdict`); N = box area / (pi 250^2 m^2) x window / 5 s (the measured
width of the score peak) = 2.6e7 for 60 x 60 km and +-1 h, so "located" (p <= 0.05) needs score > 20.1. The
empirical floor of 4.1 (~19-20) falls out of the bound. What it takes is that every term is an honest likelihood
ratio, with every probability measured (`earshot/evidence.py`, `results/likelihood_fit/`):
- **Loudness: a point-process likelihood ratio.** Peaks are Poisson at the recording's own rate under H0; under H
  a background rate (profiled) plus one peak per jet with probability p_jet(r) at its heard closest approach.
  Missing peaks (about -p_jet each) and unexplained peaks (each costs log(lambda_b / lambda_0)) come from the one
  formula; the old fixed 0.15 chance rate (Chicago's recording: 0.20) is gone. Monte Carlo with unrelated peaks:
  P(LR >= e^3) 0.001-0.005 (bound 0.05).
- **Detection curves fitted** (`scripts/fit_likelihoods.py`) at the truth of 20 cases rendered only for the fit
  (results/e5fit, cases 100-119): props P(z > 4 | r) 0.92 up to 2 km, 0.47 at 4 km, ~0 at 8 km; jets 0.83 up
  to 1 km, 0.45 at 2 km, 0.12 at 4 km. Logistic in log r, capped at the close-range posterior mean (k+1)/(n+2)
  (a fit reaching 1.00 from 5 passes would make one close miss cost ~10). Real-data cross-check (Eclipse T5,
  a different detector): 95 % at 1 km, 46 % at 5 km for props.
- **Law of timing errors** (`scripts/timing_error_law.py`): 29 real Eclipse passes (offset minus recorder offset,
  anchors dropped): Laplace, b = 5.0 s, preferred by AIC over Normal (AIC 201) and Student-t (196); half within
  3.4 s, tails to 20 s. Synthetic detector: best shift sd 1 s, z peak 5 s wide. Props are tested at shifts
  -8..+8 s (2 s) and each flight's LR is **averaged over the Laplace prior** (mean 1 under H0 by linearity; taking
  the best shift instead let a place 1.6 km off score as well as the truth). Jets: Laplace kernel.
- **Chance rate of the tonal test by range**, measured at wrong hypotheses (random, and 200-1500 m from real
  tracks), per shift, exact upper 95 %: < 0.5 km 0.86 %, 0.5-1 km **2.0 %**, 1-2 km 0.68 %, 2-4 km 0.15 %,
  4-9 km 0.10 % (T8's 0.12 % at random places agrees for the far bins). A single rate let 7 trainers 0.5-1 km
  away in an airport pattern score 19.97 on a null (Atlanta vs 07-12, against helicopter sweeps); by range: 7.1.
`scripts/quick_check.py` (truth vs best false estimate, plus the truth with errors; minutes per case), LA:
truth 43.3, best false 8.0; start -5 / +5 s: 38.1 / 34.8 (before the allowance 8.4 / -6.8); 500 m off: 16.0.

**Re-scoring of the v5 runs** (`scripts/history/rescore_v6.py`: the v5 candidates of each run re-scored, the top 5
refined locally; no new search; `results/v6/SUMMARY.txt`):

| | v5 | v6 |
|---|---|---|
| nulls (30): false located | 1 | **0** |
| nulls: highest score | 18.9 | **9.9** (threshold 20.1) |
| nulls: ambiguous | 7 | 0 |
| true cases located (all correct) | 3 | 3: LA 79 m (51.0), Chicago 183 m (38.1), Wichita 222 m (27.3) |
| correct, just under the threshold | | Phoenix 144 m (19.1), New York 760 m (18.5) |
| honesty check, 6,000 random wrong hypotheses | | mean LR 0.42; P(llr >= 3) 0.0010 (bound 0.050), P(llr >= 5) 0.0002 (0.0067) |

Not located: Dallas, Atlanta, Ames, Denver score below 20.1 even at the truth (17.1, 9.2, 8.2, 13.7): too little
evidence, the honest answer. **Seattle's truth scores 38.7 but no v5 candidate came near it** (14.5 km off): a
search miss (shortlist recall), which a full v6 search may fix. The null margin is now large (max 9.9 vs 20.1),
so the threshold could be lowered only by a smaller N (a smaller box or window), never by tuning.
Caveats: the detection curves are fitted on renders (the renderer's physics), the timing law on 29 real passes;
re-scoring is not a fresh search (a v6 search explores more and its maximum over wrong answers is still bounded,
since N counts all hypotheses); the union bound is conservative (correlated hypotheses), so p is an upper bound.

### 4.3 Full v6 search (10 cases, 30 nulls) and what the audit changed (2026-11-10)
Fresh searches with the v6 score (`results/e5c_runs/cases_dense_v6_bound.jsonl`, `negatives_v6_bound.json`).

| Case | Verdict | Best score | Truth's own score | Limit |
|---|---|---|---|---|
| Los Angeles | located, 103 m | 52.8 | 43.3 | |
| Wichita | located, 183 m | 30.9 | 27.2 | |
| New York | located, 229 m | 20.7 | 20.2 | 0.6 above the threshold |
| Chicago | ambiguous, 262 m | 38.2 | 34.7 | verdict rule |
| Seattle | no match, 31.6 km | 6.7 | 38.7 | search (probe stage) |
| Phoenix | ambiguous, 144 m | 19.1 | 18.6 | evidence |
| Dallas | ambiguous, 202 m | 17.3 | 17.1 | evidence |
| Denver | no match, 808 m | 13.8 | 13.7 | evidence |
| Atlanta | no match, 1.8 km | 10.0 | 9.2 | evidence |
| Ames | no match, 23.8 km | 4.4 | 8.2 | evidence |

**Nulls: 30 of 30 "no match".** Best score per null: median 7.1, highest 13.8 (Dallas' recording against
2025-01-15 traffic: three props found by chance within 2.2 km, z 4.6, 9.9, 4.4), then 10.4, 9.1, 9.1, 8.8. By
kind: wrong time (10) max 8.8, traffic of 07-12 (10) max 10.4, traffic of 01-15 (10) max 13.8. None reaches
17.1 (p < 1). A full search explores more than the re-scoring of 4.2 did (max 9.9), as expected; the margin to
20.1 is 6.3.

Audit (`docs/audit_v6.md`) and the v6.1 changes that follow from it:
- **Verdict by the lead.** "Located" needed that no distinct other place passes the bound. Chicago's
  runner-up (23.0, 8 km away, +56 s) is the same jets heard from further along the same arrival stream plus one
  prop: under a stream the loudness term is nearly constant along it. Two scores are log likelihood ratios
  against the same null, so their difference is the likelihood ratio between the two places. v6.1: p <= 0.05
  and a lead of ln 19.
- **Search.** Seattle's true area was 4th of 100 by the first pass and 70th by the probe (750 m steps on a
  250 m peak): never searched locally. v6.1 also searches around the top 5 by first-pass rank. Seattle alone,
  v6.1: located, 72 m, score 39.4, lead 31.5.
- **Score.** A timing error beyond the tested window is neutral in the mixture (LR 1), it was scored as a miss;
  a found aircraft whose sweep is claimed by a stronger one is left out, it was scored as a miss; aircraft
  whose closest approach is heard outside the recording are not tested (the detection curve was fitted on
  passes inside). All three keep the ratio honest (they are exact, or can only lower the product). Effect at
  the truth (`scripts/quick_check.py`, 300 random wrong hypotheses each): LA 43.3 -> 48.1; Dallas 17.1 -> 17.1,
  Phoenix 18.6 -> 18.6, Denver 13.7 -> 13.8, New York 20.2 -> 20.3; best false estimate +0.0 to +0.4. The
  weak cases do not move: they have almost no misses at the truth; they lack evidence.
- **Number of hypotheses.** 2.6e7 counts a chance peak once (peak width 250 m, 5 s); the union bound strictly
  needs every point the search can return: 27 per 250 m x 250 m x 5 s cell, 2.2e9, threshold 24.5. The search
  now reports both (`p_value`, `p_strict`); the verdict uses the first, which the nulls support (max 13.8).
- **Loudness term**: the profiled background rate makes its mean LR under the null 0.98-1.23 (Monte Carlo),
  at most +0.2 on a score. Not changed.
- `earshot.adsb.load_box` reads only the box of a day archive: 0.4 GB instead of 4 GB, the same segments, so
  4 searches run at a time.

What limits the method now is evidence per recording, not the search or the verdict: five of ten cases score
below the threshold at the truth. A found prop is worth 4-6, the threshold is 20.1 for 60 km and +-1 h. With
the start known to +-2 min it is 16.7; with the place known to 10 km as well, 12.5. Graded detection strength
would add about 1.5 per strong detection (of the aircraft found at the truth 45 % have z > 8; at wrong places
z > 8 occurs in 0.05-0.09 % of tests within 2 km, 0 of 99,000 beyond), limited by the size of the null sample.

### 4.4 v6.1 batch (10 cases, 30 nulls, 2026-11-10) and the chance rate per recording
`results/e5c_runs/cases_dense_v6_1.jsonl`, `negatives_v6_1.json` (code at commit e121d12).

| Case | Verdict | Score | Lead | Error | v6 |
|---|---|---|---|---|---|
| Los Angeles | located | 55.4 | 48.2 | 103 m | located |
| Seattle | located | 39.4 | 31.5 | 72 m | no match (31.6 km) |
| Chicago | located | 39.1 | 14.9 | 262 m | ambiguous |
| Wichita | located | 31.0 | 24.5 | 183 m | located |
| New York | located | 20.7 | 9.9 | 229 m | located |
| Phoenix | ambiguous | 19.1 | 2.9 | 144 m | ambiguous |
| Dallas | ambiguous | 17.3 | 1.9 | 202 m | ambiguous |
| Denver | no match | 13.8 | 6.6 | 808 m | no match |
| Atlanta | no match | 10.0 | 2.5 | 1.8 km | no match |
| Ames | no match | 4.4 | 0.1 | 23.8 km | no match |

5 located (v6: 3), all within 262 m. With the strict count (threshold 24.5) four remain; New York does not.
**Nulls: 30 of 30 "no match"**, best score per null: median 8.2 (v6: 7.1), highest 15.3 (v6: 13.8), then 13.9,
11.2, 10.4, 9.7; mean rise over v6 1.2. The highest, Atlanta's recording against 07-12 traffic (6.1 in v6), is a
place in an airport pattern: 13 props within ~1 km in 30 min, 8 found (z 4.1-6.5, several at +-6..8 s), 5 missed.
The misses now cost 1.5 each instead of 2.5: the exact timing mixture gives the 16 % of real timing errors beyond
+-9 s their due, but the renders have ~1 s timing errors, so on renders it mostly makes wrong places cheaper.
Margin to the threshold: 4.8 (v6: 6.3).

**Chance rate of the tonal test by recording** (`scripts/chance_by_recording.py`,
`results/likelihood_fit/chance_by_recording.json`: each recording against 07-12 traffic, 150 wrong hypotheses
200-1500 m from real tracks, 12,000-25,000 tests each). Rate as a multiple of the pooled upper limit the score
used (0.86 %, 2.04 %, 0.68 %, 0.15 %, 0.10 % for < 0.5, 0.5-1, 1-2, 2-4, 4-9 km):

| Recording | tonal aircraft in it | < 0.5 km | 0.5-1 | 1-2 | 2-4 | 4-9 km |
|---|---|---|---|---|---|---|
| New York | 2 | 0.2 | 0.2 | 0.0 | 0.8 | 1.2 |
| Dallas | 1 | 0.4 | 1.0 | 1.6 | 0.0 | 0.0 |
| Denver | 2 | 0.9 | 0.8 | 1.1 | 1.0 | 1.6 |
| Phoenix | 3 | 1.1 | 0.4 | 1.1 | 0.2 | 0.8 |
| Ames | 3 | 5.3 | 0.8 | 3.3 | 0.0 | 0.9 |
| Atlanta | 5 | 0.8 | 0.9 | 0.1 | 1.1 | 0.0 |
| Chicago | 6 | 0.2 | 0.5 | 3.8 | 1.4 | 3.3 |
| Wichita | 8 | 6.3 | 2.2 | 0.4 | 1.9 | 9.0 |
| Seattle | 13 | 2.4 | 3.0 | 2.0 | 1.2 | 4.8 |
| Los Angeles | 16 | 1.6 | 1.4 | 1.9 | 2.3 | 1.2 |

Pooled over the 10 recordings: 1.13 %, 2.24 %, 0.93 %, 0.17 %, 0.20 %: above the "upper 95 %" limit in every
bin. The limit was a binomial one over all tests of the 20 fit cases, as if every recording had the same rate
(the mistake rule 2 of section 6 warns against: the unit is the recording, not the test). The rate is a property
of the recording: recordings full of real sweeps (Seattle, Wichita, LA) match wrong flight paths 2-9 times more
often. Atlanta is at or below the pooled rate: its null of 15.3 is not explained by its chance rate, it is what
the search finds in a dense pattern, which the count of hypotheses pays for.
Consequence for v6 / v6.1: in sweep-rich recordings each chance find is over-credited by ln(2..9) = 0.7-2.2;
their scores and p-values are optimistic. v6.2 measures the chance rate on the recording itself (4.5).

### 4.5 v6.2: the chance rate measured on the recording being searched (2026-11-10)
The loudness term already uses the recording's own peak rate; the tonal term now does the same. Each search
first runs the tonal test at 600 wrong hypotheses on its own recording and traffic (`tbd_search.calibrate_chance`:
200-1500 m from a point of a real prop track, at a start that puts that point inside the recording; more
hypotheses, up to 1,500, until every range bin has 5,000 tests; ~3 min), and uses the exact 95 % upper limit of
each range bin (`earshot.evidence.chance_upper`, n_eff = tests / 2.5) in place of the pooled table. An aircraft
whose detection probability does not exceed the chance limit at its range counts 0 (with an upper limit in place
of the true rate, the ratio is honest only where p_prop is above it). Sample size matters: with 200 hypotheses
the limit of a rate seen once in 4,000 tests stays at 0.25-0.3 %, which cost every find beyond 2 km about 1 point
on quiet recordings; with 600 a quiet recording's table is back at the pooled one (Phoenix: 0.83 / 1.74 / 0.69 /
0.10 / 0.12 % against 0.86 / 2.04 / 0.68 / 0.15 / 0.10 %).

Batch (`results/e5c_runs/cases_dense_v6_2.jsonl`, `negatives_v6_2.json`, code at commit c2190b6):

| Case | Verdict | Score | v6.1 | Lead | Error | Own chance limits (%): < 0.5, 0.5-1, 1-2, 2-4, 4-9 km |
|---|---|---|---|---|---|---|
| Los Angeles | located | 47.4 | 55.4 | 41.5 | 103 m | 0.90 3.68 1.26 0.35 0.27 |
| Chicago | located | 36.3 | 39.1 | 12.3 | 262 m | 0.72 1.67 0.68 0.20 0.36 |
| Seattle | located | 31.9 | 39.4 | 25.8 | 40 m | 2.42 4.63 1.32 0.32 0.34 |
| Wichita | located | 25.2 | 31.0 | 19.1 | 123 m | 3.16 2.60 1.28 0.77 0.58 |
| New York | located | 20.7 | 20.7 | 10.4 | 229 m | 0.71 1.72 0.51 0.26 0.19 |
| Phoenix | ambiguous | 18.7 | 19.1 | 2.7 | 144 m | 0.99 1.92 0.61 0.18 0.14 |
| Dallas | ambiguous | 17.6 | 17.3 | 1.9 | 202 m | 0.97 1.96 0.53 0.18 0.11 |
| Denver | no match | 13.7 | 13.8 | 9.4 | 808 m | 1.00 1.18 0.80 0.13 0.17 |
| Atlanta | no match | 8.4 | 10.0 | 4.4 | 1.6 km | 2.44 2.59 1.37 0.28 0.31 |
| Ames | no match | 4.6 | 4.4 | 0.0 | 23.9 km | 2.07 1.39 0.75 0.45 0.46 |

Same verdicts as v6.1: 5 located, all within 262 m (4 with the strict count, threshold 24.5). The sweep-rich
recordings lose 3-8 points (their chance finds were over-credited), the quiet ones move by 0.4 at most.

| Nulls (30) | v6 | v6.1 | v6.2 |
|---|---|---|---|
| false located | 0 | 0 | 0 |
| above 17.1 (p < 1) | 0 | 0 | 0 |
| highest score | 13.8 | 15.3 | 13.1 |
| median | 7.1 | 8.2 | 7.8 |
| five highest | 13.8 10.4 9.1 9.1 8.8 | 15.3 13.9 11.2 10.4 9.7 | 13.1 13.0 10.1 9.8 9.2 |

By kind (v6.2): wrong time max 10.1, 07-12 traffic max 13.0, 01-15 traffic max 13.1. The two highest are the
same two places as before: Dallas' recording against 01-15 (three props found by chance within 2.2 km, 3
missed) and Atlanta's against 07-12 (an airport pattern: 8 of 13 props within ~1 km found, most barely above
z 4 and several at +-6..8 s). Margin to the threshold: 7.0.
Still true: the 10 cases were used to develop every version (3 of 10 -> 5 of 10 is not a test result), the
30 nulls are 10 recordings x 3 traffic conditions, and all of it is rendered audio.

### 4.6 Three questions, one score: verify, locate with a timestamp, locate blind (2026-11-10)
The score needed depends only on how many hypotheses are tried (p = N exp(-score)). Until now only the hardest
question was tested (place and start unknown within +-1 h, N = 2.6e7, needs 20.1). Two easier ones, same code
(v6.2; `python -m earshot verify | locate`, `earshot/cli.py`):

**Verify** (`scripts/verify_eval.py`, `results/verify_eval/`): score at the claimed place and start, N = 1, or a
fixed lattice of the stated tolerances (250 m, 5 s: 105 points). Supported: p <= 0.05; contradicted: score <= -3
(the claim's best reading is 20 : 1 against); undetermined otherwise.

| Claim | n | supported | contradicted | undetermined |
|---|---|---|---|---|
| true place and start, exact | 10 | 10 | 0 | 0 |
| true, stated 150 m and 3 s off, with tolerances | 10 | 9 | 0 | 1 (Ames: score 4.2 at the truth) |
| false: random place and start (>= 5 km, >= 5 min off) | 1,500 | 4 (0.27 %; scores 3.1-3.9) | 698 | 798 |
| false: true place, 10-45 min off | 80 | 0 | 51 | 29 |
| false: true start, 3-25 km off | 200 | 0 | 108 | 92 |
| false random, with tolerances | 120 | 0 | 33 | 87 |

Resolution (share of displaced true claims still supported, exact check): 100 m 99 %, 250 m 95 %, 500 m 88 %,
1 km 40 %, 2 km 10 %; 5 s 95 %, 10 s 80 %, 20 s and more 0 % (65-85 % contradicted). All ten recordings can be
verified, including the five that no search can locate: Dallas (one helicopter and nine jet peaks) is supported
at p = 3e-8.

**Locate with the start known to +-5 s** (a file timestamp; `--time-tol 5`; N = 3.7e4, needs 13.5; strict 17.9;
`results/e5c_runs/cases_dense_v6_2_time5.jsonl`, `negatives_v6_2_time5.json`):

| Case | Timestamp | Score | Error | Blind |
|---|---|---|---|---|
| Los Angeles | located | 47.1 | 103 m | located |
| Seattle | located | 32.2 | 40 m | located |
| Chicago | located | 32.1 | 199 m | located |
| Wichita | located | 22.8 | 83 m | located |
| New York | located | 20.5 | 280 m | located |
| Phoenix | located | 18.3 | 268 m | ambiguous |
| Dallas | located | 16.4 | 238 m | ambiguous |
| Denver | ambiguous | 13.3 | 158 m | no match |
| Atlanta | no match | 8.7 | 1.5 km | no match |
| Ames | no match | 3.5 | 14.3 km | no match |

7 located (5 with the strict count), all within 280 m. Nulls: 30 of 30 "no match", highest score 6.9, median 3.9
(wrong time max 5.8, 07-12 traffic 4.8, 01-15 traffic 6.9): margin 6.6. Searches take 3-28 min (blind: 8-64).
The along-track look-alikes that made Phoenix and Dallas ambiguous (the same aircraft, 2-3 km further along its
path, 13-19 s later) fall outside the window. The local search is now confined to the window (it used to step up
to 27 s outside, which the hypothesis count did not cover).
Same caveats as 4.5: development cases, rendered audio.

## 5. Distribution assumptions to test

- **Flyby counts per 30 min are Poisson?** Traffic is bursty (training circuits, morning peaks, weekends,
  weather), so counts are probably overdispersed (variance > mean, negative binomial). Matters for the
  exposure map: P(>= 2 flybys) from a mean rate differs between the two. Task T7.
- **Chance hits at a wrong place are Binomial(n, 0.019)?** Overdispersion, or clustering by aircraft, time
  or area, means remaining hidden correlation, which inflates scores and produces false "located". Task T8.
- **Unexplained strong sounds should count against a place.** At Denver's old winner the strongest sweep
  of the recording (z 26) is explained by none of its flights; at the truth it is. The score ignores this.
  A soft term (a strong sweep left unexplained costs log of the share of strong sweeps that come from
  aircraft without ADS-B, to be measured) would use the half of the information the score now discards.
  Wait for the rerun with the baseline fix before adding it.
- **Render and compare as a final check.** `scripts/simulate_compare.py` renders what each candidate would
  have heard (same renderer as the synthetic cases) and compares the timing of tonal activity with the real
  recording. Denver (`results/simulate/case005_denver.*`): truth 0.59 (recall 0.61, precision 0.60), the old
  winner 0.02 (0.10, 0.10): it predicts ~20 audible aircraft the recording does not have. It weighs both
  failure kinds (predicted-not-heard, heard-not-explained), unlike the score. On the four v4 failures
  (`results/simulate/*_v4.*`, case's own render seed): truth vs v4 answer = LA 0.92 vs 0.23, Seattle 0.94 vs
  0.37, Wichita 0.76 vs 0.06, Ames 0.65 vs -0.06. It separates every one; it is a strong candidate for the
  final check and the verdict. To test on all cases' top
  candidates after the v4 rerun; on synthetic cases the truth's render is a near copy, so judge it on the
  wrong candidates and on real recordings.
- **Detection is independent between flights at the right place?** Not yet tested; masking by a loud jet or
  wind at the same time would correlate misses.

## 6. Method rules learned the hard way

- Define the sample from ADS-B (every pass), then label heard / not heard; sampling only what is visible
  gives P(heard) = 1.
- Passes at one site share microphone, terrain and noise: bootstrap by site, not by pass.
- Do not fit a rule on 10 cases and report it as separating them; report the table.
- Compare candidates only at equal search effort (refined vs refined).
- Null runs must use the full pipeline (shortlist + local search), not rescoring at fixed points.
- Each number in a summary must trace to a file; an agent summary invented site lists once (T5 draft).

### 4.7 Real recordings: the intern's test (T23, T9) and what the audio shows (2026-11-11)
T23 ran `verify` and `locate` at the reported coordinates of 8 Eclipse sites: 0 of 8 true claims supported with
+-60 s, 2 of 8 with the clock offset applied, 0 of 8 located. T9 measured our detector at those coordinates: 46 %
of props found under 2.5 km, 4 % beyond. **Both rest on coordinates that are not the microphone's position.**
The Zenodo README says the coordinates were "provided by the data collector through an online form"; all 20 pilot
sites have `shared_coords = 1`. Check at ESID 786 (`results/real_passes/figures/`): the recording holds a loud
C152 flyby with four harmonics; from the reported coordinates ADS-B (GPS quality, 777 points) puts it at 1,969 m
and predicts a slow sweep, the real one drops in ~10 s (a pass at a few hundred metres). From a point 2.2 km away
(656 m from the track) the predicted curve follows all four harmonics. Same at ESID 175 (real sweep twice as
steep as predicted). So T23 and T9 measure the method at wrong places and say little about it. T9 also adds the
recorder offset where T23 subtracts it; the sign is not settled.
Search within 5 km of the reported coordinates, start +-60 s (`results/real_passes/search_5km.csv`, 10 of 14
sites): one "located" (ESID 755, 1.85 km from the reported point, score 15.3, mostly 8 jet peaks), one ambiguous,
the rest "no match" with 1-3 props found (z 5-8) at 0.6-7 km from the reported point. No exact truth to compare.
What it shows about the method on real audio:
- real flybys are loud and clear, and the Doppler model fits them when the geometry is right;
- our test gives them z 5-7 where rendered flybys give 10-40, and the chance rate measured on real recordings is
  ~4 % per test under 1 km, so one real flyby is worth ~3 points: a single flyby cannot be verified or located;
- a test against the same curve at wrong times of the recording gives -ln p ~ 11 for that flyby, but the same
  at the wrong position 2 km away (the aircraft's steady tone is there either way): it detects, it does not place.
Needed next: recordings with an exact position (the user's phone memo; our own recordings), and a per-aircraft
statistic that uses the shape of the sweep (how steep, when), which is what carries the distance.

### 4.8 Public recordings without a trusted position: one hour against another (2026-11-11)
**Question.** Does the method find a real recorder, on real audio, when no exact position is available to check
against? **Idea.** A recorder does not move and each hour hears different aircraft, so a place found on one piece
of the recording can be tested on another piece that played no part in choosing it.
**Data.** Eclipse Soundscapes (Zenodo, CC-BY), 2024-04-08, AudioMoth recorders; ADS-B from adsb.lol for that day.
14 sites, first hour each; then four hours for the two sites with the most traffic (ESID 755, jets only;
ESID 912, propeller aircraft near a general-aviation airport). Not in git: `scripts/fetch_eclipse_audio.py`
fetches the audio.

**Test 1: half hour against half hour, 14 sites** (`scripts/eclipse_split.py`, `results/eclipse_split/ESID_*.json`).
Each half is searched within 5 km of the reported coordinates, start +-60 s; the place and clock found are then
verified on the other half (`python -m earshot verify`, rank p-value against 150 wrong times and 150 wrong
places, `--pos-tol 100 --time-tol 2`). 23 verifications: 3 supported (755 both ways, p = 0.007; 912 one way,
p = 0.033), 20 undetermined, 0 contradicted. Half an hour holds 0-2 heard aircraft at most sites: too few.

**Test 2: hour against hour, 2 sites, 4 hours** (`results/eclipse_split/ESID_*_4h_4parts_from*.json`). Each hour
searched alone, its place and clock verified on each of the three other hours.

| Site | Evidence | Verifications supported (p <= 0.05) | Places found by the single-hour searches |
|---|---|---|---|
| 755 | jets (7-13 loudness peaks matched per hour) | 12 of 12 (ten at p = 0.007, the smallest possible) | 0.7-1.9 km apart, 1.9-3.2 km from the reported point |
| 912 | props (4-5 found in hours A and B, 1-2 in C and D) | 1 of 12 (A to B, p = 0.007; B to A p = 0.053); 2 contradicted, 9 undetermined | A and B 363 m apart, 0 and 363 m from the reported point; C and D 5.1 and 6.4 km away with scores 1.7 and 4.1 ("no match") and clocks at the edge of the window (-57, +60 s) |

At 755 every hour confirms the time and the area found by every other hour, but the single-hour places differ
by 1-2 km: the search fits a clock per hour (5 to 23 s) and jets alone do not pin a place within an hour.
At 912 the hour-to-hour test fails: hours C and D alone find nothing (their searches say so: "no match", and
their places are rightly not supported elsewhere), and A and B pick clocks 12 s apart (+5, -7 s), more than the
+-2 s the verification allows and more than a propeller sweep tolerates. A recorder has one clock; fitting one
per hour throws that away. Test 3 uses one.

**Test 3: all hours on one map** (`scripts/eclipse_joint.py`, `results/eclipse_joint/`). One clock offset for the
whole file, each hour's score on a 250 m grid over 10 x 10 km (1,681 places) around the reported coordinates.
Leave one hour out: the best place of the three other hours' summed map is ranked among the cells of the left-out
hour's map.

| Site | Best place, all hours | Leave-one-out places | Rank of that place in the left-out hour (share of cells at least as good) | Each hour's own best place, distance to the leave-one-out place |
|---|---|---|---|---|
| 755 | 2,250 m from the reported point (summed score 38.3; 2.5-3.7 per hour at the reported point) | within 354 m of each other | A 0.7 %, B 0.4 %, C 2.6 %, D 1.2 % | 250, 559, 1,458, 250 m |
| 912 | 250 m from the reported point, one grid cell (summed score 27.4) | 250 m apart at most | A 0.3 %, B 0.1 %, C 76 %, D 0.6 % | 250, 0, 5,385, 500 m |
| 756 | on the reported point, to the grid's 250 m (17.0) | within 559 m | A 0.5 %, B 0.5 %, C 0.7 %, D 9.9 % | 354, 354, 354, 4,610 m |
| 786 | 354 m from the reported point (8.6) | three on one cell, the fourth 5.7 km away | A 77 %, B 2.3 %, C 43 %, D 15 % | 1,803, 1,000, 5,657, 5,657 m |
| 426 | 4.6 km from the reported point (5.2) | up to 4.6 km apart | A 12 %, B 35 %, C 49 %, D 25 % | 4,610, 3,162, 4,250, 7,267 m |
| 917 | on the reported point, to 250 m (20.0) | within 354 m | A 0.8 %, B 0.6 %, C 29 %, D 0.3 % | 750, 559, 5,056, 791 m |
| 910 | 500 m from the reported point (23.1) | 250 m apart at most | A 52 %, B 0.3 %, C 0.1 %, D 0.2 % | 4,854, 250, 0, 250 m |
| 921 | 250 m from the reported point (2.6) | 250 m apart at most | A 0.2 %, B 39 %, C 0.2 %, D 52 % | 250, 354, 250, 5,154 m |
| 762 | 4.8 km from the reported point (5.7) | three on one cell, the fourth 7.3 km away | A 2.7 %, B 15 %, C 29 %, D 24 % | 5,408, 7,280, 7,669, 11,654 m |
| 175 | 1.0 km from the reported point (2.2) | up to 7.8 km apart | A 4.6 %, B, C, D 100 % (their maps are flat) | 7,810 m each |
| 231 | 3.9 km from the reported point (2.7) | up to 7.1 km apart | A 77 %, B 83 %, C 100 %, D 61 % | 6,731, 7,106, 3,202, 7,106 m |
| 281 | 1.3 km from the reported point (0.3) | up to 10.7 km apart | A 51 %, B 69 %, C 63 %, D 47 % | 7,850, 8,839, 8,591, 3,808 m |
| 757 | 2.3 km from the reported point (-0.3) | up to 4.3 km apart | A 30 %, B 20 %, C 13 %, D 74 % | 4,257, 4,070, 3,400, 1,953 m |
| 377 | 6.1 km from the reported point (-2.4) | within 1.5 km | A 50 %, B 21 %, C 9.3 %, D 28 % | 4,924, 3,482, 6,270, 4,610 m |

All 14 pilot sites, four hours each. 755 and 912 came first; 756, 786 and 426 next (picked from Test 1 as the
sites with a prop found in each half hour); the nine others last, with nothing changed in between.
Rule, written after the first five and applied as it stands to the nine: a site is **placed** when the place
chosen without an hour ranks in the best 5 % of that hour's map for at least three hours of four. If the hours
had nothing in common this would happen at about 1 site in 2,000 (4 x 0.05^3), and one hour of four would pass
at 2-3 sites of 14.
- **Placed: 5 of 14** (755, 912, 756, 917, 910). At four of them the place is 0-500 m from the reported
  coordinates (13 of the 1,681 cells are that close to the centre, 0.8 %); at 755 it is 2.25 km away.
- **Two hours of four: 921**, 250 m from the reported point, both at the second-best cell of 1,681. Not counted.
  The site is next to a busy airfield (68-153 propeller aircraft per hour within 14 km): 9 are found at the best
  place and 30 predicted ones are not, and each miss costs score because P(found | distance) comes from rendered
  audio, where aircraft are louder (4.7). Summed score 2.6.
- **Not placed: 8** (786, 426, 762, 175, 231, 281, 757, 377). One hour of four passes at three of them (786,
  762, 175), as chance alone would give. Summed scores -2.4 to 8.6 against 17.0-38.3 at the placed sites: the
  output does not claim a place at any of them. 175 and 231 have 0-12 propeller aircraft per hour within 14 km: nothing
  to hear. At 281, 377 and 757, with 29-79 per hour, next to nothing is found: no hour's best cell anywhere on
  the map exceeds 4.0, the score of one weak find.

At 917 the best place rests on 5 propeller aircraft (a Bonanza, two Cirrus, a C172, a Travel Air at 1.4-4.1 km,
z 5.2-10.4), 3 predicted ones missed; hour C holds nothing. At 910 on 6 finds of 4 aircraft (the same C172
passes at 1.9-2.3 km in three of the hours; two C182s and an S-76 helicopter at 3.1-5.3 km),
4 missed; hour A holds nothing. So the hours at 910 are separate passes but not separate aircraft.
Control at both, as at 912 below (`--offset-m 1300 -700`, grid centred 1.5 km away): the best place does not
follow the grid. 917: 283 m from the reported point (summed 20.2), ranks 0.2 %, 0.8 %, 35 %, 0.4 %; 910: 304 m
from the reported point (21.0), ranks 48 %, 0.3 %, 1.3 %, 0.4 %. Three hours of four at each, as on the first grid.

At 912 the evidence at the best place is 10 different propeller aircraft over the four hours (PA-28s, a Cirrus,
a C210, a Caravan, a Navajo... at 0.9-3.3 km, z 4.2-8.5), with 13 predicted and not found. Hour C holds almost
nothing (best cell of its map 2.8) and does not confirm.
Control (the 912 map again with the grid centred 1.5 km away, `--offset-m 1300 -700`, so that the reported point
is no longer a cell): the best place does not follow the grid. It is the cell at (+50, +50) m, 71 m from the
reported point, with a higher summed score (30.8) than any cell of the first grid: the peak is narrower than a
250 m cell and the first grid straddled it. On this grid hours A, B and C each have their own best cell exactly
there and D 250 m away; leave-one-out ranks 0.1 %, 0.1 %, 0.1 %, 0.4 %: four hours of four.
Fine maps around the best place (`--grid-m 50 --radius-km 0.6` at 912; `--grid-m 100 --radius-km 1 --offset-m 0
-2250` at 755; the ranks mean nothing in so small a box): at 912 the all-hours best place is 100 m from the
reported point (summed score 34.4) and each hour's own best place is 0, 150, 141 and 424 m from it; at 755 the
all-hours best place is 2,358 m from the reported point (39.1) and the hours' own best places 361, 200, 1,063
and 361 m from it. The prop score changes by several points between cells 50-70 m apart, so a 250 m grid can
step over the peak (it did for hour C); the jet score is smooth over 300-400 m.

The clock is confirmed the same way. Score summed over the hours at the best place, start moved in 2 s steps
from -30 to +30 s: at 912 it peaks at -2 s (31.2; 13.3 and 26.9 at the neighbours, below 8 beyond +-6 s, about
-20 far away), at 755 at +14 s (38.3, a broad peak, as loudness bumps are). Each hour alone picks -2, -2, -2,
+2 s at 912 and 12, 16, 12, 16 s at 755, and the clock chosen without an hour is the same as with it, so the
leave-one-out ranks above do not owe anything to the clock having seen the left-out hour.
On the whole four-hour file of 912 the score at the best place is 35.9 (10 props found, 12 predicted and not
found) and -22 at a place 3.6 km away; the union bound for a blind search of 60 km and +-1 h asks for 20.1 (24.5
strict).

**Test 4: the command line as a user would run it** (`results/eclipse_locate/ESID_0912/locate.json`).
`python -m earshot locate` on the four-hour file of 912 with the file's time as `--time`, a 6 x 6 km box centred
1.5 km from the reported point (so that the answer is not a grid cell), 500 m grid, 19 wrong starts: **LOCATED**,
best place 181 m from the reported point, start as the file says; score 41.8 at the stated time against 9.8 for
the best place of the best wrong start (then 4.9, 4.0, ...): p = 0.05, the smallest 19 wrong starts allow.
9 props heard where predicted, 13 predicted and not heard. 40 minutes on 3 cores.

**What this shows.**
- On real audio, with four hours, the method finds a place that separate hours agree on at 5 of 14 sites
  (755: four hours of four; 912: four of four on the finer grids; 756, 917, 910: three of four) and claims
  nothing at the others. At four of the five the place is within 500 m of the reported coordinates (756 and
  917 on the reported point to 250 m, 910 at 500 m).
  At 912 that place is 100 m from the reported coordinates (71 m and 250 m on the two coarse grids). The
  acoustics and the volunteer's form are independent sources, and 9 of the 1,681 cells of the 10 km box are
  within 250 m of the centre: the agreement is not luck (0.5 %), so both are right to ~100-250 m there. One hour
  alone places the recorder within 0-424 m of the four-hour place.
- 755 is repeatable to ~350 m but 2.25 km from its reported coordinates. Agreement between hours does not prove
  accuracy: a bias shared by all hours (the law "how far is a jet heard", fitted on rendered audio, sets which
  jets count at a place) would move all four alike. The coordinates are volunteer-entered and shared between
  recorders at every pilot site (`shared_coords = 1`); section 4.7 found another site 2.2 km off. Not decided.
- It takes hours, not minutes, on real audio: real flybys give z 4-8 where rendered ones give 10-40 (4.7). One
  hour at a busy site carries a score of 9-15; half an hour at an ordinary site carries nothing usable.
- The leave-one-out rank is not an exact p-value (cells see different traffic, so they are not exchangeable);
  the exact tests are the hour-to-hour verifications of Test 2.

- Where it fails it is for lack of sound, not by a wrong answer: no site shows hours agreeing on a place far
  from every other piece of evidence, except 755, which is undecided. What limits the count is how often a
  recorder has audible low traffic (5-6 sites of 14 here) and, at 921, the penalty for aircraft predicted and
  not heard.

**Not tested.** Accuracy against a surveyed position (needs recordings with exact coordinates). More than four
hours (each site has ~12 h per day, several days). The command line (Test 4) at the placed sites other than 912.

### 4.9 False-claim rate of the rank p-value as the command line computes it (2026-11-12)
`scripts/rank_eval.py --grade` (`results/rank_eval_grade/`): the 10 rendered cases, chance table and strength of
the finds measured on the recording (`earshot.locate.GRADE`), each claim ranked against 100 wrong times and 100
wrong places. True place and start: 10 of 10 supported, all at p = 1/101, the smallest possible (scores 6.5 to
63.6). False claims (random place and start, >= 5 km and >= 5 min from the truth), 30 per case: 9 of 300 get
p <= 0.05 (3.0 %; 0-2 per case; exact upper 95 % limit 5.2 %). The test is valid at its nominal 5 % level on
rendered audio. Before the strength bonus (`results/rank_eval/`): 4 of 120.

### 4.10 Computational Profiling and Multi-Core Acceleration (2026-11-21)
Profiling `locate` (`docs/pipeline_performance.md`) revealed that the mathematical inner loop (`kernel.scan`, Numba JIT)
accounts for only ~1.8% of spatial search time (27 ms for 2,000 curves), while 78% was consumed by Python interpreter
allocations across 33,620 cell evaluations. Fusing raytracing, Doppler template interpolation, 8-point annular null
baseline calculation, and spectrogram scanning into a single multi-threaded kernel (`earshot/numba_grid.py`, PR #32)
scores one aircraft over a 1,681-cell grid across all 9 slack shifts in 336 ms on Apple Silicon (7.5x over a single-thread
per-cell loop, extrapolated from 441 cells; 1.8x on a 4-core Linux container). `locate`'s search (`cli._map_stat`)
does not use this grid kernel yet, so no end-to-end `locate` speedup has been measured. A complementary GPU tensor engine in PyTorch
(`earshot/gpu.py`, branch `claude/gpu-parallelization`) was also benchmarked.
