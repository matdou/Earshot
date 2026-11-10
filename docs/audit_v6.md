# Audit of v6 (2026-11-10): errors, risks, what to fix, what to test

**Status (same day): the fixes of 5.1 are applied (v6.1) and the per-recording chance rate of 5.2 item 2 is in
(v6.2, after measuring that the rate differs 0.2x to 9x between recordings). Results: `docs/data_science.md`
4.3-4.5. Open: 5.2 items 1, 3, 4, 5 and the held-out cases.**

Self-review of the v6 score (`earshot/evidence.py`), verdict (`earshot/verdict.py`), search (`scripts/tbd_search.py`)
and fits (`scripts/fit_likelihoods.py`, `scripts/timing_error_law.py`), against the full v6 search of the 10 cases
(`results/e5c_runs/cases_dense_v6_bound.jsonl`). Nothing in the scoring code was changed for this audit (the 30
null runs were in progress and resume by code hash); every number below is from stored results or from in-memory
checks.

## 1. Verdict in one paragraph
No error found that produces false "located". The three located cases are correct (103-229 m). The direction
(measured probabilities, a bound instead of a tuned floor) holds. But the 3 of 10 understates what the score can
do, for three reasons that are mine: a verdict rule that is wrong in spirit (Chicago), a search stage that drops a
case the score would locate (Seattle), and a hypothesis count that is a heuristic, not the bound it is presented as.
The larger risk is not in the code: every probability except the timing law is measured on renders, and the same
10 cases have been used to develop six versions.

## 2. Where each of the 10 cases stands

| Case | Verdict | Best score | Truth's own score | What limits it |
|---|---|---|---|---|
| Los Angeles | located, 103 m | 52.8 | 43.3 | nothing |
| Wichita | located, 183 m | 30.9 | 27.2 | nothing |
| New York | located, 229 m | 20.7 | 20.2 | 0.6 above the threshold |
| Chicago | ambiguous, 262 m | 38.2 | 34.7 | verdict rule (3.1) |
| Seattle | no match, 31.6 km | 6.7 | 38.7 | search: probe stage (3.2) |
| Phoenix | ambiguous, 144 m | 19.1 | 18.6 | evidence: 2 props found |
| Dallas | ambiguous, 202 m | 17.3 | 17.1 | evidence: 1 prop found |
| Denver | no match, 808 m | 13.8 | 13.7 | evidence |
| Atlanta | no match, 1.8 km | 10.0 | 9.2 | evidence |
| Ames | no match, 23.8 km | 4.4 | 8.2 | evidence (and the shortlist misses it) |

Threshold 20.1 (60 x 60 km, +-1 h). Five cases score below it even at the truth: no search can locate them with
this score in this search space. Two are lost by the verdict rule and the search. v5 for comparison: 3 located
(LA, Wichita, Chicago), best guess within 2 km in 5 cases (v6: 7), 1 false located in 30 nulls.

## 3. Errors and weak points found

### 3.1 Verdict rule: "a distinct runner-up also passes" is the wrong test (fix; no rerun needed)
Chicago: top 38.2 at the truth; runner-up 23.0, 8.1 km away, +56 s. The runner-up's score is 20.8 of loudness
(the same jets, heard from further along the same arrival stream, shifted in time) plus one prop; the truth has
21.3 of loudness plus four props. Under an arrival stream the loudness term is nearly constant along the stream:
it says "under this stream at about this time", not where along it. That is real evidence, so the runner-up
passing 20.1 is expected and says nothing against the top. What separates two places is the difference of their
scores, which is their likelihood ratio: 15.3 here, odds e^15 for the top.
Rule to use: located if p <= 0.05 **and** top minus best distinct other >= ln 19 (posterior >= 0.95 between them).
Recomputed from the stored results: Chicago becomes located; no other case changes; Dallas (gap 1.9) and Phoenix
(gap 2.9) stay ambiguous, correctly: their runner-ups are the same single aircraft found with a timing shift, 2-3 km
along its track. Nulls are unaffected (the top must still pass the bound).

### 3.2 Search: the probe stage drops Seattle (fix; needs a rerun)
The shortlist does contain a candidate within 2 km / 60 s of Seattle's truth (proxy 7.2), but its probe value is
-2.7, so it is not among the 10 searched locally; the truth scores 38.7. The probe samples every 750 m and 10 s,
the score peak is ~250 m wide. The search stages do not need honest likelihood ratios (only the final score
does), so the probe can use a deliberately blurred score (wider timing allowance, best shift instead of the
prior average) or more candidates can be refined. Ames: no shortlisted candidate is near the truth, but its
truth scores 8.2, so it could not be located anyway.

### 3.3 The number of hypotheses N is a heuristic, not a bound (decide; state it honestly)
N = box / (pi 250^2 m^2) x window / 5 s = 2.6e7 assumes hypotheses closer than the "peak width" are one try.
Markov + union bound does not grant that: it needs every point the search can return. Those are places on
multiples of 250 m plus a last step of -100 / 0 / +100 m per axis, and starts on multiples of 5 s plus
-2 / 0 / +2 s: 27 points per 250 m x 250 m x 5 s cell, 2.2e9 in all, threshold 24.5 (first draft of this audit
said 1.0e10 and 26.1, counting a full 50 m x 1 s lattice the search does not reach). With 24.5, New York (20.7)
is no longer located; LA, Wichita, Chicago remain.
In the other direction the bound is very loose: at random wrong hypotheses P(llr >= t) is ~45 times below
Markov's 1/t for t = 1..5 (6,000 samples), and the highest null score of a searched run is 9.9 against 20.1.
So the claim "p <= 0.05" is safe in practice with a large margin, but the written derivation (2.6e7) is not
rigorous. Options: (a) keep 2.6e7 and call it an effective count validated by nulls; (b) use the reachable
count (rigorous, costs 4.4 points); (c) calibrate on the recording itself (section 5.2), which needs no N at all.
From v6.1 the search reports both: `p_value` (effective count, used for the verdict) and `p_strict` (reachable
count, `earshot.verdict.n_reachable`).

### 3.4 Score model: two inconsistencies that cost evidence at the truth (fix, then re-check nulls)
- **Timing error beyond the tested window is scored as a miss.** `prop_llr_marginal` gives the 16 % prior mass
  outside +-9 s the factor (1 - p)/(1 - p_chance); the mixture likelihood gives it 1 (if the true shift is
  outside, the tested shifts behave like chance). A missed close aircraft costs -2.5 instead of -1.5. Still an
  honest ratio (mean < 1 under the null), so no false positives; it loses evidence.
- **A found aircraft whose sweep is claimed by a stronger one is scored as a miss** (-2.5). Leaving it out
  (factor 1) is also honest and does not punish two real aircraft heard within 20 s.
LA, in memory, truth / best of 150 random wrong hypotheses: current 43.3 / 1.9; out-of-window neutral 45.4 / 2.2;
plus shadowed neutral 48.1 / 2.2. One case; to confirm on Dallas, Phoenix, Denver and on nulls.
- Aircraft whose closest approach falls outside the recording are tested with a detection curve fitted only on
  aircraft whose closest approach is inside. About 1 in 8 tested aircraft at random places (LA); none at LA's
  truth. Small; leave them out for consistency.
- The loudness term profiles the background rate (a maximum). Monte Carlo under the null: mean LR 0.98-1.23
  (should be <= 1). At most +0.2 on the score; negligible against 20, but not exactly honest. A fixed grid of
  background rates averaged with weights would be exact.

### 3.5 The yes/no test discards the strength of a detection (improvement, modest)
Dallas' only prop is found with z 13 and counts 4.5, the same as z 4.1. From the fit measurements
(`results/likelihood_fit/measurements.json`): of the aircraft found at the truth 45 % have z > 8 and 21 % z > 12;
at wrong places z > 8 happens in 0.05-0.09 % of tests within 2 km and 0 of 99,000 tests beyond 2 km. Three levels
(not found / found / strong) would add about 1.5 per strong detection. Limited by the size of the null sample
(the upper limit of a rate observed 0 times in n tests is ~3/n); more wrong-place tests give more.

## 4. Risks in the direction, not in the code

1. **Everything but the timing law is measured on renders.** Detection curves, chance rates and the jet model
   come from 20 rendered cases; the 10 test cases come from the same renderer. Real data already disagrees:
   Eclipse jets 15 of 15 heard under 3.5 km (fitted on renders: 0.45 at 2 km); Eclipse props 30 % heard at
   5-8 km (renders: 0 of 33 beyond 6 km). The chance rate on real audio (music, machines, birds, traffic) is
   unknown and it is the number the false-positive guarantee rests on.
2. **The timing law (Laplace, b = 5 s) comes from 29 passes labelled by another detector.** Part of the 5 s is
   that detector's labelling error. If our curve test times a real flyby to ~1-2 s, the 5 s prior blurs
   position for nothing. If real errors are larger, close aircraft are missed.
3. **The 10 cases are a development set.** Shortlist window, probe, chance by range, verdict: all tuned looking
   at these cases and their nulls. 3 of 10 is not a test result. The 30 nulls are 10 recordings x 3 traffic
   conditions, not 30 independent recordings.
4. **Most recordings cannot be located in a blind 60 km / 2 h search, by arithmetic.** A found prop is worth
   4-6, a matched jet peak ~1-2, the threshold is 20: it takes about 4 audible aircraft. The one real
   recording had 1 tracked flyby in 20 min. The lever is the search space: with the phone's timestamp
   (+-2 min) the threshold is 16.7; with the city known (10 km) and +-2 min, 12.5.
5. **A single aircraft leaves a ridge, not a point**: along its track with a time shift (Dallas, Phoenix
   runner-ups) and left/right of its track. "Ambiguous" is then the right answer and the output should be the
   ridge (a short list of places), not one point.

## 5. What to do next, in order

### 5.1 Fixes (small, before any new batch)
1. Verdict: posterior-gap rule (3.1).
2. Score: out-of-window mass neutral, shadowed aircraft left out, edge aircraft left out (3.4).
3. Search: blurred probe or refine 30 instead of 10 (3.2).
4. Docs: state N as in 3.3 once decided.
Then one frozen run: 10 cases, 30 nulls, and the 40 held-out cases of T18 with no further changes.

### 5.2 Tests that would change the plan
1. **Refit the three laws on real recordings with our own detector** (Eclipse audio: `flight_zs` at each true
   site): P(found | r), chance rate at wrong sites / wrong times, distribution of the best timing shift.
   This is the test of risk 1 and 2 and decides whether the synthetic results mean anything.
2. **Calibrate on the recording itself.** The loudness term already uses the recording's own peak rate. Do the
   same for props: measure the chance rate on the recording at a few hundred random wrong hypotheses, and
   compare the winner with the same search run on other days' traffic (19 wrong days with none above the
   winner: p <= 0.05, no model, no N). This removes the renders from the guarantee.
3. Honesty check per term and per situation: mean LR at wrong places near airport patterns, under arrival
   streams, at the same place at another hour (where traffic repeats).
4. Search space scaling: rerun 3 cases with the start known to +-2 min; check Phoenix and Dallas cross 16.7.
5. Real recording again with v6 and the known timestamp.

### 5.3 Later
Graded detection strength (3.5); penalty for strong sweeps no aircraft explains (T10); output a ridge for
single-aircraft cases; exact loudness term (grid of background rates).
