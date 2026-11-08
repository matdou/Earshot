# Data science notes: assumptions, distributions, findings

A running record of the statistical side of Earshot: which assumptions the score rests on, what the data
says about them, and what is still open. Each finding cites its source (a file under `results/`, a commit
or `docs/feasibility.md`). Keep it short; add a line when a test confirms or breaks an assumption.
Last update: 2026-11-08.

## 1. What the score assumes

`full_score` (`scripts/tbd_search.py`) is a sum of log likelihood ratios, one per flight passing a candidate
place, plus jet loudness timing. It treats each flight as an independent trial:
- at the right place, a flight is "found" (spatial-contrast z > 4) with probability `p_heard(r)`: 0.8 under
  2.5 km slant range, 0.3 beyond (guessed, see 3.1);
- at a wrong place, with probability `P_CHANCE` = 0.019 (measured: 733 flight tests at 50 wrong candidates,
  Oyster Bay, real recording);
- so at a wrong place the number of chance hits among n flights should be about Binomial(n, 0.019).

The verdict compares the winner with the other refined candidates (exponential tail fit, `final_verdict`).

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

## 5. Distribution assumptions to test

- **Flyby counts per 30 min are Poisson?** Traffic is bursty (training circuits, morning peaks, weekends,
  weather), so counts are probably overdispersed (variance > mean, negative binomial). Matters for the
  exposure map: P(>= 2 flybys) from a mean rate differs between the two. Task T7.
- **Chance hits at a wrong place are Binomial(n, 0.019)?** Overdispersion, or clustering by aircraft, time
  or area, means remaining hidden correlation, which inflates scores and produces false "located". Task T8.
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
