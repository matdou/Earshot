---
title: "Can aircraft sounds corroborate where and when audio was recorded?"
subtitle: "Progress report — ORCS E4200"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
---

# 1. The problem and our questions

**The reviewer's problem.** A reviewer receives an audio clip with a claim: *recorded at this place, starting at
this time*. Can the sounds in the clip back up the claim? Two errors are possible, and they do not cost the same:
a false confirmation could lead a reviewer to publish a clip with the wrong place or time, while leaving a true claim *inconclusive* only means asking for
more audio or other evidence. We therefore want a decision rule that tightly caps false support, and a way to tell
the reviewer in advance whether a clip is long enough to be worth checking.

**Our idea.** Aircraft broadcast their position every few seconds, and these ADS-B tracks are public. As an aircraft
flies past a microphone, the pitch of its engine or rotor tone drops (the Doppler effect). For any claimed place and
time, the tracks predict which tones the clip should contain, and when.

**Our method, in four steps.**

To check a new claim:

1. Pull every aircraft that passed within 5 km of the claimed place during the clip.
2. Predict how each aircraft's pitch should change over time, and score how well the spectrogram follows that curve.
3. Repeat the scoring with the clock shifted by 24 wrong offsets (2.5 to 15 minutes earlier or later). These
   controls use the same audio and aircraft, at times when the curves should not line up. For a new claim they
   serve as a yardstick: each pass score is standardised against its scores at all 25 clocks.
4. Add up the standardised scores and convert the total into a likelihood ratio. If it clears the cut-off, the
   claim is **supported**; otherwise it stays **inconclusive** (we have no rule yet to reject a claim).

Offline, on recordings whose place and time we know, the true clock gives examples of correct claims and the 24
shifted clocks give examples of wrong ones; we fit the likelihood ratio and its cut-off on them.

**Our questions.**

- **Q1.** How often are claims we know to be true supported, while false support is held to 5 %?
- **Q2.** Can we predict, from the flight archive alone, whether a clip will be conclusive?
- **Q3.** How often is a wrong place close by still supported?

**What changed since the pitch.** We originally aimed to locate recordings from scratch. We narrowed the project to
verifying a given claim, and we now evaluate the method on real recordings with known place and time.

# 2. Data

| Source | What it gives | Size |
|:--|:--|:--|
| adsb.lol archive | aircraft tracks every few seconds | NYC, US and Australian days |
| NYC webcam streams (YouTube) | outdoor audio at known buildings; exact place, clock estimated from the same audio (§5) | 20 streams, 183 h |
| Australian Acoustic Observatory (A2O) | recorders at quiet sites; exact coordinates, GPS-synced clocks | 13 sites, 112 h |
| Traffic counts (adsb.lol) | propeller aircraft within 2.5 km per 30 min | 200 places × 60 windows; 600 place-days |

A **pass** is one aircraft at its closest point to the microphone, within 5 km and below 3 km altitude: 5,682 passes
in NYC (mostly jets) and 560 in A2O. Because hours from the same stream or site share background noise and flight
corridors, every uncertainty interval is bootstrapped over the 20 streams and 13 sites, and every predictive model is
evaluated leaving one whole stream or site out.

# 3. Methods

**3.1 The decision.** A claim is $c = (x, t)$, a place and a start time, and $E$ is the set of pitch-curve scores in
the clip. The ideal test statistic is the likelihood ratio
$$\Lambda = \frac{P(E \mid c \text{ correct})}{P(E \mid c \text{ wrong})}.$$
We can estimate scores under correct claims from labelled recordings. Scores under wrong claims depend on how the
claim fails: a few seconds or 1 km off can still align with the same aircraft, whereas a wrong day yields unrelated
tracks, though chance matches remain possible. Our 24 shifted clocks represent one failure mode only: time errors of
several minutes. How far off a claim may be and still count as right depends on the reviewer's use and is not fixed yet.

**3.2 Scoring one pass.** Each track predicts the received pitch
$$f(t) = \frac{f_0}{1 - v_r(t)/c},$$
where $v_r(t)$ is the aircraft's speed toward the microphone and $f_0$ its unknown engine tone. We search $f_0$ over
the aircraft type's range, keep the best fit, and compute a score $z$: how much brighter the spectrogram is along the
curve than at neighbouring frequencies. For shifted clocks, the same passes are slid through the audio. Each hour is
scored on its own, and any curve that runs past the hour's edge or fails our curve-shape checks gets the lowest score. This
penalises shifted clocks near the edges (34 % fail within 15 minutes of an edge, against 3.6 % for the true clock);
§4.1 checks its effect.

**3.3 Detector hits and the rank baseline.** Two quantities are used besides the likelihood of §3.4. (1) A
**detector hit** is a binary flag: a pass score above the 95th percentile of its scores pooled over all 25 clocks,
within each hour of audio and aircraft class. Hits feed the hit-probability and triage analyses of §4.2, not the
likelihood score $S$. (2) The **rank rule** is a simple baseline: it supports a claim whose clip score beats all 24
controls on the same score $S$ (§3.4), except for wrong places (§4.3). Its nominal 4 % false-support bound assumes the 25 clocks are exchangeable, which we cannot verify.

**3.4 Turning scores into a likelihood.** *First try: naive Bayes (failed).* We modelled each pass separately
(heard vs. not heard) and multiplied the per-pass likelihoods, assuming independence. That failed because the
harmonics of one aircraft, a shared background noise and aircraft on the same route move together. Multiplying
counts the same evidence several times, so the rule was badly overconfident: a nominal 5 % cut-off let wrong clocks
pass in 27.7 % of NYC hours (exploratory run, earlier threshold).

*Second try: one observation per clip.* Rather than modelling the correlation between passes, we treat the clip's
total score as a single observation. Each pass score $z$ is standardised by the mean and standard deviation of all
scores of its hour of audio and aircraft class at the 25 clocks (and floored at −3); $S$ is the sum of these
continuous standardised scores, not a count of hits. With $n$ the clip's number of passes, we estimate
$$\Lambda(S, n) = \frac{P(S, n \mid \text{true})}{P(S, n \mid \text{wrong})},$$
where "wrong" means the clock shifted by 2.5–15 minutes. The pass count enters because the scale and the baseline of
$S$ both grow with the number of passes.
Because the whole clip is one data point, the dependence among its passes no longer inflates confidence. We estimate
$\log \Lambda(S, n)$ by a logistic regression of true vs. wrong claims on $S/\sqrt{n}$ and $\log(1+n)$, weighting the 24 wrong claims by 1/24 so the fitted log-odds equal the log-likelihood ratio.
A claim is supported when $\Lambda$ exceeds a cut-off set on the training streams to allow 5 % false support. Model
and cut-off are fitted leaving one stream or site out, so false support is measured on unseen recordings.

**3.5 Course models, and how they feed the decision.** Whether a clip will be conclusive depends on how many aircraft
pass and how likely each is to give a hit. (i) **Binary choice:** a per-class logit of a detector hit on log distance
and data source gives each archived pass a hit probability. (ii) **Triage before listening (Q2):** summing these
probabilities over a clip gives its *expected hits*, from the archive alone; a second logit maps expected hits to the
chance the clip is supported. (iii) **Counts and waiting times:** Poisson, NBD and gamma-across-places models with hour,
region and day effects, and exponential, Weibull and exponential-gamma (Pareto II) waiting times, describe traffic by place and hour, so expected hits can be forecast before any audio
is collected.

# 4. Preliminary results

Q1 uses the likelihood; Q2 and Q3 still use the simpler rank rule (moving them is next, §5).

**4.1 Q1: the clip-level likelihood ratio (Table 1).**

| Held-out recordings | 5 min NYC | 5 min A2O | 60 min NYC | 60 min A2O |
|:--|:--|:--|:--|:--|
| true claims supported | 36 % | 20 % | 91 % | 69 % |
| wrong claims supported (clock off 2.5–15 min) | 5.0 % | 5.0 % | 5.4 % | 5.4 % |

*Table 1. Clip-level likelihood ratio, leaving one NYC stream / A2O site out (2,196 / 1,344 five-minute and
183 / 112 one-hour clips; a clip with no pass is not supported).*

The likelihood rule keeps its calibration out of sample: set to 5 % on the training streams, false support stays at
5.0–5.4 % on unseen streams and sites. This is our first measured false-support rate, though it covers only
minute-scale clock errors. On the middle 30 minutes of each hour, where no shifted curve leaves the audio, the
likelihood still supports 35 % / 24 % of true claims at 5 minutes and 73 % / 71 % at 30 minutes, with 5.0–5.6 %
false support, so the edge penalty does not drive it. Short clips rarely confirm a true claim, so an unmatched five-minute clip should remain
inconclusive. NYC rates may be optimistic, because NYC clocks were estimated from the same audio.

**Comparison with the rank rule.** Ranking a claim against its 24 controls gives similar true-claim support (34 % /
19 % at 5 minutes, 85 % / 70 % at an hour, NYC / A2O; Fig. 1 left), but relies on the unverified exchangeability
assumption. Restricting it to the middle 30 minutes of each hour, where no shifted curve leaves the audio, barely
changes its support (31 % / 23 % at 5 minutes, 68 % / 65 % at 30 minutes), so the edge penalty does not drive it.

**4.2 Q2: the flight archive predicts rank-rule support (Table 2, Fig. 1 right).** Here a detector hit is the pooled
95th-percentile flag of §3.3.

| Chance of a detector hit at | 0.5 km | 1 km | 2 km | 4 km |
|:--|:--|:--|:--|:--|
| propeller aircraft | 77 % | 64 % | 50 % | 35 % |
| helicopters | 72 % | 54 % | 35 % | 20 % |
| jets | 48 % | 32 % | 19 % | 11 % |

*Table 2. Logit of a detector hit on log distance, NYC and A2O pooled.*

Distance beats a constant for every class, and adding the data source improves the fit for jets and propeller
aircraft, because quieter A2O sites detect far more distant passes. Summing the hit probabilities over a clip
predicts rank-rule support far better than clip length does (held-out log-likelihood −3,036 vs. −3,883 for length
and −4,149 for a constant, over 6,195 clips of 5 to 60 minutes). About 1.1 expected hits give an even chance of
support, and 2.3 give 80 %. The fit is accurate below 3 expected hits (93 % of clips) and optimistic above (93 %
predicted vs. 83 % observed at 3–6 hits). This links the course models to the decision: before listening, the
reviewer can check whether the archive promises enough evidence.

![](figures/fig_clip_precision.png){width=100%}

*Figure 1. Left: true claims supported by clip length (rank rule; 95 % bootstrap intervals over streams/sites).
Right: share of clips supported against the hits expected from the archive (95 % Wilson intervals), with the
fitted logit.*

**4.3 Q3: wrong places close by, rank rule.** On 58 hours from the 6 busiest NYC streams, at the true clock, we moved the claimed
place 1 km and 3 km in three directions (174 claims each) and applied the rank rule. Here the score is the sum of how
far each pass clears its hit threshold, not $S$: $S$ also counts the many passes that are not heard, and their
scores still favour the true clock at a wrong place, so $S$ supported 73 % of places 3 km away. With the threshold
score, the true place was supported in 97 % of hours, a place 1 km away in 30 % and 3 km away in 8.0 % (83 %, 14 %
and 6.3 % on the middle 30 minutes of each hour). Because a single pass is heard along a corridor of places, the
method checks a time far more sharply than a position, and gives no radius by itself.

**4.4 Traffic counts and waiting times (Fig. 2, 3).** As a first step toward forecasts before recording, and before
expanding to all aircraft within 5 km (§5), we modelled close propeller traffic (< 2.5 km).

It averages 1.12 flybys
per 30-minute window, but is far from Poisson:

| Count model | AIC |
|:--|:--|
| Poisson (one rate everywhere) | 38,233 |
| NBD (windows vary) | 35,098 |
| gamma across places, NBD windows, + hour, region, day | **32,666** |

Differences between places dominate (Fig. 2B; only 3.5 % of places average 3 or more flybys per 30 minutes), and
traffic peaks in late morning before falling to about two-thirds by 17:00 (Fig. 2C). Consecutive windows are
correlated (lag-1 0.35), so likelihood-ratio tests overstate the effective sample size and should be read alongside
the observed fit (Fig. 2A).

Waiting times point to the same mechanism (Fig. 3). On 600 place-days, censored at the end of the day, an exponential wait
for the first close flyby is rejected against a Weibull with a falling hazard (shape 0.62 < 1, LR = 112). An
exponential-gamma (Pareto II) wins on AIC and BIC with the same number of parameters, and adding Weibull duration
dependence adds nothing (p = 0.25). The falling hazard is therefore heterogeneity across
places, not memory: in the busiest quarter of places the median wait is 10 minutes for a first flyby and 38 for a
third, against 27 minutes for a first flyby at a random place.

![](figures/fig_counts3.png){width=100%}

*Figure 2. (A) Windows with 0–10+ flybys, observed and fitted (log scale). (B) Average flybys per 30 minutes across
places: observed, one Poisson rate, gamma across places. (C) Traffic by local hour, relative to 08:00.*

![](figures/fig_waiting.png){width=100%}

*Figure 3. Probability of no close flyby yet (left) and of fewer than 3 (right), over 600 place-days: Kaplan–Meier
(black: all places; grey: busiest quarter) and the fitted exponential, Weibull, Pareto II and Weibull-gamma models.*

# 5. What still blocks a real verification decision

1. **Broader false-support tests.** The clip likelihood holds 5 % false support for clocks minutes off, and the
   rank rule was tested at 1–3 km. We still need to test the clip likelihood on small time errors (seconds), nearby
   wrong places and wrong days, keeping each site entirely in either development or evaluation. We will also test a
   Doppler-slope check (a curve must beat a flat line) to suppress chance matches.
2. **Clean NYC clocks.** NYC clocks were estimated from the audio that is then scored; next we estimate each stream's
   clock on separate hours, with GPS-synced A2O as our cleanest benchmark.
3. **Aligning traffic and detection.** The count and waiting-time models cover propeller aircraft within 2.5 km,
   while the decision uses all aircraft within 5 km (mostly jets in NYC). Refitting them on that scope, and adding
   altitude to the hit logit, will let a reviewer forecast expected hits, and so a recommended clip length, from
   place and hour alone.
4. **Tolerances and a cost-based cut-off.** We will fix acceptable time and place tolerances with intended users, and
   replace the fixed 5 % cut-off with one that minimises expected cost, trading a false confirmation against
   escalating an inconclusive clip to an analyst. All numbers come from committed scripts.
