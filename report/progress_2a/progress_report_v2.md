---
title: "Can aircraft sounds corroborate where and when audio was recorded?"
subtitle: "Progress report — ORCS E4200"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
---

# 1. The problem, our questions, and headline findings

**The reviewer's problem.** A reviewer receives an audio clip with a claim: *recorded at this place, starting at
this time*. Can the sounds in the clip back it up?

- A **false confirmation** could get a clip published with the wrong place or time.
- Leaving a true claim **inconclusive** only means asking for more evidence.

So we want a rule that tightly caps false support, and a way to tell in advance whether a clip is worth checking.

**Our idea.** Aircraft broadcast their position every few seconds, and these ADS-B tracks are public. As an aircraft
flies past a microphone, the pitch of its engine or rotor tone drops (the Doppler effect). For any claimed place and
time, the tracks predict which tones the clip should contain, and when.

**Our method.** To check a new claim:

1. Pull every aircraft that passed within 5 km of the claimed place during the clip.
2. Predict each aircraft's pitch curve and score how well the spectrogram follows it.
3. Score again with the clock shifted by 24 wrong offsets (2.5–15 min): same audio, same aircraft, curves that
   should not line up.
4. Combine the scores into a likelihood ratio. Above the cut-off the claim is **supported**; otherwise it stays
   **inconclusive** (we have no rule yet to reject a claim).

*Offline*, on recordings whose place and time we know, the true clock gives correct claims and the shifted clocks
give wrong ones. We fit the likelihood ratio and its cut-off on them.

**Our questions.**

- **Q1.** How often are claims we know to be true supported, while false support is held to 5 %?
- **Q2.** Can we predict, from the flight archive alone, whether a clip will be conclusive?
- **Q3.** How often is a wrong place close by still supported?

<div class="headline">
**Headline findings**

- **Q1.** On unseen recordings, false support stays at 5.0–5.4 %; true claims are supported in 36 % / 20 % of
  5-minute clips and 91 % / 69 % of one-hour clips (NYC / A2O).
- **Q2.** Hits expected from the flight archive predict support far better than clip length: about 2.4 expected hits
  give an 80 % chance of support.
- **Q3.** The method is much sharper on time than on place: at the right time, a place 1 km away is still supported
  in 30 % of hours.
</div>

**What changed since the pitch.** We first aimed to locate recordings from scratch. We narrowed the project to
verifying a given claim, and now test it on real recordings with known place and time.

# 2. Data

| Source | What it gives | Size |
|:--|:--|:--|
| adsb.lol archive | aircraft tracks every few seconds, and traffic counts from them | NYC, US and Australian days; 200 places for counts |
| NYC webcam streams (YouTube) | outdoor audio at known buildings; exact place, clock estimated from the same audio | 20 streams, 183 h |
| Australian Acoustic Observatory (A2O) | recorders at quiet sites; exact coordinates, GPS-synced clocks | 13 sites, 112 h |

*Table 1. Data sources.*

- A **pass** is one aircraft at its closest point to the microphone, within 5 km and below 3 km altitude: 5,682
  passes in NYC (mostly jets) and 560 in A2O.
- Hours from the same stream or site share background noise and flight corridors. So every uncertainty interval is
  bootstrapped over the 20 streams and 13 sites, and every predictive model is tested leaving one whole stream or
  site out.

# 3. Step 1 — The sky: how often do planes pass, and how long must we wait?

Before touching audio: how many aircraft fly by? We modelled close propeller traffic (< 2.5 km) over 200 places ×
60 half-hour windows. It averages 1.12 flybys per 30 minutes.

**Counts.** One Poisson rate fails. Letting windows vary (NBD) helps; letting places differ (gamma across places),
plus hour, region and day effects, helps most:

| Count model | AIC |
|:--|:--|
| Poisson (one rate everywhere) | 38,233 |
| NBD (windows vary) | 35,098 |
| gamma across places, NBD windows, + hour, region, day | **32,666** |

*Table 2. Count models for close propeller flybys per 30 minutes.*

- Places dominate: their averages spread far more than one Poisson rate allows (Fig. 1B); only 3.5 % of places
  average 3 or more flybys per 30 minutes.
- Traffic peaks in late morning (Fig. 1C).
- Consecutive windows are correlated (lag-1 0.35), so the tests overstate the sample size.

![](figures/fig_counts3.png){width=100%}

*Figure 1. (A) Windows with 0–10+ flybys, observed and fitted (log scale). (B) Average flybys per 30 minutes across
places: observed, one Poisson rate, gamma across places. (C) Traffic by local hour, relative to 08:00.*

**Waiting times.** Flip counts into waits (600 place-days, censored at the end of the day):

- An exponential wait for the first close flyby is rejected against a Weibull whose hazard falls over time
  (shape 0.62 < 1, LR = 112).
- A gamma mix of exponentials (Pareto II) fits best, and adding Weibull memory on top adds nothing (p = 0.25).
- So the falling hazard comes from places differing, not from memory: the median wait for a first flyby is
  10 minutes in the busiest quarter of places, against 27 minutes at a random place (Fig. 2).

![](figures/fig_waiting.png){width=100%}

*Figure 2. Probability of no close flyby yet (left) and of fewer than 3 (right), over 600 place-days: Kaplan–Meier
(black: all places; grey: busiest quarter) and the fitted exponential, Weibull, Pareto II and Weibull-gamma models.*

**Scope.** These models cover close propellers (< 2.5 km); the audio steps below use all aircraft within 5 km.
Aligning the two is next (§7).

# 4. Step 2 — The microphone: from flybys to audible hits (Q2)

A pass overhead only helps if the microphone hears it.

**Scoring one pass.** Each track predicts the received pitch
$$f(t) = \frac{f_0}{1 - v_r(t)/c},$$
where $v_r(t)$ is the aircraft's speed toward the microphone and $f_0$ its unknown engine tone. We search $f_0$ over
the aircraft type's range and compute a score $z$: how much brighter the spectrogram is along the curve than at
neighbouring frequencies.

- **Shifted clocks:** the same passes slid by 24 offsets (2.5–15 min) through the same audio.
- **Detector hit:** a pass whose $z$ beats the 95th percentile of its scores over all 25 clocks (per hour of audio
  and aircraft class).

**Which passes are heard.** A per-class logit of a hit on log distance:

| Chance of a detector hit at | 0.5 km | 1 km | 2 km | 4 km |
|:--|:--|:--|:--|:--|
| propeller aircraft | 77 % | 64 % | 50 % | 35 % |
| helicopters | 72 % | 54 % | 35 % | 20 % |
| jets | 48 % | 32 % | 19 % | 11 % |

*Table 3. Logit of a detector hit on log distance, NYC and A2O pooled.*

Distance beats a constant for every class. Adding the data source helps for jets and propellers, because quieter A2O
sites hear more distant passes.

**Triage before listening.** Summing these hit probabilities over a clip's archived passes gives its **expected
hits**. A second logit maps expected hits to the chance that the clip is supported by the likelihood rule of Step 3:

- It predicts support far better than clip length (held-out log-likelihood −3,223 vs. −3,919 for length and
  −4,210 for a constant; 6,195 clips of 5–60 min).
- About 1.1 expected hits give an even chance of support; 2.4 give 80 %.
- The fit is accurate below 3 expected hits (92 % of clips) and optimistic above (93 % predicted vs. 83 %
  observed at 3–6 hits).

Before listening, the reviewer can check whether the archive promises enough evidence.

![](figures/fig_decision_lr.png){width=72%}

*Figure 3. Share of clips supported against the hits expected from the archive (95 % Wilson intervals), with the
fitted logit.*

# 5. Step 3 — The verdict: turning clip scores into a likelihood ratio (Q1)

Expected hits tell us whether to listen, not how to issue a calibrated verdict.

**The ideal statistic.** A claim is $c = (x, t)$, a place and a start time, and $E$ the pitch-curve scores in the
clip:
$$\Lambda = \frac{P(E \mid c \text{ correct})}{P(E \mid c \text{ wrong})}.$$
$\Lambda$ measures the acoustic evidence only; the reviewer's prior and error costs set the cut-off (Appendix C).
Our wrong claims cover one case: clocks several minutes off.

**First try: naive Bayes (failed).** Multiplying per-pass likelihoods assumes passes are independent. They are not:
harmonics of one aircraft, shared background noise and aircraft on the same route move together. The same evidence
is counted several times, and a nominal 5 % cut-off let wrong clocks pass in 27.7 % of NYC hours.

**Second try: one observation per clip.** We use the clip's total score as a single observation:

- Standardise each $z$ by the mean and standard deviation of its hour and aircraft class over the 25 clocks
  (floored at −3), and sum into $S$.
- With $n$ the number of passes, fit
$$\log \Lambda(S, n) = \beta_0 + \beta_1 \frac{S}{\sqrt{n}} + \beta_2 \log(1+n)$$
  by logistic regression of true vs. wrong claims, weighting each wrong claim by 1/24 (Appendix C).
- Support when $\Lambda$ beats a cut-off allowing 5 % false support on the training streams. Model and cut-off are
  fitted leaving one stream or site out.

| Held-out recordings | 5 min | 10 min | 30 min | 60 min |
|:--|:--|:--|:--|:--|
| true claims supported, NYC | 36 % | 51 % | 75 % | 91 % |
| true claims supported, A2O | 20 % | 33 % | 59 % | 69 % |
| wrong claims supported (clock off 2.5–15 min) | 5.0 % | 5.0 % | 5.2–5.3 % | 5.4 % |

*Table 4. Clip-level likelihood ratio, leaving one NYC stream / A2O site out (from 2,196 / 1,344 five-minute to
183 / 112 one-hour clips; a clip with no pass is not supported).*

- **Calibration holds:** false support stays at 5.0–5.4 % on unseen recordings, at every clip length. This covers
  only clocks a few minutes off.
- **Length matters:** five minutes is usually too short to confirm a claim (Fig. 4).
- **Caveat:** NYC rates may be optimistic, because NYC clocks were estimated from the same audio.

![](figures/fig_cliplength_lr.png){width=72%}

*Figure 4. True claims supported by clip length (likelihood rule, held out; 95 % bootstrap intervals over
streams/sites).*

**Hour-edge check.** Each hour is scored alone, so shifted curves that run past its edge get the lowest score (34 %
fail within 15 minutes of an edge, against 3.6 % for the true clock). On the middle 30 minutes, where no shifted
curve leaves the audio, both the likelihood and the rank rule hold up (Appendix A).

# 6. Step 4 — Stress test: nearby wrong places (Q3)

Shifted clocks only test wrong times. What if the clock is right but the place is 1–3 km off?

- **Test:** 58 hours from the 6 busiest NYC streams, at the true clock; the claimed place moved 1 km and 3 km in
  three directions.
- **Score:** the likelihood rule was trained only on wrong clocks, and $S$ fails here (Appendix A). We use a simpler
  check: a claim is supported if the passes it clearly hears beat all 24 shifted clocks (Appendix B).

| Claimed place | true | 1 km away | 3 km away |
|:--|:--|:--|:--|
| supported, whole hour | 97 % | 30 % | 8.0 % |
| supported, middle 30 min | 83 % | 14 % | 6.3 % |

*Table 5. Wrong places, threshold-excess rank rule (174 wrong-place claims per distance).*

**Takeaway.** A single aircraft is heard along a whole corridor of places, so the method checks time far more
sharply than place and gives no radius by itself. Extending the likelihood to wrong places is next (§7).

# 7. What still blocks a real verification decision

1. **Broader false-support tests.** Train and test the likelihood on small time errors (seconds), nearby wrong places
   (with a score of heard passes only, §6) and wrong days, keeping each site entirely in development or evaluation.
   Test a Doppler-slope check (a curve must beat a flat line) to suppress chance matches.
2. **Aligning traffic and detection.** Refit the traffic models (§3) on all aircraft within 5 km, and add altitude
   to the hit logit (§4), so a reviewer can forecast expected hits, and so a clip length, from place and hour alone.
3. **Tolerances and a cost-based cut-off.** Fix acceptable time and place tolerances with intended users, and replace
   the fixed 5 % cut-off with the Bayes threshold of Appendix C, which combines the reviewer's prior and the cost of
   a false confirmation against an inconclusive clip.

All numbers come from committed scripts.

<div class="newpage"></div>

# Appendix A. Edge-effect robustness

Share of true claims supported, whole hour vs. middle 30 minutes of each hour (NYC / A2O). The rank rule supports a
claim whose score beats all 24 shifted clocks.

| Rule | Window | 5 min | 10 min | 30 min | 60 min |
|:--|:--|:--|:--|:--|:--|
| Likelihood $\Lambda(S, n)$ | whole hour | 36 / 20 % | 51 / 33 % | 75 / 59 % | 91 / 69 % |
| Likelihood $\Lambda(S, n)$ | middle 30 min | 35 / 24 % | — | 73 / 71 % | — |
| Rank rule on $S$ | whole hour | 34 / 19 % | 47 / 32 % | 70 / 56 % | 85 / 70 % |
| Rank rule on $S$ | middle 30 min | 31 / 23 % | 45 / 37 % | 68 / 65 % | — |
| Rank rule on threshold excess | whole hour | 28 / 14 % | 37 / 23 % | 59 / 46 % | 69 / 62 % |
| Rank rule on threshold excess | middle 30 min | 27 / 19 % | 38 / 32 % | 57 / 62 % | — |

*Table A1. Edge check. On the middle 30 minutes the likelihood keeps 5.0–5.6 % false support.*

**Why $S$ fails on wrong places.** $S$ adds up every pass, including the many that are not heard, and those still
score a little higher at the true clock seen from a wrong place. The rank rule on $S$ supported 100 % of places
3 km away over whole hours, and 73 % on the middle 30 minutes. The threshold-excess score counts only heard passes,
which is why Q3 uses it.

# Appendix B. Scoring objects

| Object | Definition | Used in |
|:--|:--|:--|
| pass score $z$ | brightness along the predicted pitch curve vs. neighbouring frequencies | everywhere |
| detector hit | $z$ above the 95th percentile of its 25 clock scores (per hour and class) | hit logit, expected hits (§4) |
| clip score $S$ | sum of $z$ standardised over the 25 clocks, floored at −3 | likelihood (§5) |
| threshold-excess score | sum over passes of $\max(z - \text{hit threshold}, 0)$ | Q3 (§6) |
| rank rule | support if the clip score beats all 24 shifted clocks (nominal 4 % false support if the 25 clocks are interchangeable, which we cannot verify) | Q3 (§6), Appendix A |
| $\Lambda(S, n)$ | fitted likelihood ratio of true vs. wrong claims | Q1, Q2 (§4–5) |

*Table B1. The scores used in this report.*

# Appendix C. Likelihood ratio, weighting, and the Bayes cut-off

**Why the 1/24 weight.** Each clip gives one true claim and 24 wrong ones. Logistic regression estimates
$$\log \frac{P(\text{true} \mid x)}{P(\text{wrong} \mid x)} = \log \frac{P(x \mid \text{true})}{P(x \mid \text{wrong})} + \log \frac{\pi_{\text{true}}}{\pi_{\text{wrong}}}.$$
Weighting wrong claims by 1/24 makes the two classes equally heavy, so $\pi_{\text{true}} = \pi_{\text{wrong}}$, the
prior term vanishes, and the fitted log-odds is $\log \Lambda(x)$ with $x = (S, n)$.

**Why these features.** If pass scores were independent, $S$ would spread like $\sqrt{n}$, so $S/\sqrt{n}$ puts
clips of different sizes on one scale. $\log(1+n)$ lets the baseline shift with the number of passes, which absorbs
the dependence the naive Bayes model ignored.

**Bayes cut-off (future).** Let $C_{FP}$ be the cost of a false confirmation and $C_{FN}$ the cost of leaving a true
claim inconclusive. Supporting a claim minimises expected cost when
$$\Lambda > \frac{C_{FP}}{C_{FN}} \cdot \frac{P(\text{wrong})}{P(\text{correct})}.$$
The fixed 5 % cut-off of this report stands in for this threshold until costs and priors are set with users.
