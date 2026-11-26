---
title: "Verifying where and when a recording was made from the aircraft heard in it"
subtitle: "Progress report — ORCS E4200 Data-Driven Decision Modeling"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
geometry: margin=0.85in
fontsize: 10pt
colorlinks: true
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

# 1. Question and decisions (revised)

A newsroom verification team receives a clip with a claim: *filmed here, starting at this time*. Propeller planes
and helicopters leave a Doppler tone in the audio, and most aircraft broadcast their position (ADS-B), archived
publicly. For a claimed place and start, the archive predicts which aircraft should be heard and when; we score how
well the recording fits and compare with the same recording at wrong places and times. Two decisions:

1. **Support, contradict, or escalate** the claim, with false confirmations capped at 5 % (confirming a fake costs
   more than leaving a claim open).
2. **Is the clip long enough** to be conclusive at that place and hour?

**Changes since the brief.** (i) We added *locate*: find the place in a 10 × 10 km box, a by-product of the same
score. (ii) We dropped claims with an unknown start time: the search was slow and never worked on real audio, so the
start must be known to a few seconds. (iii) Real recordings need hours where rendered ones need minutes (§4), which
makes decision 2 central rather than secondary. (iv) The "A/B test on held-out sites" of the brief is replaced by
cross-validation grouped by site.

# 2. Data

| Source | What it gives | Used for |
|:--|:--|:--|
| [adsb.lol](https://github.com/adsblol/globe_history_2025) archives | every aircraft's position every few seconds; low-altitude US extracts | predicted passes; count and timing models |
| Rendered recordings | 10 US regions, 30 min each: real traffic and background noise, recorded aircraft sounds | error rates with known truth |
| [Eclipse Soundscapes](https://zenodo.org/communities/eclipsesoundscapes) | AudioMoth recorders, April 2024; 34 sites × 4 h | real audio; volunteer coordinates can be km off |
| Australian Acoustic Observatory | fixed sites with GPS clocks; 33 site-days | real audio with exact clocks |
| NYC railcam (YouTube) | 20 finished streams, 186 h; camera building identified | real audio with known place: 2,733 close low passes |

**Is it enough?** For traffic, yes by far. For detection, we have 292 labelled real flybys at 13 Eclipse sites and
2,733 passes in New York. For rare error rates (a 5 % cap needs hundreds of wrong claims per recording), real
recordings are too few, so error rates come from permutations on each recording and from rendered recordings, and
real recordings check that the method holds in practice.

# 3. Method

**Score.** For a candidate place $O$ and start time, each aircraft in range has a predicted received frequency
$f(t) = f_0\,\rho(t)$, where $\rho(t) = 1/(1 - v_r(t)/c)$ follows from its track and $f_0$ (engine or rotor tone)
is unknown. In log frequency $f_0$ is only a vertical shift, so we slide the predicted curve over the spectrogram,
keep the best $f_0$, and compare the line's brightness with neighbouring frequencies (a z-score). Each aircraft heard
or missed adds a log-likelihood ratio built from fitted laws (detection vs distance, timing error, chance rate on
this recording); the score is their sum.

**Decision rule.** The same score is computed at 150 wrong times and 150 wrong places on the *same* recording;
$p$ is the share that fit at least as well (an exact permutation test). The claim is supported if $p \le 0.05$.

**Course models.**

- *Counts (Topic 2).* Close (< 2.5 km) propeller flybys per 30 min, 200 cells × 60 windows = 12,000 windows:
  Poisson, Poisson regression, latent classes, NBD, zero-inflated and place-level mixtures, compared by LRT, AIC, BIC.
- *Timing (Topic 3).* Wait to the 1st and 3rd close flyby on 600 cell-days, right-censored at the end of the day
  (66 and 152 censored): exponential, Weibull, exponential-gamma, Weibull-gamma, checked against Kaplan-Meier.
- *Binary choice (Topic 4).* Logit of "flyby found" on 292 real flybys, with distance, altitude, speed, type and
  background as candidates; leave-one-site-out log-likelihood and Brier score, site random effects.
- *Validation.* Every comparison across sites holds out whole sites, so no site tunes its own test.

# 4. Preliminary results

| Test | Truth | Result |
|:--|:--|:--|
| Verify, rendered (10 regions) | exact | 10/10 true claims supported; **9/300 false claims supported (3 %)** |
| Locate, rendered | exact | 10/10 found, median error 152 m; 9/10 wrong starts rejected |
| Eclipse, 34 sites × 4 h | internal | 12 sites placed (the place chosen from 3 hours fits the 4th, for $\ge$ 3 of 4 hours; ~1 in 2,000 by luck) |
| A2O, 11 site-days | GPS clock | 3 placed: too few close aircraft |
| NYC railcam, 20 streams | building | verify 17/20 (3/40 at ±2 h); audio alone puts the camera a median **71 m** from the building (19/20 within 160 m; 100 m with a truth-blind pass selection), clock to ±0.5 s |

**Counts (Fig. 1).** Poisson is rejected outright (LR = 3,137 against NBD). The best model by AIC and BIC is an NBD
over windows with gamma heterogeneity across places and hour, region and day covariates (AIC 32,666 against 38,233
for Poisson). The mean is 1.1 flybys per 30 min, but only 3.5 % of places average 3 or more. Traffic peaks in the
late morning (×1.24 at 10:00 against 08:00) and drops to about two thirds by 17:00.

**Timing (Fig. 2).** The exponential is rejected against the Weibull (LR = 112, p < 10^-25^), whose shape
$c = 0.62 < 1$: the longer one waits, the less likely a flyby becomes. The exponential-gamma (Pareto II) fits as well
with the same number of parameters and is best by AIC and BIC, and adding Weibull duration dependence to it gains
nothing (p = 0.25). So the falling hazard is **heterogeneity between places**, not memory: busy places deliver
quickly, quiet ones rarely. At the busiest quarter of places, the median wait to a first close flyby is 11 min
(80 % within 37 min) and to a third 40 min (80 % within 99 min); at a random place the first takes 27 min.

![](figures/fig1_counts.png){width=49%} ![](figures/fig2_waiting.png){width=49%}

*Figure 1 (left). Close propeller flybys per 30-min window: observed and fitted models (log scale).
Figure 2 (right). Share of cell-days still waiting for a first close flyby: Kaplan-Meier and fitted models.*

**Detection (Fig. 3).** On real flybys, distance and altitude carry the model; aircraft type, speed, background
level and site effects add nothing measurable (all LRT p > 0.19). The probability of finding a flyby is about 0.60 at
1 km, 0.36 at 2 km and 0.10 at 6 km. The law fitted on rendered audio is far too optimistic (leave-one-site-out
log-likelihood −241 against −145 for the logit in log distance, −129 with altitude). Yet plugging the real law into
the score places the same 12 Eclipse sites (3 gained, 3 lost): a much better likelihood does not yet give better
decisions, so the score keeps the rendered law for now.

**New York (Fig. 4).** At the true position and clock, 900 of 2,733 close low passes are heard, 757 above chance:
75 % of propeller passes (null 7 %), 58 % of helicopters (null 4 %) and 19 % of jets (null 5 %).

![](figures/fig3_detection.png){width=49%} ![](figures/fig4_nyc_heard.png){width=49%}

*Figure 3 (left). Real flybys found by distance (95 % Wilson intervals) and the fitted logit.
Figure 4 (right). NYC railcam: passes heard at the true position and clock, and with the clock moved ±2 h.*

# 5. What held, and what did not

| Expected in the brief and pitch | Found |
|:--|:--|
| False confirmations can be held under 5 % | Held: 3 % on rendered recordings; 3/40 nulls in New York |
| Traffic counts are overdispersed (NBD over Poisson) | Held, and heterogeneity across places is the main driver |
| Gaps between flybys are roughly exponential | **Not held**: Pareto II; flybys come from a mix of busy and quiet places |
| Aircraft type matters for detection | **Not held**: distance and altitude suffice |
| A few minutes of audio are enough | **Not held** on real audio: real flybys are much fainter than rendered ones |
| We can tell in advance which hours will work | **Not yet**: a logit on local traffic does not beat a constant (CV log-loss 0.662 vs 0.686) |

# 6. Current barriers and next steps

1. **Decision layer.** Replace the fixed $p \le 0.05$ by a threshold that minimises expected cost, with an explicit
   cost for escalating a clip to an analyst, and show the trade-off curve. Build decision 2 from the fitted count and
   timing models (probability of at least *k* close flybys in *t* minutes at a place and hour, with gamma
   heterogeneity), then validate it by cutting the New York streams into clips of 2 to 60 minutes.
2. **False detections at a wrong place**: 9.3 % against 5 % aimed. The excess comes from real sounds: the tested
   aircraft seen from a wrong place (one pass alone cannot pin a position) or another aircraft's line nearby.
   Requiring the Doppler slope (the curve must beat a flat line) keeps more true detections than a higher threshold
   at the same false-alarm rate (618 vs 584 at 1.9 % at wrong times), but wrong-place detections only drop to 8.8 %.
   Verification therefore rests on several passes; the slope rule is to adopt and validate on held-out streams.
3. **Short real clips.** Real flybys give z $\approx$ 4–8 against 10–40 when rendered; decision 2 will say where minutes
   are enough (busy places) and where to escalate directly.
4. **Reproducibility.** The final code will ship with one day of New York ADS-B, the committed results, and a single
   script regenerating every number and figure; audio from volunteers and YouTube is fetched by script, not
   redistributed.

*Figures: `python scripts/report_figures.py` (from committed results); numbers: `results/` and `docs/`.*
