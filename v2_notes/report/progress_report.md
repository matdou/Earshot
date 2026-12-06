---
title: "Is this clip really from here and now? Verifying recordings from the aircraft heard in them"
subtitle: "Progress report, ORCS E4200 Data-Driven Decision Modeling (Fall 2026)"
author: "Mathis Doutre, Jules Charrier, Pauline Arrighi"
date: "December 5, 2026"
---

# 1. The decision problem

A newsroom receives a video with a claim: *recorded at this place, starting at this time*. Aircraft broadcast their position every second (ADS-B), and these tracks are archived publicly. So for any claimed place and time, the archive tells us which aircraft *should* be audible in the clip and when. If the clip is genuine, some of them should be heard at the predicted moments. The verification team has two decisions to make:

1. **Verdict:** *support* the claim, *contradict* it, or *escalate* it to a human analyst. A false confirmation costs the most, so we cap it at 5 %.
2. **Is the clip conclusive?** Does it contain enough aircraft to decide? If not, "not supported" means "too short", not "false", and the clip should be escalated.

To address these two decisions with the tools of ORCS E4200, we break the problem into three modeling questions: **quantity** (how many aircraft pass near a place: Poisson vs NBD), **timing** (how long until 1, 2, or 3 planes pass: Exponential vs Weibull vs Exponential-Gamma / Weibull-Gamma), and **choice** (given that a plane passes, is it actually heard: logistic regression). Because this is a progress report, we build the model step by step, show what worked and what did not, and explain our next direction.

# 2. Data and scope

We use three datasets: a US flight-track sample for counts and waiting times, noisy city audio from New York, and quiet rural recordings from Australia to test our results in a very different setting.

| Source | What it gives | Size |
|:--|:--|:--|
| Public ADS-B archive ([adsb.lol](https://www.adsb.lol/)) | Flight tracks used both for our 200 populated US locations (low-altitude passes within 5 km over 10 daytime hours) and to compare against every NYC and A2O audio recording | 200 US places × 20 half-hour windows = 4,000 windows, plus all NYC & A2O recording days |
| NYC urban audio ([YouTube railcam](https://www.youtube.com/watch?v=81zxtE82Eik) + team street clip) | Noisy city outdoor audio at known locations and times; heavy air traffic (~54 passes/hour within 5 km) | 3 full hours (162 passes < 5 km) + 20-min unseen Manhattan clip |
| [Australian Acoustic Observatory (A2O)](https://acousticobservatory.org/) | Quiet rural field sensors (Townsville & Aroona; exact unblurred sensor coordinates obtained from A2O by email); much lower background noise and far fewer planes (~6 passes/hour), so aircraft are heard more clearly and from farther away | 5 sensors, 8 hours (50 passes < 5 km) |

To connect flight tracks to audio, an acoustic detector compares each passing aircraft's predicted pitch drop (the Doppler effect) against the recording and outputs a single match score. We treat propeller planes, helicopters, and jets separately, and drop unlabeled tracks so types are never mixed. Because field recorders in A2O can have small clock drift relative to GPS time, we first lock each sensor's time offset before running the statistical analysis below.

**Scope note.** Most of our difficulties so far were on the engineering side (runtime speed, scaling the pipeline, and signal-processing settings). Because those details are outside the scope of ORCS E4200, we leave them out here and focus on the data and decision models, especially now that we found how strongly aircraft in the same clip are correlated.

# 3. Flyby counts and waiting times

Before listening to a clip, a reviewer needs to know how often aircraft pass near a typical location. We extracted all low-altitude passes within 5 km (matching our 5 km hearing radius in Section 4) across 200 populated US locations over a 10-hour daytime window (`2025-07-15`, 4,000 half-hour windows) and fit our count and waiting-time models by maximum likelihood.

**Quantity (Poisson vs NBD).** Across the 4,000 half-hour windows, the average is 2.27 close passes per 30 minutes, yet 45.2 % of windows are empty. A constant-rate Poisson model ($\lambda = 2.27$, $\text{LL} = -13{,}153.5$, $\text{AIC} = 26{,}308.9$) fits poorly: it predicts far too few empty windows and almost no windows with 10+ passes. Mixing the Poisson rate with a Gamma distribution to allow unobserved heterogeneity across places gives the Negative Binomial (NBD) ($r = 0.407$, $\alpha = 0.180$, $\text{LL} = -7{,}655.1$, $\text{AIC} = 15{,}314.3$), which improves AIC by 10,995 points with one extra parameter and matches both the zero spike and the heavy right tail (Fig. 1A).

**Timing (waiting for the 1st, 2nd, and 3rd pass).** We next model how long a recording must last before 1, 2, or 3 aircraft pass within 5 km, accounting for right-censoring when the 10-hour window ends before $k$ planes arrive.

| Target | Censored | Exponential AIC | Weibull AIC ($c$) | Exp-Gamma AIC | Median wait (Exp-Gamma) |
|:--|:--:|:--:|:--:|:--:|:--:|
| 1st pass | 11 / 200 | 605.2 | **462.8** ($c = 0.54$) | 500.1 | **34 min** (80 %: 144 min) |
| 2nd pass | 22 / 200 | 981.9 | 700.3 ($c = 0.68$) | **688.2** | **63 min** (80 %: 294 min) |
| 3rd pass | 31 / 200 | 1,180.7 | 779.5 ($c = 0.75$) | **758.1** | **97 min** (80 %: 437 min) |

*Table 1. Right-censored waiting-time models across 200 US places (10-hour daytime window, within 5 km; Weibull-Gamma for 1st pass gives AIC = 464.4, $c = 0.57$).*

Comparing the models against the observed Kaplan-Meier stairs (Fig. 1B), Exponential models lose by 105 to 423 AIC points on every target: they are too slow at the start (missing busy cities that see a plane in minutes) and drop too fast in the tail (missing quieter towns). For the 1st pass, Weibull ($c = 0.54 < 1$) captures the steep initial drop, and adding a Gamma mixture (Weibull-Gamma, AIC = 464.4) adds nothing. For the 2nd and 3rd passes, pure Exponential-Gamma (constant hazard at each place, Gamma-distributed across places) beats Weibull by 12 to 21 AIC points and stays close to the observed curve. This is a selection effect: busy places see planes quickly, so the places still waiting are mostly quiet ones.

![](figures/fig1_counts_timing.png){width=88%}

*Figure 1. (A) Observed 30-minute close-pass counts across 200 US places vs Poisson and NBD. (B) Observed empirical survival stairs (Kaplan-Meier) vs fitted Exponential and Exponential-Gamma curves for waiting until the 1st and 3rd pass (2nd pass in Table 1).*

# 4. Hearing probability

Many aircraft that pass within 5 km are still too quiet to detect. For every pass in our NYC urban hours ($n = 162$) and our quiet rural A2O validation hours ($n = 50$), we compare its match score at the true time against 24 shifted (wrong) times in the same recording. We label a pass heard when it beats the 95th percentile of its 24 wrong-time controls by at least 2 standard deviations.

We fit a simple logistic regression capturing observed heterogeneity (distance $d$ including altitude, ground speed $v$, and whether the sensor is in a quiet rural A2O site):
$$\text{logit}\, P(\text{heard}) = \beta_0 + \beta_d \log\frac{d}{1\text{ km}} + \beta_v \frac{v}{100\text{ m/s}} + \beta_{\text{quiet}}\,\mathbf{1}_{\text{A2O}}.$$

| Covariate | Estimate ($\beta$) | Std. Error | Odds Ratio | 95 % CI for $\beta$ | Interpretation |
|:--|:--:|:--:|:--:|:--:|:--|
| Intercept ($\beta_0$) | +1.49 | 0.50 | 4.42 | [+0.51, +2.46] | Baseline log-odds at 1 km (NYC) |
| $\log(\text{distance / 1 km})$ | −1.00 | 0.41 | 0.37 | [−1.80, −0.20] | Farther passes are much harder to hear |
| Speed (per 100 m/s) | −1.19 | 0.46 | 0.30 | [−2.09, −0.28] | Fast planes (jets) cross too briefly |
| Quiet rural site (A2O) | +0.78 | 0.53 | 2.18 | [−0.26, +1.82] | Quiet sites more than double hearing odds |

*Table 2. Pooled logistic regression of $P(\text{heard})$ across NYC urban ($n=162$) and A2O rural ($n=50$) passes within 5 km.*

In noisy NYC, the hearing rate drops from 54 % (< 2 km) to 15 % (2 to 3.5 km) and 0 % (0/17) at 3.5 to 5 km (Fig. 2A). In quiet rural A2O, despite having about 9× fewer planes per hour, we still hear 58 % (14/24) of aircraft at 3.5 to 5 km. Across aircraft types (Fig. 2B), slower propeller planes (88 % in NYC, 66 % in A2O) and helicopters (73 % in NYC) are heard far more often than fast jets (33 % in NYC), matching the negative speed coefficient.

![](figures/fig2_nyc_vs_a2o_choice.png){width=96%}

*Figure 2. (A) Fitted logistic hearing curves and binned observed rates: quiet rural A2O sensors hear aircraft much farther away than noisy urban NYC. (B) Hearing rates separated by aircraft type (propeller, helicopter, jet).*

# 5. Verdict and conclusiveness

**Why per-pass likelihoods failed.** Our first attempt at a verdict modeled each passing aircraft separately and multiplied their likelihood ratios (a Naive Bayes rule). On real recordings this failed: aircraft in the same clip share background noise, weather, and flight corridors, so their scores are strongly correlated. Multiplying correlated evidence double-counted the same signal and gave very high probability to wrong times or places.

**Using the whole-clip score instead.** To avoid assuming independence across passes, we sum all passes in a clip into a single overall match score $S$ and apply the decision rule directly to $S$. We compare $S$ at the claimed time against $S$ at 24 wrong (shifted) times in the same recording, and support the claim only if the claimed time beats all 24 controls. This caps false confirmations at $1/25 = 4\,\% \le 5\,\%$.

**Results.** On our evaluation hours, the whole-clip rule supported all 11 tested hours across both noisy urban and quiet rural environments, with a clear margin over the strongest wrong-time control in every case (Table 3).

| Site | Hours tested | Passes / hour | Supported (4 % FPR cap) | True score $S$ | Worst control score |
|:--|:--:|:--:|:--:|:--:|:--:|
| NYC urban (railcam) | 3 | 48 to 57 | 3 / 3 | 169.8 to 195.9 | 32.4 to 44.6 |
| A2O Townsville (rural) | 6 | 4 to 11 | 6 / 6 | 43.9 to 90.9 | 10.3 to 53.5 |
| A2O Aroona (quiet rural) | 2 | 2 | 2 / 2 | 34.9 to 36.0 | 8.7 to 10.2 |

*Table 3. Whole-clip verification results across 1-hour recordings (false confirmation capped at 1/25 = 4 %).*

**Addressing conclusiveness.** Combining Section 3 (how many aircraft pass near the claimed place) and Section 4 (the probability each pass is heard given distance, speed, and noise level) tells the reviewer before testing whether a clip is expected to contain enough audible passes. In a quiet region where a short clip expects less than one audible aircraft, failing to clear the 5 % threshold means inconclusive (escalate) rather than contradicted. Setting the exact cut-off between *contradict* and *escalate* remains work in progress.

# 6. Next steps: searching large areas

Everything above checks a *claimed* place and time. Next, we want to see if we can find where a clip was recorded over a large area when only the approximate time is known.

To test this idea, our team recorded a 20-minute outdoor street clip in Manhattan. Only one aircraft passed close enough to be heard during those 20 minutes, which is very little data, yet it already rules out almost the entire city. Scanning our normalized whole-clip score across a 20 km × 8.5 km Manhattan grid (known clock) narrows the true location to 122 m, and a local blind-clock scan locks onto the exact spot (0 m) with a sharp 14.8σ spike at `dt = 0 s` (Fig. 3). Because that single plane flew almost in a straight line above the Hudson River, the spatial score is nearly symmetric on both sides of its path (leaving a small mirror lobe on the New Jersey side in Fig. 4); a second plane on a different heading would remove that symmetry.

![](figures/fig3_manhattan_merged.png){width=98%}

*Figure 3. Unseen 20-minute Manhattan street recording: whole-city scan with known clock (left, 122 m error), local blind-clock lock (top right, 0 m error), and the sharp 14.8σ time-lock spike (bottom right).*

Brute-forcing a fine grid across a large state or country is too slow. To scale this up, we plan to combine two steps:

1. **Coarse-to-fine search using flyby tails.** Each passing aircraft has a short closest-approach core (sensitive to exact microphone position) and longer approach and departure tails (which depend mostly on the aircraft's speed). On our Manhattan recording, using only the outer tails (15 to 60 s from closest approach) with a ±5 s time tolerance expands the ≥ 50 % high-score zone by 10.4× (from 0.25 km² to 2.63 km², Fig. 4). This flattens the map so a coarse grid will not miss the right area, and we can then zoom in with the tighter ±12.5 s core to find the exact block.
2. **Multi-Armed Bandit search on the coarse grid.** Even on a coarse grid, scoring every passing aircraft at every grid cell wastes effort on empty areas. We can frame coarse search as a **Multi-Armed Bandit** problem: each grid cell is an arm with an unknown average match score, and testing one aircraft at that cell is one noisy pull. A bandit strategy can focus on promising cells and drop empty areas early, saving time before zooming in.

![](figures/fig4_window_widening.png){width=98%}

*Figure 4. Fine core (±12.5 s, 0.25 km²) vs coarse flyby tails (15 to 60 s + ±5 s tolerance, 2.63 km²) on the Manhattan recording: left and center show the normalized score heatmaps, and right overlays both ≥ 50 % contours directly on Manhattan (10.4× wider target zone for coarse / bandit search).*
