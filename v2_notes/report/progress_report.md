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

To tackle these two decisions with the tools of ORCS E4200, we break the problem into three modeling questions: **quantity** (how many aircraft pass near a place — Poisson vs NBD), **timing** (how long until 1, 2, or 3 planes pass — Exponential vs Weibull vs Exponential-Gamma / Weibull-Gamma), and **choice** (given that a plane passes, is it actually heard — logistic regression). Because this is a progress report, our goal is to build this logic step by step, show what worked and what did not, and lay out our next direction.

# 2. Data and scope

We work with three complementary datasets: a national US flight-track sample to model traffic counts and waiting times, noisy urban audio to study hearing in a city, and quiet rural recordings for out-of-domain validation.

| Source | What it gives | Size |
|:--|:--|:--|
| Public US ADS-B archive (adsb.lol, 2025-07-15) | Low-altitude aircraft passes (< 5 km slant) across 200 populated US locations over a 10-hour daytime window | 200 places × 20 half-hour windows = 4,000 windows |
| NYC urban audio (YouTube railcam + street clip) | Noisy city outdoor audio at known locations and times; dense air traffic (~54 passes/hour within 5 km) | 3 full hours (162 passes < 5 km) + 20-min unseen Manhattan clip |
| Australian Acoustic Observatory (A2O) | Quiet rural field sensors (Townsville & Aroona); much lower background noise and far fewer planes (~6 passes/hour), so aircraft are heard more clearly and from farther away | 5 sensors, 8 hours (50 passes < 5 km) |

*Table 1. The three datasets used in this progress report.*

To connect flight tracks to audio, an acoustic detector compares each passing aircraft's predicted pitch drop (the Doppler effect) against the recording and produces a single **match score**. We separate the three aircraft types cleanly (**propeller**, **rotorcraft**, and **jet**, dropping unlabeled tracks so aircraft types are never mixed). Because field recorders in A2O can have small clock drift relative to GPS time, we first lock each sensor's time offset before running the statistical validation below.

**Scope note.** Most of our biggest hiccups so far were on the computer-science side — execution speed, making the pipeline fast enough to score thousands of tracks, and tuning signal-processing resolution. Because those engineering details fall outside the scope of ORCS E4200, we leave them out here and focus squarely on the data and decision modeling — especially now that our early statistical tests showed how strongly passing aircraft correlate within the same clip.

# 3. Quantity and timing: How many planes pass, and how long must we wait?

Before even listening to a clip, a reviewer needs to know how often aircraft pass near a typical location. We extracted all low-altitude passes within 5 km (matching our 5 km hearing radius in Section 4) across 200 populated US locations over a 10-hour daytime window (`2025-07-15`, 4,000 half-hour windows) and fit our count and waiting-time models directly by maximum likelihood.

**Quantity (Poisson vs NBD).** Across the 4,000 half-hour windows, the average is **2.27 close passes per 30 minutes**, yet **45.2 % of windows are still empty**. A homogeneous **Poisson** model ($\lambda = 2.27$, $\text{LL} = -13{,}153.5$, $\text{AIC} = 26{,}308.9$) fails dramatically: it predicts far too few empty windows and practically no windows with 10+ passes. Mixing the Poisson rate with a Gamma distribution to capture **unobserved heterogeneity across places** — the **Negative Binomial (NBD)** ($r = 0.407$, $\alpha = 0.180$, $\text{LL} = -7{,}655.1$, $\text{AIC} = 15{,}314.3$) — improves AIC by **10,995 points** with just one extra parameter and matches both the zero spike and the heavy right tail (Fig. 1A).

**Timing (waiting for the 1st, 2nd, and 3rd pass).** We next model how long a recording must last before 1, 2, or 3 aircraft pass within 5 km, accounting for right-censoring when the 10-hour window ends before $k$ planes arrive.

| Target | Censored | Exponential AIC | Weibull AIC ($c$) | Exp-Gamma AIC | Median wait (Exp-Gamma) |
|:--|:--:|:--:|:--:|:--:|:--:|
| 1st pass | 11 / 200 | 605.2 | **462.8** ($c = 0.54$) | 500.1 | **34 min** (80 %: 144 min) |
| 2nd pass | 22 / 200 | 981.9 | 700.3 ($c = 0.68$) | **688.2** | **63 min** (80 %: 294 min) |
| 3rd pass | 31 / 200 | 1,180.7 | 779.5 ($c = 0.75$) | **758.1** | **97 min** (80 %: 437 min) |

*Table 2. Right-censored waiting-time models across 200 US places (10-hour daytime window, < 5 km slant; Weibull-Gamma for 1st pass gives AIC = 464.4, $c = 0.57$).*

Two clear lessons emerge when comparing the models against the observed Kaplan–Meier staircases (Fig. 1B):

- **Homogeneous models miss both ends.** Constant-rate Exponential models lose by 105–423 AIC points on every target: they are too slow at the start (missing busy cities that see a plane in minutes) and drop too fast in the tail (missing quieter towns).
- **Unobserved heterogeneity explains the falling hazard.** For the 1st pass, Weibull ($c = 0.54 < 1$) captures the steep initial drop, and adding a Gamma mixture on top (Weibull-Gamma, AIC = 464.4) adds nothing. For the 2nd and 3rd passes, pure **Exponential-Gamma** (constant hazard at each place, Gamma-distributed across places) beats Weibull by **12–21 AIC points** and hugs the observed staircase closely — confirming a classic **selection effect** (busy places see planes fast; quiet places keep waiting).

![](figures/fig1_counts_timing.png){width=96%}

*Figure 1. (A) Observed 30-minute close-pass counts across 200 US places vs Poisson and NBD. (B) Observed empirical survival stairs (Kaplan–Meier) vs fitted Exponential and Exponential-Gamma curves for waiting until the 1st and 3rd pass (2nd pass in Table 2).*

# 4. Choice: Given that an aircraft passes, is it actually heard?

Passing within 5 km does not mean an aircraft is audible. For every pass in our NYC urban hours ($n = 162$) and our quiet rural A2O validation hours ($n = 50$), we compare its match score at the true time against 24 shifted (wrong) times in the same recording, labeling a pass **heard** when it beats the 95th percentile of its 24 wrong-time controls by at least 2 standard deviations.

We fit a simple **logistic regression** capturing **observed heterogeneity** (slant distance $d$, ground speed $v$, and whether the sensor is in a quiet rural A2O site):
$$\text{logit}\, P(\text{heard}) = \beta_0 + \beta_d \log\frac{d}{1\text{ km}} + \beta_v \frac{v}{100\text{ m/s}} + \beta_{\text{quiet}}\,\mathbf{1}_{\text{A2O}}.$$

| Covariate | Estimate ($\beta$) | Std. Error | Odds Ratio | 95 % CI for $\beta$ | Interpretation |
|:--|:--:|:--:|:--:|:--:|:--|
| Intercept ($\beta_0$) | +1.49 | 0.50 | 4.42 | [+0.51, +2.46] | Baseline log-odds at 1 km (NYC) |
| $\log(\text{distance / 1 km})$ | −1.00 | 0.41 | 0.37 | [−1.80, −0.20] | Farther passes are much harder to hear |
| Speed (per 100 m/s) | −1.19 | 0.46 | 0.30 | [−2.09, −0.28] | Fast planes (jets) cross too briefly |
| Quiet rural site (A2O) | +0.78 | 0.53 | 2.18 | [−0.26, +1.82] | Quiet sites more than double hearing odds |

*Table 3. Pooled logistic regression of $P(\text{heard})$ across NYC urban ($n=162$) and A2O rural ($n=50$) passes within 5 km.*

The A2O validation confirms our core expectation (Fig. 2):

- **Quiet rural sites hear aircraft much farther away.** In noisy NYC, the hearing rate drops from **54 %** (< 2 km) to **15 %** (2–3.5 km) and hits **0 %** (0/17) at 3.5–5 km. In quiet rural A2O — despite having ~9× fewer planes per hour — we still hear **58 %** (14/24) of aircraft at **3.5–5 km**!
- **Aircraft types differ clearly when separated.** Slower propeller aircraft (88 % in NYC, 66 % in A2O) and rotorcraft (73 % in NYC) are much easier to hear than fast jets (33 % in NYC), consistent with the strong negative speed coefficient.

![](figures/fig2_nyc_vs_a2o_choice.png){width=96%}

*Figure 2. (A) Fitted logistic hearing curves and binned observed rates: quiet rural A2O sensors hear aircraft much farther away than noisy urban NYC. (B) Hearing rates cleanly separated by aircraft type (propeller, rotorcraft, jet).*

# 5. Turning match scores into decisions (and what did not work)

**Why per-pass likelihoods failed.** Our first attempt at a verdict modeled each passing aircraft separately and multiplied their likelihood ratios (a Naive Bayes rule). On real recordings this broke down: aircraft in the same clip share background noise, weather, and flight corridors, so their scores are **strongly correlated**. Multiplying correlated evidence double-counted the same signal and assigned very high probability to completely wrong times or places.

**Conditioning on the whole-clip score instead.** Rather than conditioning on individual planes, we aggregate all passes in a clip into a **single overall match score $S$** and evaluate the decision rule directly on $S$. Removing the per-pass independence assumption fixes the overconfidence: we compare $S$ at the claimed time against $S$ at 24 wrong (shifted) times in the same recording, and **support** the claim only if the claimed time beats all 24 controls — capping false confirmations at $1/25 = 4\,\% \le 5\,\%$. On our evaluation hours, this whole-clip rule supported **3/3 NYC hours** and **8/8 A2O hours**, including quiet rural hours at Aroona Station with only **2 passing aircraft** in an entire hour.

**Addressing conclusiveness.** Combining Section 3 (how many aircraft pass near the claimed place) and Section 4 (the probability each pass is heard given distance, speed, and noise level) tells the reviewer before testing whether a clip is expected to contain enough audible passes. In a quiet region where a short clip expects less than one audible aircraft, failing to clear the 5 % threshold means **inconclusive (escalate)** rather than **contradicted**. Setting the exact cut-off between *contradict* and *escalate* remains work in progress.

# 6. Next steps: Scaling location search with coarse-to-fine and bandits

Everything above checks a *claimed* place and time. A natural next question is: if we know the approximate time of a clip, can we **find where it was recorded** over a large area? As a proof of concept on an unseen 20-minute Manhattan street recording, scanning a normalized whole-clip score across a 20 km × 8.5 km Manhattan grid (known clock) narrows the true location to **122 m**, while a local blind-clock scan locks onto the exact spot (**0 m**) with a sharp 14.9σ spike at `dt = 0 s` (Fig. 3).

![](figures/fig3_manhattan_merged.png){width=98%}

*Figure 3. Unseen 20-minute Manhattan street recording: whole-city scan with known clock (left, 122 m error), local blind-clock lock (center, 0 m error), and the sharp 14.9σ time-lock spike (right).*

Brute-forcing a fine grid across a large state or country, however, is far too slow. Our next idea — not yet implemented — combines two pieces:

1. **Flattening the spatial map using flyby tails.** Each passing aircraft has a short closest-approach core (highly sensitive to exact microphone position) and longer approach/departure **tails** (which depend mostly on the aircraft's speed, not exact position). On our Manhattan recording, replacing the sharp core (`±12.5 s`) with the **flyby tails (`15–60 s` away from CPA) plus a `±5 s` coarse time tolerance** expands the ≥ 50 % high-score zone by **10.4×** (from 0.25 km² to 2.63 km², Fig. 4) — flattening the map so a **coarse grid** will not miss the true region, before **zooming in** on a **fine grid** with the sharp core to lock in the exact block.
2. **Framing coarse search as a Multi-Armed Bandit problem.** Even on a coarse grid, scoring *every* passing aircraft at *every* grid cell wastes effort on empty regions. We plan to cast coarse localization as a **Multi-Armed Bandit / Best-Arm Identification** problem: each candidate geographic cell is an *arm* with an unknown expected match score, and evaluating one passing aircraft at that cell is one noisy *pull*. Adaptive bandit allocation (such as UCB or Successive Elimination) can focus evaluations on promising cells and discard dead areas early, optimizing search time before zooming in.

![](figures/fig4_window_widening.png){width=98%}

*Figure 4. Fine core (`±12.5 s`, 0.25 km²) vs coarse flyby tails (`15–60 s` + `±5 s` tolerance, 2.63 km²) on the Manhattan recording: left and center show the normalized score heatmaps, and right overlays both ≥ 50 % contours directly on Manhattan (10.4× wider target zone for coarse / bandit search).*
