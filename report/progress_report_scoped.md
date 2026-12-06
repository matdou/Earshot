# Is this clip really from here and now? Verifying recordings from the aircraft heard in them

**Progress report, ORCS E4200 Data-Driven Decision Modeling (Fall 2026)**<br>
Mathis Doutre, Jules Charrier, Pauline Arrighi. December 5, 2026

## 1. The decision problem

A newsroom receives a video with a claim: *recorded at this place, starting at this time*. Aircraft broadcast their
position every second (ADS-B), and these tracks are archived publicly. So for any claimed place and time, the archive
tells us which aircraft *should* be audible in the clip and when. If the clip really comes from there, some of those
aircraft should be heard at the predicted moments.

The verification team has two decisions to make:

1. **Verdict.** *Support* the claim, *contradict* it, or *escalate* it to a human analyst. A false confirmation costs the
   most, so we cap it at 5 %.
2. **Is the clip conclusive?** Before (or instead of) a verdict: does this clip contain enough aircraft to decide? If not,
   "not supported" means "too short", not "false", and the clip should be escalated.

We model three quantities with the course's tools, then combine them into these decisions:

| Question | Course model | Section |
|:--|:--|:--|
| How many aircraft pass close to a place in 30 min? | Poisson vs NBD regression (quantity) | 3.1 |
| How long until the first close aircraft? | Exponential, Weibull, Weibull-gamma (timing) | 3.2 |
| Is a passing aircraft heard in the recording? | Logistic regression (choice) | 3.3 |
| Support the claim? Is the clip long enough? | Hypothesis test + predicted power | 4 |

## 2. Data

| Source | What it gives | Size |
|:--|:--|:--|
| ADS-B archive (adsb.lol, public) | every aircraft's position every few seconds | 3 days over the US |
| Counts of close flybys | propeller aircraft within 2.5 km of a place, per 30-min window, 08:00 to 18:00 | 200 places x 60 windows = 12,000 counts |
| NYC railcam (public YouTube live streams) | real outdoor audio from a camera whose building we identified | 20 streams, 183 hours, 5,682 aircraft passes within 5 km |

The NYC railcam is our main real dataset because the true place and time are known, so every claim can be checked.
For each aircraft pass, the project's audio detector returns a score *z*: how strongly the aircraft's predicted Doppler
tone (a falling pitch as it flies by) stands out in the spectrogram. We compute *z* at the true clock and also at 24
**wrong clocks** (the same clip shifted by 150 to 900 s), where no aircraft can truly be heard. In this report the
detector is a measurement tool: we model its output, not its internals.

## 3. Models

### 3.1 Quantity: how many close flybys in 30 minutes? (Poisson vs NBD)

The mean is 1.12 flybys per window but the variance is 2.38: the counts are **overdispersed**, so a Poisson model
(variance = mean) cannot fit.

| Model | Parameters | Log-likelihood | AIC | BIC |
|:--|--:|--:|--:|--:|
| Poisson | 1 | -19,115.6 | 38,233 | 38,241 |
| NBD (Poisson with gamma-distributed rate) | 2 | -17,547.0 | 35,098 | 35,113 |
| Poisson regression (hour, region, day) | 15 | -18,734.9 | 37,500 | 37,611 |
| **NBD regression (hour, region, day)** | 16 | **-17,345.6** | **34,723** | **34,842** |

- Likelihood-ratio test Poisson vs NBD: LR = 3,137, p < 10<sup>-300</sup>. The NBD (r = 1.15, alpha = 1.03) is far better.
- Adding covariates to the Poisson helps much less than adding heterogeneity: most of the variation is between
  places and windows, not explained by hour or region.
- Traffic peaks at 10:00 (x1.23 compared with 08:00) and drops to x0.65 by 17:00.
- Decision number: in a random 30-min window, P(at least one close flyby) = 0.54 and P(at least three) = 0.14.

![](../course/figures/counts.png){width=55%}

*Figure 1. Close propeller flybys per 30-min window: observed counts, Poisson and NBD fits (log scale).*

### 3.2 Timing: how long until the first close flyby? (Weibull, Weibull-gamma)

For each of the 600 place-days we record the wait from 08:00 to the first close flyby. We only know the 30-min window
it falls in (interval censoring), and 6 place-days have no flyby before 18:00 (right censoring).

| Model | Log-likelihood | AIC | Minutes for a 50 % / 80 % chance |
|:--|--:|--:|--:|
| Exponential (lambda = 0.97 / h) | -1,029.3 | 2,060.6 | 43 / 100 |
| Weibull (c = 0.68) | -977.7 | 1,959.4 | 27 / 93 |
| **Exponential-gamma (r = 2.18, alpha = 1.29)** | **-970.2** | **1,944.5** | **29 / 84** |
| Weibull-gamma (c = 1.10) | -970.0 | 1,946.0 | 29 / 83 |

- The exponential is rejected (LR = 103 against the Weibull, p < 10<sup>-23</sup>). The Weibull shape c < 1 looks like a
  falling hazard ("the longer you wait, the less likely a flyby").
- But the exponential-gamma fits better, and adding the Weibull shape to it gains nothing (LR = 0.46, p = 0.50).
  So the falling hazard comes from **heterogeneity between places** (busy places deliver fast, quiet places rarely),
  not from duration dependence. This matches the NBD result in 3.1.
- Decision number: at a random place, record about 30 min for an even chance of one close flyby, and about 85 min
  for an 80 % chance.

![](../course/figures/timing.png){width=55%}

*Figure 2. Share of place-days still waiting for a first close flyby: observed (at window ends) and fitted models.*

### 3.3 Choice: is a passing aircraft heard? (logistic regression)

Outcome: *heard* = 1 if the pass's score *z* is above its class's threshold. The threshold is the 95th percentile of *z*
at the wrong clocks, so an aircraft is "heard" by chance 5 % of the time. NYC, 5,682 passes: 4,341 jets (19.5 % heard),
414 propeller planes (37.2 %), 927 helicopters (48.1 %). Standard errors are clustered by stream.

| Model | Parameters | Log-likelihood | AIC | BIC |
|:--|--:|--:|--:|--:|
| M0: aircraft class only | 3 | -3,057.7 | 6,121.3 | 6,141.3 |
| **M1: class + log distance (one slope per class)** | 6 | **-2,909.2** | 5,830.4 | **5,870.2** |
| M2: M1 + altitude | 7 | -2,906.5 | 5,827.1 | 5,873.6 |

- Distance matters a lot (M0 vs M1: LR = 297, 3 df, p < 10<sup>-60</sup>). The slopes on log distance are -1.1 (jets),
  -1.8 (propellers) and -1.3 (helicopters): doubling the distance divides the odds of hearing a propeller by about 3.4.
- Altitude adds little (LR = 5.3, p = 0.02, but not significant with clustered errors: 0.24 +/- 0.13), and BIC prefers
  M1. We use **M1**.
- Predicted P(heard): at 1 km, 0.32 for a jet, 0.62 for a propeller and 0.60 for a helicopter; at 2 km, 0.16, 0.31, 0.38.
- Jets very close to the camera (< 1 km) are heard less than the model predicts (Figure 3), probably because they are
  climbing out or landing and masked by other noise. Left for the final report.

![](../course/figures/detection.png){width=55%}

*Figure 3. Share of passes heard by distance (95 % intervals) and the fitted logit (M2 at median altitude, 1,154 m).*

## 4. Decisions

### 4.1 Decision 1: supporting a claim (a test with a 5 % cap on false support)

Statistic: the number of aircraft heard in the clip. The claim is **supported** if the claimed clock hears strictly
more aircraft than every one of the 24 wrong clocks, so p = 1/25 = 0.04. If the claim were false, the claimed clock
would just be one more wrong clock, and it would beat the 24 others at most 1 time in 25 (4 % < 5 %).

### 4.2 Decision 2: is this clip conclusive? (predicted power)

Before running the test, the ADS-B archive alone tells us which aircraft are in the clip. For each one, the logit M1
gives q_i = P(heard | claim true). Then:

- the number heard at the true clock, T, is a sum of independent Bernoulli(q_i) (Poisson-binomial);
- the number heard at a wrong clock, W, is approximately Binomial(n, 0.05);
- **power = P(supported | claim true) = sum over k of P(T = k) x P(W < k)^24.**

To avoid testing on the training data, each stream's q_i come from a logit fitted on the 19 other streams. We cut every
NYC hour into clips of 5 to 60 minutes and compare the predicted power with what actually happened (true claims only):

| Clip length | Clips | Median aircraft | Supported | Mean predicted power | Brier: power / length only | Supported when power >= 0.8 | Supported when power < 0.2 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 5 min | 2,196 | 3 | 18.6 % | 13.5 % | 0.132 / 0.152 | none | 11.4 % (1,700 clips) |
| 10 min | 1,098 | 5 | 29.4 % | 25.4 % | 0.171 / 0.208 | none | 10.2 % (490) |
| 20 min | 549 | 11 | 45.2 % | 44.2 % | 0.183 / 0.248 | 85.3 % (34) | 8.4 % (95) |
| 30 min | 366 | 16 | 57.4 % | 58.0 % | 0.166 / 0.245 | 91.5 % (82) | 3.1 % (32) |
| 60 min | 183 | 32 | 73.2 % | 80.2 % | 0.141 / 0.196 | 87.6 % (121) | 0.0 % (5) |

- **The power prediction is well calibrated** (Figure 4, right): clips predicted at 0.86 are supported 85 % of the time,
  clips predicted at 0.49 are supported 53 % of the time. It slightly underestimates in the 0.1 to 0.4 range.
- **It beats the "clip length only" rule** (one success rate per length) at every length (lower Brier score).
- It tells the two kinds of "not supported" apart. When power is high (>= 0.8), a true claim fails only 9 to 15 % of
  the time, so failing the test is real evidence against the claim (**contradict**). When power is low (< 0.2), a true
  claim fails about 90 % of the time, so failing the test says almost nothing (**escalate: too short**).
- A typical 5- to 10-minute clip in New York is not conclusive; a 30-minute clip usually is.

![](../course/figures/decision.png){width=95%}

*Figure 4. Left: share of true claims supported by clip length, observed and predicted. Right: calibration of the
predicted power over all clip lengths (95 % intervals).*

### 4.3 What the test cannot do yet: wrong places close by

The 5 % cap holds for a wrong *time*. A wrong *place* close to the truth is a harder case: the same aircraft are often
heard from 1 km away. In a check on 58 NYC hours, run with the project's full scoring pipeline (a slightly different
statistic), the true place was supported in 98 % of hours, a point 3 km away in 8.6 % and a point 1 km away in 33 %.
**So the method verifies the time well, and the place only to within a few kilometres.** This defines the scope of the
claims we can check.

## 5. Changes since the proposal and scope

- **Focused.** The final report rests on the four models above and on NYC as the real test set. Work that was explored
  but is outside the course's scope will at most appear in an appendix: blind search for an unknown place, other audio
  datasets (Eclipse Soundscapes, Australian Acoustic Observatory, simulated recordings), and detector engineering.
- **Decision 2 changed meaning.** It was a general "how long to record"; it is now a per-clip prediction of power, built
  from the logit and validated on held-out streams.
- **Expectations that did not hold.** Gaps between flybys are not exponential (heterogeneity between places); and a few
  minutes of real audio are not enough (real aircraft are much fainter than simulated ones).

## 6. Plan to the final report

1. **Cost-based verdict.** Replace the fixed rule with costs for a false support, a false contradiction and an
   escalation; pick the power threshold that minimises expected cost (posterior probability that the claim is true
   given "not supported"), and show the trade-off curve.
2. **Power before recording.** Combine the NBD count model and the timing model with the logit to answer "how many
   minutes does this place and hour need?".
3. **Heterogeneity in detection.** Some days are much better than others (Jules: a random day effect, odds of detection
   x0.35 to x2.8 between the 10th and 90th percentile days); add it to the power prediction and update it from the
   first minutes of a clip (posterior analysis).
4. **Robustness.** Check the independence assumption between wrong clocks, the close-jet misfit, and the wrong-place
   limit; if time allows, a second camera with a verified position.

## 7. Reproducibility and use of AI tools

Every number and figure in this report comes from four short scripts in `course/` (`01_counts.py` to `04_decision.py`),
which read data tables committed in the repository (`results/exposure/dispersion_counts.csv`,
`results/detect_v2/passes_v2.1.parquet`) and run in a few seconds. The detection scores *z* come from the project's
detector (`earshot/`). Audio and raw ADS-B data are not redistributed.

**AI tools.** As required by the course policy, we disclose that we used an AI coding assistant (Claude, by Anthropic).
Much of the project's original codebase (the detector and evaluation pipeline in `earshot/` and `scripts/`) was written
with its help. The simplified analysis scripts in `course/` and a first draft of this report were also produced with
its help, then checked and edited by the team.
<!-- TEAM: before submitting, check that this paragraph is accurate and complete for each of you (prompts used, which
parts, how you adapted the output), as the course policy requires. -->
