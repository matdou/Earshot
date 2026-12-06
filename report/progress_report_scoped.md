# Is this clip really from here and now? Verifying recordings from the aircraft heard in them

**Progress report, ORCS E4200 Data-Driven Decision Modeling (Fall 2026)**<br>
Mathis Doutre, Jules Charrier, Pauline Arrighi. December 5, 2026

## 1. The decision problem

A newsroom receives a video with a claim: *recorded at this place, starting at this time*. Aircraft broadcast their
position every second (ADS-B), and these tracks are archived publicly. So for any claimed place and time, the archive
tells us which aircraft *should* be audible in the clip and when. If the clip is genuine, some of them should be heard
at the predicted moments. The verification team has two decisions to make:

1. **Verdict:** *support* the claim, *contradict* it, or *escalate* it to a human analyst. A false confirmation costs
   the most, so we cap it at 5 %.
2. **Is the clip conclusive?** Does it contain enough aircraft to decide? If not, "not supported" means "too short",
   not "false", and the clip should be escalated.

We model three quantities with the course's tools (**quantity**: how many aircraft pass close to a place, Poisson vs
NBD; **timing**: how long until the first one, Weibull and Weibull-gamma; **choice**: is a passing aircraft heard,
logit), then combine them into the two decisions (a hypothesis test, and whether the clip is long enough to be conclusive).

## 2. Data

| Source | What it gives | Size |
|:--|:--|:--|
| Counts of close flybys, from the public ADS-B archive (adsb.lol) | propeller aircraft within 2.5 km of a place, per 30-min window, 08:00 to 18:00, 3 days | 200 US places x 60 windows = 12,000 counts |
| NYC railcam (public YouTube live streams) | real outdoor audio from a camera whose building we identified, so the true place and time are known | 20 streams, 183 h, 5,682 aircraft passes within 5 km |

For each aircraft pass, the project's audio detector returns a score *z*: how strongly the aircraft's predicted Doppler
tone (a falling pitch as it flies by) stands out in the spectrogram. We compute *z* at the true clock and at 24
**wrong clocks** (the clip shifted by 150 to 900 s), where no aircraft can truly be heard. Here the detector is a
measurement tool: we model its output, not its internals.

## 3. Models

### 3.1 Quantity: how many close flybys in 30 minutes? (Poisson vs NBD)

The mean is 1.12 flybys per window but the variance is 2.38: the counts are **overdispersed**.

| Model | Parameters | Log-likelihood | AIC | BIC |
|:--|--:|--:|--:|--:|
| Poisson | 1 | -19,115.6 | 38,233 | 38,241 |
| NBD (Poisson with gamma-distributed rate; r = 1.15, alpha = 1.03) | 2 | -17,547.0 | 35,098 | 35,113 |
| Poisson regression (hour, region, day) | 15 | -18,734.9 | 37,500 | 37,611 |
| **NBD regression (hour, region, day)** | 16 | **-17,345.6** | **34,723** | **34,842** |

The NBD beats the Poisson by far (LR = 3,137, p < 10<sup>-300</sup>), and covariates help much less than
heterogeneity: most of the variation is between places and windows. Traffic peaks at 10:00 (x1.23 vs 08:00) and drops
to x0.65 by 17:00. In a random 30-min window, P(at least one close flyby) = 0.54 and P(at least three) = 0.14 (Fig. 1).

### 3.2 Timing: how long until the first close flyby? (Weibull, Weibull-gamma)

For each of the 600 place-days, the wait from 08:00 to the first close flyby. We only know its 30-min window
(interval censoring); 6 place-days have none before 18:00 (right censoring).

| Model | Log-likelihood | AIC | Minutes for a 50 % / 80 % chance |
|:--|--:|--:|--:|
| Exponential (lambda = 0.97 / h) | -1,029.3 | 2,060.6 | 43 / 100 |
| Weibull (c = 0.68) | -977.7 | 1,959.4 | 27 / 93 |
| **Exponential-gamma (r = 2.18, alpha = 1.29)** | **-970.2** | **1,944.5** | **29 / 84** |
| Weibull-gamma (c = 1.10) | -970.0 | 1,946.0 | 29 / 83 |

The exponential is rejected (LR = 103 against the Weibull, p < 10<sup>-23</sup>), and the Weibull shape c < 1 suggests
a falling hazard. But the exponential-gamma fits better, and adding the Weibull shape to it gains nothing (LR = 0.46,
p = 0.50): the falling hazard comes from **heterogeneity between places** (busy places deliver fast, quiet ones
rarely), not from duration dependence, consistent with 3.1. At a random place, about 30 min of recording gives an even
chance of one close flyby, and about 85 min an 80 % chance (Fig. 2).

![](../course/figures/counts.png){width=46%} ![](../course/figures/timing.png){width=46%}

*Figure 1 (left): flybys per 30-min window, observed vs Poisson and NBD fits (log scale). Figure 2 (right): share of
place-days still waiting for a first close flyby, observed (at window ends) and fitted.*

### 3.3 Choice: is a passing aircraft heard? (logistic regression)

Outcome: *heard* = 1 if *z* is above its class's threshold, the 95th percentile of *z* at the wrong clocks (so 5 % of
passes are "heard" by chance). NYC: 4,341 jets (19.5 % heard), 414 propeller planes (37.2 %), 927 helicopters (48.1 %).
Standard errors clustered by stream.

| Model | Parameters | Log-likelihood | AIC | BIC |
|:--|--:|--:|--:|--:|
| M0: aircraft class only | 3 | -3,057.7 | 6,121.3 | 6,141.3 |
| **M1: class + log distance (one slope per class)** | 6 | **-2,909.2** | 5,830.4 | **5,870.2** |
| M2: M1 + altitude | 7 | -2,906.5 | 5,827.1 | 5,873.6 |

Distance matters a lot (M0 vs M1: LR = 297, 3 df, p < 10<sup>-60</sup>). The log-distance slopes are -1.1 (jets),
-1.8 (propellers) and -1.3 (helicopters): doubling the distance divides the odds of hearing a propeller by about 3.4.
Altitude adds little (LR = 5.3, p = 0.02, but 0.24 +/- 0.13 with clustered errors) and BIC prefers **M1**, which we use.
Predicted P(heard) at 1 km: 0.32 (jet), 0.62 (propeller), 0.60 (helicopter); at 2 km: 0.16, 0.31, 0.38.

![](../course/figures/detection.png){width=50%}

*Figure 3. Share of passes heard by distance (95 % intervals) and the fitted logit.*

## 4. Decisions

**Decision 1: the test.** Statistic: the number of aircraft heard in the clip. The claim is **supported** if the
claimed clock hears strictly more aircraft than every one of the 24 wrong clocks (p = 1/25 = 0.04). If the claim were
false, the claimed clock would be one more wrong clock and would beat the 24 others at most 1 time in 25 (4 % < 5 %).

**Decision 2: is the clip conclusive?** We cut every NYC hour into clips of 5 to 60 minutes and applied the test
to the true claims:

| Clip length | Clips | Median aircraft in the clip | True claims supported |
|:--|--:|--:|--:|
| 5 min | 2,196 | 3 | 18.6 % |
| 10 min | 1,098 | 5 | 29.4 % |
| 20 min | 549 | 11 | 45.2 % |
| 30 min | 366 | 16 | 57.4 % |
| 60 min | 183 | 32 | 73.2 % |

A typical 5 to 10-minute clip is not conclusive: a true claim fails most of the time, so "not supported" there means
"too short" (**escalate**), not "false". Support grows steadily with the number of aircraft in the clip (Fig. 4). Our
next step is to use the logit of 3.3 to predict, from the ADS-B archive alone and before running the test, whether a
given clip will be conclusive.

![](../course/figures/support_by_length.png){width=55%}

*Figure 4. True claims supported by clip length (NYC).*

## 5. Scope changes and plan to the final report

**Scope.** The final report rests on these four models with NYC as the real test set. Explored work outside the
course's scope (blind search for an unknown place, other audio datasets, detector engineering) moves to an appendix.
Decision 2 changed from a general "how long to record" into "is this clip conclusive?". Two expectations did not hold:
gaps between flybys are not exponential, and a few minutes of real audio are not enough.

**Next steps.** (1) **Cost-based verdict:** costs for false support, false contradiction and escalation; choose the thresholds
that minimise expected cost, using the posterior probability that the claim is true given "not supported";
trade-off curve. (2) **Power before recording:** combine the NBD and timing models with the logit to answer "how many
minutes does this place and hour need?". (3) **Heterogeneity in detection:** model the day-to-day variation in how well aircraft are
heard. (4) **Robustness:** independence of the wrong clocks, and if time allows a second camera with a
verified position. (5) **Wrong places:** test claims placed 1 to 3 km from the true place.

## 6. Reproducibility and use of AI tools

Every number and figure comes from four short scripts in `course/` (`01_counts.py` to `04_decision.py`), which read
tables committed in the repository and run in seconds; the scores *z* come from the project's detector (`earshot/`).
**AI tools:** as required by the course policy, we disclose that we used an AI coding assistant (Claude, by Anthropic).
Much of the original codebase (`earshot/`, `scripts/`) was written with its help; the scripts in `course/` and a first
draft of this report were also produced with its help, then checked and edited by the team.
<!-- TEAM: before submitting, check that this paragraph is accurate and complete for each of you (prompts used, which
parts, how you adapted the output), as the course policy requires. -->
