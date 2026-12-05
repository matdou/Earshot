---
title: "How long must we record? From audible passes to recording time"
subtitle: "Draft section, ORCS E4200"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
---

**Setting.** All of this uses New York only: one fixed camera, so place, background noise and flight corridors stay
the same, and only the aircraft and the time change. A **pass** is one aircraft at its closest point to the
microphone, within 5 km and below 3 km altitude.

**The chain.**

1. From our recordings, learn which passes the microphone actually hears (Part 1).
2. Give every pass in the flight archive that chance, and call the result the **usable** flybys.
3. Model how many usable flybys arrive per half hour, and turn that into the recording time a reviewer needs (Part 2).

# Part 1. Which passes does the microphone hear?

**What we observe.** For each of 5,682 passes in 183 hours of NYC audio (20 streams), a **detector hit** says
whether its pitch curve stands out: its score beats the 95th percentile of all pass scores at the 25 clocks in that
hour and aircraft class. 1,326 passes (23 %) are hits.

**The model.** A logistic regression of a hit on what the flight archive tells us about the pass:
$$\text{logit}\, P(\text{hit}) = \beta_0 + \beta_{\text{heli}}\, \mathbb{1}_{\text{heli}} + \beta_{\text{jet}}\, \mathbb{1}_{\text{jet}} + \beta_d \log\frac{d}{1\text{ km}} + \beta_v \frac{v}{100\text{ m/s}}.$$

- $\beta_0$: log-odds of a hit for a propeller aircraft at 1 km, before speed.
- $\beta_{\text{heli}}, \beta_{\text{jet}}$: how a helicopter or a jet differs from a propeller aircraft at the same
  distance and speed.
- $\beta_d$: effect of distance $d$ (slant range at closest approach). Each e-fold farther (×2.7) multiplies the
  odds by $e^{\beta_d}$.
- $\beta_v$: effect of ground speed $v$. A fast aircraft crosses the microphone quickly, so its curve is short.

**Which terms matter.** Leave-one-stream-out log-likelihood (higher is better):

| Model | Held-out log-likelihood |
|:--|:--|
| constant | −3,098.0 |
| + aircraft class | −2,962.0 |
| + log distance | −2,801.5 |
| + speed | −2,800.1 |
| + height (check) | −2,795.2 |

*Table 1. Distance does most of the work; speed adds little out of sample.*

| Term | Estimate | Odds ratio | 95 % bootstrap over streams |
|:--|:--|:--|:--|
| intercept (propeller, 1 km) | 0.23 | 1.26 | −0.21 to 0.74 |
| helicopter vs. propeller | 0.24 | 1.27 | −0.15 to 0.57 |
| jet vs. propeller | −0.22 | 0.80 | −0.75 to 0.31 |
| log distance (per ×2.7) | −1.31 | 0.27 | −1.58 to −1.05 |
| speed (per 100 m/s) | −0.67 | 0.51 | −1.32 to −0.14 |

*Table 2. Hit logit on NYC passes.*

- **Distance dominates:** each ×2.7 in distance cuts the odds of a hit to about a quarter.
- **Speed matters:** a jet at 126 m/s has about half the odds of a hit of an aircraft at 26 m/s, all else equal.
- **Class barely matters once distance and speed are in:** jets are heard less mostly because they are faster and
  farther away, not because they are jets.
- Height improves the fit a little more than speed (with a positive sign, likely because it overlaps with
  distance). We keep the simpler model.

![](figures/fig_nyc_hit_logit.png){width=72%}

*Figure 1. Chance of a hit against distance, at each class's median speed (lines), with observed hit rates in
distance bins (dots).*

At 1 km, a typical propeller aircraft gives a hit 45 % of the time, a helicopter 52 % and a jet 30 %; at 4 km,
12 %, 15 % and 7 %.

# Part 2. How many usable flybys, and how long must we record?

**From passes to usable flybys.** We took every pass at the camera from the flight archive on the 20 days of the NYC
streams, 07:00 to 21:00 local time: 5,563 passes (84 % jets), about 20 per hour. Each pass $i$ gets its hit chance
$p_i$ from Part 1. Keeping each pass with chance $p_i$ (thinning) turns the stream of passes into a stream of
**usable** flybys, with rate
$$\lambda(t) = \sum_{\text{passes in } [t, t+dt]} p_i .$$
On average that is 4.4 usable flybys per hour (helicopters 48 % usable, propellers 31 %, jets 19 %).

**Counts per half hour.** Three models, each adding one idea:

| Count model | Parameters | AIC |
|:--|:--|:--|
| Poisson, one constant rate | 1 | 2,202.3 |
| Poisson, rate by local hour and weekend | 15 | 2,089.2 |
| same, × a hidden gamma rate multiplier shared within a day (negative binomial) | 16 | **2,025.6** |

*Table 3. Usable flybys per 30 minutes (20 days × 28 windows).*

- **Time of day matters:** on weekdays the usable rate rises from about 2.5 per hour at 07:00 to 7 per hour around
  16:00 (Fig. 2).
- **Weekends are quieter:** about 0.57 times the weekday rate. On weekends traffic also falls off in the evening,
  which one weekend multiplier does not capture.
- **Some days are busier than their hour and weekday suggest:** the hidden day multiplier has gamma shape 10.8,
  i.e. days differ by about ±30 % beyond the time-of-day pattern.

![](figures/fig_nyc_rate.png){width=72%}

*Figure 2. Usable flybys per hour, observed (bars, sum of $p_i$ averaged over days) and fitted by the time-varying
Poisson model (lines).*

**From counts to recording time.** If usable flybys arrive as a Poisson process, the expected number in a
recording that starts at $s$ and lasts $d$ is
$$M = \int_s^{s+d} \lambda(u)\, du,$$
and
$$P(\ge 1) = 1 - e^{-M}, \qquad P(\ge 2) = 1 - e^{-M}(1 + M).$$
With the hidden day multiplier (gamma shape $r$), the zero and one probabilities become
$P(0) = (1 + M/r)^{-r}$ and $P(1) = M (1 + M/r)^{-r-1}$.

| Weekday start | 80 % chance of ≥ 1 usable | 80 % chance of ≥ 2 usable |
|:--|:--|:--|
| 08:00 | 28 min (31 with day multiplier) | 52 min (58) |
| 12:00 | 18 min (20) | 33 min (37) |
| 17:00 | 16 min (17) | 29 min (32) |

*Table 4. Recording time a reviewer needs, by start time.*

![](figures/fig_nyc_duration.png){width=72%}

*Figure 3. Chance of at least 2 usable flybys against recording length, weekday starts at 08:00 and 17:00.*

**Does it predict held-out days?** We left out one day at a time, refitted, and compared predicted and observed
chances for clips starting at random times (observed = exact chance from the held-out day's passes):

| Clip | P(0) observed | Poisson | negative binomial | P(≥ 2) observed | Poisson | negative binomial |
|:--|:--|:--|:--|:--|:--|:--|
| 10 min | 0.51 | 0.48 | 0.49 | 0.18 | 0.19 | 0.19 |
| 30 min | 0.19 | 0.14 | 0.16 | 0.59 | 0.62 | 0.60 |
| 60 min | 0.08 | 0.03 | 0.04 | 0.83 | 0.89 | 0.86 |

*Table 5. Leave-one-day-out check, 20 days.*

- Both models are close for short clips.
- For long clips, plain Poisson is too optimistic: it misses silent stretches (3 % predicted vs. 8 % observed with
  no usable flyby in an hour). The hidden day multiplier closes part of that gap.

**Weibull benchmark.** We also fitted waits from random start times to the first usable flyby (200 waits, censored
at 21:00). A Weibull beats the exponential (shape 0.62 < 1, LR = 107): the chance of a flyby falls the longer one has
waited. This is what a hidden rate predicts: a long wait means a quiet day. The median wait is 9.5 minutes.

# What this gives a reviewer

- **Before recording:** pick the place and start time, read off the recording length for an 80 % chance of 2 usable
  flybys (about 30 minutes on a weekday afternoon in NYC, about an hour at 08:00).
- **After recording:** an hour on a weekday afternoon with no usable flyby at all is very unlikely (about 1 % under
  the negative binomial), so a silent hour is itself a warning sign about the claim.

**Limits.** "Usable" means a detector hit, which is only a proxy for "enough to verify". The day multiplier mixes
real quiet days with the 20 recording days we happen to have. All numbers come from
`scripts/nyc_usable_flybys.py`.
