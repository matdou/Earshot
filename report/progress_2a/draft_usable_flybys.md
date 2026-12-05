---
title: "How long must we record? From audible passes to recording time"
subtitle: "Draft section, ORCS E4200"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
---

**Setting.** New York only: one fixed camera, so place, background noise and flight corridors stay the same. A
**pass** is one aircraft at its closest point to the microphone, within 5 km and below 3 km altitude.

**The chain.** (1) Learn from our recordings which passes the microphone hears. (2) Give every pass in the flight
archive that chance: these are the **usable** flybys. (3) Model how many arrive, and turn that into recording time.

# Part 1. Which passes does the microphone hear?

Of 5,682 passes in 183 hours of NYC audio, 1,326 (23 %) are **detector hits**: their score beats the 95th percentile
of all pass scores at the 25 clocks in that hour and aircraft class. We fit
$$\text{logit}\, P(\text{hit}) = \beta_0 + \beta_d \log\frac{d}{1\text{ km}} + \beta_v \frac{v}{100\text{ m/s}},$$

- $\beta_0$: log-odds of a hit at 1 km, before speed.
- $\beta_d$: effect of slant distance $d$ at closest approach; each ×2.7 farther multiplies the odds by $e^{\beta_d}$.
- $\beta_v$: effect of ground speed $v$; a fast aircraft crosses quickly, so its pitch curve is short.

| Term | Estimate | Odds ratio | 95 % bootstrap over streams |
|:--|:--|:--|:--|
| intercept (1 km) | 0.68 | 1.98 | 0.32 to 1.16 |
| log distance (per ×2.7) | −1.34 | 0.26 | −1.62 to −1.06 |
| speed (per 100 m/s) | −1.20 | 0.30 | −1.62 to −0.86 |

*Table 1. Hit logit on NYC passes (20 streams).*

We also tested aircraft class. Held-out log-likelihood (leaving one stream out): −3,098 for a constant, −2,802 for
class + distance, −2,800 for distance + speed, and −2,800 for all three. **Class adds nothing once speed is known:**
jets are heard less because they are fast, not because they are jets.

![](figures/fig_nyc_hit_logit.png){width=68%}

*Figure 1. Chance of a hit against distance at each class's median speed (lines), with observed hit rates in
distance bins (dots).*

# Part 2. How many usable flybys, and how long must we record?

**Usable flybys.** On the 20 days of the NYC streams (07:00–21:00), the flight archive has 5,563 passes at the
camera, about 20 per hour (84 % jets). Keeping each pass with its hit chance $p_i$ gives a stream of usable
flybys with rate $\lambda(t) = \sum p_i$: on average **4.4 per hour**.

**Counts per half hour.**

| Count model | Parameters | AIC |
|:--|:--|:--|
| Poisson, one constant rate | 1 | 2,201 |
| Poisson, rate by local hour and weekend | 15 | 2,096 |
| same × hidden gamma rate multiplier per day (negative binomial) | 16 | **2,029** |

*Table 2. Usable flybys per 30 minutes (20 days × 28 windows).*

- The weekday rate rises from about 2.6 per hour at 07:00 to 7 around 16:00; weekends run at 0.58 times that and
  fall off in the evening, which one multiplier misses (Fig. 2).
- Days differ by about ±30 % beyond the time-of-day pattern (gamma shape 10.3).

![](figures/fig_nyc_rate.png){width=68%}

*Figure 2. Usable flybys per hour, observed (bars) and fitted (lines).*

**Recording time.** The expected number of usable flybys in a recording from $s$ to $s + d$ is
$M = \int_s^{s+d} \lambda(u)\, du$, and under Poisson
$$P(\ge 1) = 1 - e^{-M}, \qquad P(\ge 2) = 1 - e^{-M}(1 + M).$$
With the day multiplier (shape $r$): $P(0) = (1 + M/r)^{-r}$, $P(1) = M (1 + M/r)^{-r-1}$.

| Weekday start | 80 % chance of ≥ 1 usable | 80 % chance of ≥ 2 usable |
|:--|:--|:--|
| 08:00 | 28 min (31 with day multiplier) | 52 min (58) |
| 12:00 | 18 min (20) | 35 min (39) |
| 17:00 | 16 min (17) | 29 min (32) |

*Table 3. Recording time needed, by start time.*

![](figures/fig_nyc_duration.png){width=68%}

*Figure 3. Chance of at least 2 usable flybys against recording length.*

**Held-out days.** Leaving one day out at a time, for clips from random start times:

| Clip | P(0): observed / Poisson / NB | P(≥ 2): observed / Poisson / NB |
|:--|:--|:--|
| 10 min | 0.51 / 0.48 / 0.49 | 0.18 / 0.19 / 0.19 |
| 30 min | 0.19 / 0.14 / 0.16 | 0.59 / 0.62 / 0.60 |
| 60 min | 0.08 / 0.03 / 0.04 | 0.83 / 0.89 / 0.86 |

*Table 4. Leave-one-day-out check.*

Plain Poisson misses silent stretches in long clips; the day multiplier closes part of the gap. A Weibull fitted to
waits from random starts agrees (shape 0.63 < 1, LR = 100): a long wait signals a quiet day. Median wait 9.6 min.

# What this gives a reviewer

- **Before recording:** about 30 minutes on a weekday afternoon gives an 80 % chance of 2 usable flybys; about an
  hour at 08:00.
- **After recording:** a weekday-afternoon hour with no usable flyby is very unlikely (about 1 %), so silence is
  itself a warning sign.

**Limits.** "Usable" means a detector hit, a proxy for "enough to verify"; 20 days only. All numbers come from
`scripts/nyc_usable_flybys.py`.
