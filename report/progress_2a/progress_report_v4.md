---
title: "Can aircraft sounds corroborate where and when audio was recorded?"
subtitle: "Progress report, ORCS E4200"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
---

# An aircraft is heard

![](figures/fig_hook.png){width=100%}

*Figure 1. One minute either side of a light twin-engine propeller aircraft passing an Australian recorder (A2O).
Dashed lines: the pitch curve and its harmonics predicted from the aircraft's ADS-B track. At the true clock (left)
the falling Doppler tone sits on the curve (score z = 82). Five minutes away (right) the same curve finds nothing
(z = 2).*

Aircraft broadcast their position and speed every few seconds in public ADS-B tracks. As one flies past a
microphone, its engine or rotor tone drops in pitch, and the track predicts exactly when and by how much (Fig. 1).
If microphones hear aircraft and ADS-B tells us where every aircraft is, we can predict how often a place yields
audible passes, how long a reviewer must record, and whether a clip's audio matches its claimed time and place.

| Source | What it gives | Size |
|:--|:--|:--|
| adsb.lol archive | aircraft tracks every few seconds | the days of every recording below |
| NYC webcam streams (YouTube) | outdoor audio at one known building | 20 streams, 183 h, 5,682 passes |
| Australian Acoustic Observatory (A2O) | quiet sites, exact coordinates, GPS clocks | 13 sites, 112 h, 560 passes |

*Table 1. Data. A pass is one aircraft at its closest point to the microphone, within 5 km slant distance and below
3 km altitude.*

Hours from the same stream or site share background noise and flight corridors. So every interval is a bootstrap
over the 20 streams and 13 sites, and every predictive model is tested leaving one whole stream or site out.

<div class="newpage"></div>

# Which aircraft are heard?

For each pass we search the engine tone $f_0$ over the aircraft type's range and score how much brighter the
spectrogram is along the predicted curve $f(t) = f_0 / (1 - v_r(t)/c)$ than at nearby frequencies, with $v_r$ the
speed toward the microphone. To see what chance looks like, we score the same passes in the same audio with the
clock shifted by 24 wrong offsets (2.5 to 15 minutes). A pass is a **detector hit** when its score beats the 95th
percentile of all scores at the 25 clocks in its hour and aircraft class: the pitch curve stands out much more than
the same aircraft does at wrong times.

Of the 5,682 NYC passes, 1,326 (23 %) are hits. On the 20 NYC streams we fit
$$\text{logit}\, P(\text{hit}) = \beta_0 + \beta_d \log\frac{d}{1\text{ km}} + \beta_v \frac{v}{100\text{ m/s}},$$
with $d$ the slant distance at closest approach and $v$ the ground speed.

| Term | Estimate | Odds ratio | 95 % bootstrap over streams |
|:--|:--|:--|:--|
| intercept (1 km, before speed) | 0.68 | 1.98 | 0.32 to 1.16 |
| log distance (per ×2.7 farther) | −1.34 | 0.26 | −1.62 to −1.06 |
| ground speed (per 100 m/s) | −1.20 | 0.30 | −1.62 to −0.86 |

*Table 2. Hit logit on NYC passes.*

- **Distance:** each ×2.7 farther multiplies the odds of a hit by 0.26.
- **Speed:** a fast aircraft crosses quickly and leaves a short pitch curve; each 100 m/s multiplies the odds by 0.30.

![](figures/fig_nyc_hit_logit.png){width=66%}

*Figure 2. Chance of a hit against slant distance at each class's median speed (lines), with observed hit rates in
distance bins (dots). Slant distance includes altitude (median 1,150 m), so few passes come closer than 0.5 km.*

**Distance and speed alone explain what gets heard.** Leaving one stream out, the held-out log-likelihood improves
from −3,098 (constant) to −2,800 (distance + speed), and adding aircraft class on top gives nothing (−2,800). Jets
fly about twice as fast as propellers and helicopters (median 126 vs. 65 and 58 m/s): they are heard less because
they are fast, not because they are jets.

<div class="newpage"></div>

# When should we hear them?

**The ADS-B bridge.** With the hit chance $p_i$ of every pass, we can judge a place from its tracks alone, without
touching audio. We take 20 days (07:00 to 21:00) of ADS-B traffic at the one fixed NYC camera: 5,563 passes, about
20 per hour (84 % jets). Keeping each pass with chance $p_i$ (thinning) gives a stream of **usable flybys** with rate
$\lambda(t) = \sum p_i$: on average **4.4 per hour**. The count models are fitted on random usable / not-usable draws
of each pass, averaged over 20 draws.

**When they arrive.**

| Usable flybys per 30 minutes | Parameters | AIC |
|:--|:--|:--|
| Poisson, one constant rate | 1 | 2,216 |
| Poisson, rate by local hour and weekend | 15 | 2,127 |
| same × hidden gamma multiplier per day (negative binomial) | 16 | **2,053** |

*Table 3. Count models (20 days × 28 windows).*

- **Hour and week:** the weekday rate rises from about 3.4 per hour at 07:00 to about 7 at 16:00; weekends run at
  0.59 times the weekday rate and fall off faster in the evening (Fig. 3).
- **Day to day:** beyond hour and weekend, days swing by about ±30 % (gamma shape 9.8; 6.5 to 12.6 across draws).
  The negative binomial captures this and has the best AIC.

![](figures/fig_nyc_rate.png){width=66%}

*Figure 3. Usable flybys per hour by local time, weekdays (13 days) and weekends (7 days): observed (bars) and the
time-varying Poisson fit (lines).*

**Recording time and the silence alarm.** For a clip from $s$ to $s + d$ the expected number of usable flybys is
$M = \int_s^{s+d} \lambda(u)\, du$. Under Poisson $P(\ge 1) = 1 - e^{-M}$ and $P(\ge 2) = 1 - e^{-M}(1 + M)$; with
the day multiplier of shape $r$, $P(0) = (1 + M/r)^{-r}$ and $P(1) = M (1 + M/r)^{-r-1}$.

| Weekday start | 80 % chance of ≥ 1 usable flyby | 80 % chance of ≥ 2 usable flybys |
|:--|:--|:--|
| 08:00 | 28 min (31) | 54 min (60) |
| 12:00 | 18 min (20) | 33 min (37) |
| 17:00 | 16 min (17) | 29 min (32) |

*Table 4. Recording length needed (Poisson; negative binomial in parentheses).*

![](figures/fig_nyc_duration.png){width=66%}

*Figure 4. Chance of at least 2 usable flybys against recording length, weekday starts at 08:00 and 17:00.*

About **30 minutes on a weekday afternoon** gives an 80 % chance of 2 usable flybys, against about **an hour at
08:00**. The other way round, a weekday-afternoon hour with no usable flyby has a chance of about 1 % under the
model, so complete silence is itself a warning sign.

**Out-of-sample check.** Leaving one day out at a time, for clips from random start times, we compare the predicted
chances with the exact chances computed from the held-out day's passes:

| Clip | P(0): held-out day / Poisson / NB | P(≥ 2): held-out day / Poisson / NB |
|:--|:--|:--|
| 10 min | 0.50 / 0.48 / 0.49 | 0.18 / 0.19 / 0.19 |
| 30 min | 0.19 / 0.14 / 0.16 | 0.59 / 0.62 / 0.60 |
| 60 min | 0.08 / 0.03 / 0.04 | 0.83 / 0.90 / 0.86 |

*Table 5. Leave-one-day-out check.*

Plain Poisson misses quiet spells in long clips; the day multiplier closes part of the gap. A Weibull fitted to
waits from random starts agrees (shape 0.66 < 1, median wait 10 minutes): a long wait signals a quiet day.

<div class="newpage"></div>

# Closing the loop: do heard passes verify a clip?

A detector hit is not a verdict. For each clip we standardise every pass score within its hour and class, sum them
into a clip score $S$ over its $n$ passes, and turn that into a likelihood ratio
$$\log \Lambda(S, n) = \beta_0 + \beta_1 \frac{S}{\sqrt{n}} + \beta_2 \log(1+n)$$
by logistic regression of true clocks against the 24 shifted clocks (each weighted 1/24, so the log-odds is
$\log \Lambda$). The model and its cut-off are fitted on the other streams or sites, so that false confirmations
stay at 5 % on unseen ones. Treating the passes as one observation matters: multiplying per-pass likelihoods counts
shared noise and corridors several times and confirmed 27.7 % of wrong-clock NYC hours at a nominal 5 %.

| Held-out recordings | 5 min | 10 min | 30 min | 60 min |
|:--|:--|:--|:--|:--|
| true clock supported, NYC | 36 % | 51 % | 75 % | 91 % |
| true clock supported, A2O | 20 % | 33 % | 59 % | 69 % |
| wrong clock supported (2.5 to 15 min off) | 5.0 % | 5.0 % | 5.2 to 5.3 % | 5.4 % |

*Table 6. Time check, leaving one NYC stream or A2O site out.*

- **Calibration holds:** false support stays at 5.0 to 5.4 % at every clip length.
- **It links back to recording time:** summing the hit chances over a NYC clip's archived passes gives its expected
  hits. About 1.2 expected hits give an even chance of support and 2.8 give 80 %, and expected hits predict support
  far better than clip length (held-out log-likelihood −2,159 vs. −2,488).

**Place check.** At the true clock we moved the claimed place 1 km and 3 km away in three directions (58 hours from
the 6 busiest NYC streams). Here we sum only clearly heard evidence, $\sum \max(z - \text{hit threshold}, 0)$, and
support a claim when it beats all 24 shifted clocks.

| Claimed place | true place | 1 km away | 3 km away |
|:--|:--|:--|:--|
| supported, one hour | 97 % | 30 % | 8.0 % |

*Table 7. Place check, heard passes only.*

One aircraft is heard along a wide corridor, so the method is sharp on time but does not yet lock a place tightly.

**What's next.**

1. **Broader wrong claims:** second-scale clock errors, wrong places and wrong days, keeping each site entirely in
   development or evaluation.
2. **More places:** extend the hit model and the usable-flyby forecast to several sites, including quiet A2O sites.
3. **A cost-based cut-off:** replace the fixed 5 % with a Bayes threshold combining the reviewer's prior and the
   cost of each error.
