---
title: "Can aircraft sounds corroborate where and when audio was recorded?"
subtitle: "Progress report, ORCS E4200"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
---

# 1. The problem, headline findings and data

A reviewer receives an audio clip with a claim: *recorded at this place, starting at this time*. Confirming a false
claim could get a clip published with the wrong place or time; leaving a true claim inconclusive only means asking
for more evidence. So we need a verification rule that tightly caps false confirmations, and a way to tell in
advance how long a recording must be.

Aircraft broadcast their position and speed every few seconds in public ADS-B tracks. As one flies past a
microphone, its engine or rotor tone drops in pitch (the Doppler effect), and the track predicts exactly when and by
how much (Fig. 1). We use that signal in three steps:

1. **Verify a claimed time and place.** Combine the acoustic scores of a clip into a calibrated likelihood ratio that
   holds false confirmations to 5 %, and test it against wrong clocks and nearby wrong places.
2. **Explain why it works.** Estimate which aircraft a street-level microphone hears, given their distance and speed.
3. **Turn it into advice.** Apply that chance to a place's flight archive to tell a reviewer how long to record.

![](figures/fig_hook.png){width=88%}

*Figure 1. One minute either side of a light twin-engine propeller aircraft passing an Australian recorder (A2O).
Dashed lines: the pitch curve and its harmonics predicted from the aircraft's ADS-B track. At the true clock (left)
the falling tone sits on the curve (score z = 82); five minutes away (right) the same curve finds nothing (z = 2).*

<div class="headline">
**Headline findings**

- **Verification holds 5 % false support and is sharpest on time.** On unseen recordings, false support stays at
  5.0–5.4 %, while true claims are supported in 36 % / 20 % of 5-minute clips and 91 % / 69 % of one-hour clips
  (NYC / A2O). A wrong place 1 km away at the right time is still supported in 30 % of hours.
- **Distance and speed decide what is heard.** In NYC, 23 % of passes within 5 km are heard; once distance and speed
  are known, aircraft class adds nothing.
- **About 30 minutes is enough on a weekday afternoon.** At one NYC camera, an 80 % chance of 2 usable flybys takes
  about 30 minutes in the afternoon and about an hour at 08:00.
</div>

| Source | What it gives | Size |
|:--|:--|:--|
| adsb.lol archive | aircraft tracks every few seconds | the days of every recording below |
| NYC webcam streams (YouTube) | outdoor audio at one known building | 20 streams, 183 h, 5,682 passes |
| Australian Acoustic Observatory (A2O) | quiet sites, exact coordinates, GPS clocks | 13 sites, 112 h, 560 passes |

*Table 1. Data. A pass is one aircraft at its closest point to the microphone, within 5 km slant distance and below
3 km altitude.*

Hours from the same stream or site share background noise and flight corridors. So every interval is a bootstrap
over the 20 streams and 13 sites, and every predictive model is tested leaving one whole stream or site out.

# 2. Can aircraft sounds verify a claimed time and place?

**Yes for time, partly for place.** For each pass we search the engine tone $f_0$ over the aircraft type's range and
score how much brighter the spectrogram is along the predicted curve $f(t) = f_0 / (1 - v_r(t)/c)$ than at nearby
frequencies ($v_r$: speed toward the microphone). To see what chance looks like, we score the same passes with the
clock shifted by 24 wrong offsets (2.5 to 15 minutes). For a clip, we standardise each pass score within its hour and
aircraft class, sum them into a clip score $S$ over its $n$ passes, and turn that into a likelihood ratio
$$\log \Lambda(S, n) = \beta_0 + \beta_1 \frac{S}{\sqrt{n}} + \beta_2 \log(1+n),$$
fitted by logistic regression of true clocks against the 24 shifted clocks (each weighted 1/24, so the log-odds is
$\log \Lambda$). The model and its cut-off are fitted on the other streams or sites, so false confirmations stay at
5 % on unseen ones. The clip is one observation: multiplying per-pass likelihoods counts shared noise and corridors
several times and confirmed 27.7 % of wrong-clock NYC hours at a nominal 5 %.

**Time verification.**

| Held-out recordings | 5 min | 10 min | 30 min | 60 min |
|:--|:--|:--|:--|:--|
| true clock supported, NYC | 36 % | 51 % | 75 % | 91 % |
| true clock supported, A2O | 20 % | 33 % | 59 % | 69 % |
| wrong clock supported (2.5 to 15 min off) | 5.0 % | 5.0 % | 5.2 to 5.3 % | 5.4 % |

*Table 2. Time check, leaving one NYC stream or A2O site out (from 2,196 / 1,344 five-minute to 183 / 112 one-hour
clips; a clip with no pass is never supported).*

- **Calibration holds:** false support stays at 5.0 to 5.4 % on unseen recordings at every clip length.
- **Five minutes is rarely enough:** support climbs from 5 to 60 minutes as heard aircraft accumulate (Fig. 2).
  Results hold on the middle 30 minutes of each hour, where no shifted curve leaves the audio (35 / 24 % at 5 min,
  73 / 71 % at 30 min).

![](figures/fig_cliplength_lr.png){width=62%}

*Figure 2. True claims supported by clip length at 5 % false support (95 % bootstrap intervals over streams/sites).*

**Place verification.** At the true clock we moved the claimed place 1 km and 3 km away in three directions (58 hours
from the 6 busiest NYC streams). $\Lambda$ was trained only on wrong clocks, so here we sum only clearly heard
evidence, $\sum \max(z - \text{hit threshold}, 0)$, and support a claim when it beats all 24 shifted clocks.

| Claimed place | true place | 1 km away | 3 km away |
|:--|:--|:--|:--|
| supported, one hour | 97 % | 30 % | 8.0 % |

*Table 3. Place check, heard passes only.*

One aircraft is heard along a wide corridor, so the method is sharp on time but is not a tight spatial lock on its
own.

# 3. Why it works: which aircraft get heard?

A pass is a **detector hit** when its score beats the 95th percentile of all scores at the 25 clocks in its hour and
aircraft class: the pitch curve stands out much more than the same aircraft does at wrong times. Of the 5,682 NYC
passes, 1,326 (23 %) are hits. On the 20 NYC streams we fit
$$\text{logit}\, P(\text{hit}) = \beta_0 + \beta_d \log\frac{d}{1\text{ km}} + \beta_v \frac{v}{100\text{ m/s}},$$
with $d$ the slant distance at closest approach and $v$ the ground speed.

| Term | Estimate | Odds ratio | 95 % bootstrap over streams |
|:--|:--|:--|:--|
| intercept (1 km, before speed) | 0.68 | 1.98 | 0.32 to 1.16 |
| log distance (per ×2.7 farther) | −1.34 | 0.26 | −1.62 to −1.06 |
| ground speed (per 100 m/s) | −1.20 | 0.30 | −1.62 to −0.86 |

*Table 4. Hit logit on NYC passes.*

- **Distance:** each ×2.7 farther multiplies the odds of a hit by 0.26.
- **Speed:** a fast aircraft crosses quickly and leaves a short pitch curve; each 100 m/s multiplies the odds by 0.30.

**Speed explains aircraft class.** Leaving one stream out, the held-out log-likelihood improves from −3,098
(constant) to −2,800 (distance + speed), and adding class on top gives nothing (−2,800). Jets fly about twice as fast
as propellers and helicopters (median 126 vs. 65 and 58 m/s): they are heard less because they are fast, not because
they are jets.

![](figures/fig_nyc_hit_logit.png){width=62%}

*Figure 3. Chance of a hit against slant distance at each class's median speed (lines), with observed hit rates in
distance bins (dots). Slant distance includes altitude (median 1,150 m), so few passes come closer than 0.5 km.*

**Back to verification.** Summing these hit chances over a clip's archived passes gives its expected heard passes.
On the 3,843 NYC clips, this predicts support by $\Lambda$ far better than clip length (held-out log-likelihood
−2,159 vs. −2,488): about 1.2 expected hits give an even chance of support, and 2.8 give 80 %.

# 4. Practical takeaway: how long must you record?

The hit chances let us judge a place from its tracks alone, without audio. Over 20 days (07:00 to 21:00) of ADS-B
traffic at the one fixed NYC camera, about 20 passes per hour give **4.4 usable flybys per hour** on average.
Modelling their arrivals by hour and weekend (weekends run at 0.59 times weekdays), with a negative binomial day
multiplier for the ±30 % day-to-day swings:

| Weekday start | 80 % chance of ≥ 1 usable flyby | 80 % chance of ≥ 2 usable flybys |
|:--|:--|:--|
| 08:00 | 31 min | 60 min |
| 12:00 | 20 min | 37 min |
| 17:00 | 17 min | 32 min |

*Table 5. Recording length needed at the NYC camera (negative binomial).*

About **30 minutes on a weekday afternoon** is enough, against about **an hour at 08:00**. The other way round, a
weekday-afternoon hour with no usable flyby has a chance of about 1 %, so complete silence is itself a warning sign.
These forecasts hold on held-out days (60-minute clips: 0.83 observed vs. 0.86 predicted chance of at least 2).

# 5. What still blocks a real decision

1. **Broader wrong claims:** second-scale clock errors, wrong places and wrong days, keeping each site entirely in
   development or evaluation.
2. **Beyond one NYC camera:** extend the hit model and the traffic forecast to more sites, including quiet A2O sites.
3. **A cost-based cut-off:** replace the fixed 5 % with a Bayes threshold combining the reviewer's prior and the cost
   of each error.
