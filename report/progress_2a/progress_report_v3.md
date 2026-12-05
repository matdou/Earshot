---
title: "Can aircraft sounds corroborate where and when audio was recorded?"
subtitle: "Progress report, ORCS E4200"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
---

# 1. The problem, the chain, and headline findings

A reviewer receives an audio clip with a claim: *recorded at this place, starting at this time*. Confirming a false
claim could get a clip published with the wrong place or time; leaving a true claim inconclusive only means asking
for more evidence. So we need two things: a way to tell in advance how long a recording must be to hear enough
aircraft, and a verification rule that tightly caps false confirmations.

Aircraft broadcast their position and velocity every few seconds in public ADS-B tracks. As an aircraft flies past a
microphone, the pitch of its engine or rotor tone drops (the Doppler effect), so the tracks predict which pitch
curves the clip should contain, and when. We turn that signal into one three-step chain:

1. **Learn which aircraft are heard.** From outdoor recordings paired with ADS-B tracks, estimate the chance that a
   street-level microphone hears a passing aircraft, given its distance and speed.
2. **Turn ADS-B traffic into recording time.** Apply that chance to a place's flight archive to get **usable
   flybys**, model their arrival rate, and derive how long a reviewer must record, and when silence itself is
   suspicious.
3. **Verify a claimed time and place.** Combine the acoustic scores of a clip into a calibrated likelihood ratio
   that holds false confirmations to 5 %, and test it against wrong clocks and nearby wrong places.

<div class="headline">
**Headline findings**

- **Distance and speed decide what is heard.** In NYC, 23 % of passes within 5 km are heard; once distance and speed
  are known, aircraft class adds nothing. Jets are heard less because they cross quickly, not because they are jets.
- **Usable flybys set the recording time.** At one NYC camera, about 20 passes per hour give 4.4 usable flybys per
  hour. An 80 % chance of at least 2 usable flybys takes about 30 minutes on a weekday afternoon and about an hour
  at 08:00; a silent weekday-afternoon hour has a chance of about 1 %.
- **Verification holds 5 % false support and is sharpest on time.** On unseen recordings, false support stays at
  5.0–5.4 %, while true claims are supported in 36 % / 20 % of 5-minute clips and 91 % / 69 % of one-hour clips
  (NYC / A2O). A wrong place 1 km away at the right time is still supported in 30 % of hours.
</div>

**What changed since the pitch.** We first aimed to locate recordings from scratch. We narrowed the scope to
corroborating a claimed place and time, and now build and test the chain on real recordings with known ground truth.

# 2. Data

| Source | What it gives | Size |
|:--|:--|:--|
| adsb.lol archive | aircraft tracks every few seconds | NYC, US and Australian days |
| NYC webcam streams (YouTube) | outdoor audio at one known building, exact place | 20 streams, 183 h (5,682 passes, mostly jets) |
| Australian Acoustic Observatory (A2O) | recorders at quiet sites, exact coordinates, GPS-synced clocks | 13 sites, 112 h (560 passes) |

*Table 1. Data sources.*

- A **pass** is one aircraft at its closest point to the microphone, within 5 km slant distance and below 3 km
  altitude.
- Hours from the same stream or site share background noise and flight corridors. So every uncertainty interval is
  bootstrapped over the 20 streams and 13 sites, and every predictive model is tested leaving one whole stream or
  site out.

# 3. Which aircraft does a microphone hear?

Each ADS-B track predicts the received pitch
$$f(t) = \frac{f_0}{1 - v_r(t)/c},$$
where $v_r(t)$ is the aircraft's speed toward the microphone and $f_0$ its unknown engine or rotor tone. Searching
$f_0$ over the aircraft type's range gives a **pass score** $z$: how much brighter the spectrogram is along the
predicted curve than at neighbouring frequencies. To see what chance alignment looks like, we also score the same
passes in the same audio with the clock shifted by 24 wrong offsets (2.5–15 minutes).

A pass is a **detector hit** when its pitch curve stands out clearly, much more than the same aircraft does at wrong
times (exact rule in the Appendix). Of 5,682 passes in 183 hours of NYC audio, 1,326 (23 %) are hits. We fit
$$\text{logit}\, P(\text{hit}) = \beta_0 + \beta_d \log\frac{d}{1\text{ km}} + \beta_v \frac{v}{100\text{ m/s}},$$
with $d$ the slant distance at closest approach and $v$ the ground speed.

| Term | Estimate | Odds ratio | 95 % bootstrap over streams |
|:--|:--|:--|:--|
| intercept (1 km, before speed) | 0.68 | 1.98 | 0.32 to 1.16 |
| log distance (per ×2.7 farther) | −1.34 | 0.26 | −1.62 to −1.06 |
| ground speed (per 100 m/s) | −1.20 | 0.30 | −1.62 to −0.86 |

*Table 2. Hit logit on NYC passes (20 streams).*

- **Distance:** each ×2.7 farther multiplies the odds of a hit by 0.26.
- **Speed:** a fast aircraft crosses quickly and leaves a short pitch curve; each 100 m/s multiplies the odds by 0.30.

**Speed explains aircraft class.** Leaving one stream out, the held-out log-likelihood improves from −3,098
(constant) to −2,802 (class + distance) and −2,800 (distance + speed), with no gain from adding class on top
(−2,800). Jets fly about twice as fast as propellers and helicopters (median 126 vs. 65 and 58 m/s).

![](figures/fig_nyc_hit_logit.png){width=68%}

*Figure 1. Chance of a hit against slant distance at each class's median speed (lines), with observed hit rates in
distance bins (dots). Slant distance includes altitude (median 1,150 m), so few passes come closer than 0.5 km.*

# 4. From heard aircraft to recording time

With the hit chance $p_i = P(\text{hit} \mid d_i, v_i)$ we can judge a place from ADS-B tracks alone, without audio.
To keep place, background noise and flight corridors fixed, we use 20 days (07:00–21:00) of tracks at the NYC camera:
5,563 passes within 5 km, about 20 per hour (84 % jets). Keeping each pass with chance $p_i$ (thinning) gives a
stream of **usable flybys** with rate $\lambda(t) = \sum p_i$: on average **4.4 per hour**.

All counts below come from the archive and these chances, not from audio: the count models are fitted on random
usable / not-usable draws of each pass (averaged over 20 draws), and "observed" in Table 5 is the exact chance
computed from a held-out day's passes.

**Arrival rate across hours, weekends and days.**

| Count model | Parameters | AIC |
|:--|:--|:--|
| Poisson, one constant rate | 1 | 2,216 |
| Poisson, rate by local hour and weekend | 15 | 2,127 |
| same × hidden gamma rate multiplier per day (negative binomial) | 16 | **2,053** |

*Table 3. Usable flybys per 30-minute window (20 days × 28 windows), averaged over 20 draws.*

- **Time of day and week:** the weekday rate rises from about 3.4 per hour at 07:00 to about 7 per hour at 16:00;
  weekends run at 0.59 times the weekday rate and fall off faster in the evening (Fig. 2).
- **Day to day:** beyond hour and weekend, days vary by about ±30 % (gamma shape 9.8; 6.5 to 12.6 across draws).

![](figures/fig_nyc_rate.png){width=68%}

*Figure 2. Usable flybys per hour by local time, weekdays (13 days) and weekends (7 days): observed (bars) and the
time-varying Poisson fit (lines).*

**How long must we record, and when is silence suspicious?** For a clip from $s$ to $s + d$, the expected number of
usable flybys is $M = \int_s^{s+d} \lambda(u)\, du$. Under the time-varying Poisson model
$$P(\ge 1) = 1 - e^{-M}, \qquad P(\ge 2) = 1 - e^{-M}(1 + M),$$
and with the hidden day multiplier (shape $r$), $P(0) = (1 + M/r)^{-r}$ and $P(1) = M (1 + M/r)^{-r-1}$.

| Weekday start | 80 % chance of ≥ 1 usable flyby | 80 % chance of ≥ 2 usable flybys |
|:--|:--|:--|
| 08:00 | 28 min (31 with day multiplier) | 54 min (60) |
| 12:00 | 18 min (20) | 33 min (37) |
| 17:00 | 16 min (17) | 29 min (32) |

*Table 4. Recording length needed by weekday start time (Poisson; negative binomial in parentheses).*

![](figures/fig_nyc_duration.png){width=68%}

*Figure 3. Chance of at least 2 usable flybys against recording length, weekday starts at 08:00 and 17:00.*

Leaving one day out at a time, for clips from random start times:

| Clip | P(0): observed / Poisson / NB | P(≥ 2): observed / Poisson / NB |
|:--|:--|:--|
| 10 min | 0.50 / 0.48 / 0.49 | 0.18 / 0.19 / 0.19 |
| 30 min | 0.19 / 0.14 / 0.16 | 0.59 / 0.62 / 0.60 |
| 60 min | 0.08 / 0.03 / 0.04 | 0.83 / 0.90 / 0.86 |

*Table 5. Leave-one-day-out check at the NYC camera.*

Plain Poisson misses quiet spells in long clips; the day multiplier closes part of the gap. A Weibull fitted to
waits from random starts agrees (shape 0.66 < 1, LR = 83; median wait 10 minutes): a long wait signals a quiet day,
not memory in arrivals.

**What this gives a reviewer.** Before recording: about 30 minutes on a weekday afternoon gives an 80 % chance of 2
usable flybys, against about an hour at 08:00. After recording: a weekday-afternoon hour with no usable flyby has a
chance of about 1 % under the model, so complete silence is a warning sign.

# 5. Verifying a claimed time and place

Usable flybys tell us how much evidence the sky supplies, but a detector hit is not a verdict. For a claim
$c = (x, t)$ with pass scores $E$, we want the likelihood ratio
$$\Lambda = \frac{P(E \mid c \text{ correct})}{P(E \mid c \text{ wrong})},$$
which measures the acoustic evidence only; the reviewer's prior and error costs set the cut-off. Our wrong claims
cover one case: clocks several minutes off.

**Why a clip-level likelihood ratio.** Multiplying per-pass likelihoods (naive Bayes) fails because passes in a clip
are not independent: harmonics of one aircraft, shared background noise and aircraft in the same corridor move
together. Counting the same evidence several times let a nominal 5 % cut-off confirm 27.7 % of wrong-clock NYC hours.

Instead, each clip is one observation. Each $z$ is standardised by the mean and standard deviation of its hour and
aircraft class over the 25 clocks (floored at −3) and summed into a clip score $S$; with $n$ the number of passes,
$$\log \Lambda(S, n) = \beta_0 + \beta_1 \frac{S}{\sqrt{n}} + \beta_2 \log(1+n),$$
fitted by logistic regression of true claims against the 24 shifted clocks, each weighted 1/24 so the log-odds equal
$\log \Lambda$ (Appendix).

**Verification across clip lengths.** Model and 5 % cut-off are fitted leaving one stream or site out:

| Held-out recordings | 5 min | 10 min | 30 min | 60 min |
|:--|:--|:--|:--|:--|
| true claims supported, NYC | 36 % | 51 % | 75 % | 91 % |
| true claims supported, A2O | 20 % | 33 % | 59 % | 69 % |
| wrong claims supported (clock off 2.5–15 min) | 5.0 % | 5.0 % | 5.2–5.3 % | 5.4 % |

*Table 6. Clip likelihood ratio, leaving one NYC stream / A2O site out (from 2,196 / 1,344 five-minute to
183 / 112 one-hour clips; a clip with no pass is never supported).*

- **Calibration holds:** false support stays at 5.0–5.4 % on unseen recordings at every clip length.
- **Five minutes is rarely enough:** support climbs from 5 to 60 minutes as usable flybys accumulate (Fig. 4).
- **Hour edges:** each hour is scored alone, so shifted curves that run past its edge fail more often (34 % vs. 3.6 %
  near edges); results hold on the middle 30 minutes, where no shifted curve leaves the audio (Appendix).

![](figures/fig_cliplength_lr.png){width=68%}

*Figure 4. True claims supported by clip length at 5 % false support (95 % bootstrap intervals over streams/sites).*

**How many usable flybys confirm a clip?** Summing the §3 hit chances over a clip's archived passes gives its
expected hits, which links §4 to §5. On the 3,843 NYC clips of 5–60 minutes, expected hits predict support by
$\Lambda$ far better than clip length (held-out log-likelihood −2,159 vs. −2,488 for length and −2,680 for a
constant). About 1.2 expected hits give an even chance of support, and 2.8 give 80 %. The fit is accurate below 3
expected hits (88 % of clips) and slightly optimistic above (89 % predicted vs. 83 % observed at 3–6 hits). A2O is
not included because the §3 hit model is NYC only.

![](figures/fig_decision_lr_nyc_speed.png){width=68%}

*Figure 5. NYC clips supported by $\Lambda$ against expected hits from the archive (95 % bootstrap intervals over
streams), with the fitted logit on log(1 + expected hits).*

**What about nearby wrong places?** At the true clock, we moved the claimed place 1 km and 3 km away in three
directions (58 hours from the 6 busiest NYC streams; 174 wrong-place claims per distance). $\Lambda$ was trained only
on wrong clocks, and $S$ adds up unheard passes that still lean toward the true clock (Appendix). So here we sum only
clearly heard evidence, $\sum \max(z - \text{hit threshold}, 0)$, and support a claim when it beats all 24 shifted
clocks.

| Claimed place | true place | 1 km away | 3 km away |
|:--|:--|:--|:--|
| supported, whole hour | 97 % | 30 % | 8.0 % |
| supported, middle 30 min | 83 % | 14 % | 6.3 % |

*Table 7. Wrong places, heard-passes-only evidence.*

A single aircraft is heard along a wide corridor, so the method is much sharper on time than on place and gives no
tight radius by itself.

# 6. What still blocks a real verification decision

1. **Broader false-support tests.** Train and test $\Lambda$ on second-scale clock errors, nearby wrong places (with
   heard-only scores) and wrong days, keeping each site entirely in development or evaluation; add a Doppler-slope
   check so a pitch curve must beat a flat tone.
2. **Beyond one NYC camera.** Extend the hit model and the usable-flyby forecast to more sites, including quiet A2O
   sites, with site-level noise and altitude.
3. **Calibration, tolerances and a cost-based cut-off.** Set acceptable time and place tolerances with users, check
   the tail calibration of $\log \Lambda$ (e.g. a quadratic term in $S/\sqrt{n}$, since true claims likely vary more
   than wrong clocks), and replace the fixed 5 % cut-off with a Bayes threshold combining the reviewer's prior and
   error-cost ratio.

All numbers come from committed scripts.

<div class="newpage"></div>

# Appendix

**Detector hit, exact rule.** A pass is a hit when its score $z$ beats the 95th percentile of all pass scores at all
25 clocks (true + 24 shifted) in that hour of audio and aircraft class.

**Edge check.** Share of true claims supported by $\Lambda(S, n)$, NYC / A2O:

| Window | 5 min | 10 min | 30 min | 60 min |
|:--|:--|:--|:--|:--|
| whole hour | 36 / 20 % | 51 / 33 % | 75 / 59 % | 91 / 69 % |
| middle 30 min of each hour | 35 / 24 % | not run | 73 / 71 % | not run |

*Table A1. On the middle 30 minutes false support stays at 5.0–5.6 %.*

**Why $S$ fails on wrong places.** $S$ adds up every pass, including the many that are not heard, and those still
score slightly higher at the true clock even from a wrong place. Supporting a claim whenever $S$ beat all 24 shifted
clocks accepted 100 % of places 3 km away over whole hours and 73 % on the middle 30 minutes.

**The 1/24 weight.** Each clip gives one true claim and 24 wrong ones. Logistic regression estimates
$$\log \frac{P(\text{true} \mid x)}{P(\text{wrong} \mid x)} = \log \Lambda(x) + \log \frac{\pi_{\text{true}}}{\pi_{\text{wrong}}}, \quad x = (S, n).$$
Weighting each wrong claim by 1/24 makes both classes equally heavy, so the prior term vanishes and the log-odds is
$\log \Lambda(S, n)$.

**The features.** Under independence $S$ spreads like $\sqrt{n}$, so $S/\sqrt{n}$ puts clips of different sizes on
one scale; $\log(1+n)$ lets the baseline shift with $n$. Linear log-odds in $S/\sqrt{n}$ is enough to set a 5 %
cut-off, but its tail calibration (e.g. a quadratic term) will be checked before $\Lambda$ feeds a cost-based
threshold.
