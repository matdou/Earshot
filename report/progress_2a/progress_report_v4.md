---
title: "Can aircraft sounds confirm where and when audio was recorded?"
subtitle: "Progress report, ORCS E4200"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
---

# 1. The problem and the chain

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
   flybys**, model their arrival rate, and derive how long a reviewer must record.
3. **Verify a claimed time and place.** Combine the pass scores of a clip into one clip score with a cut-off that
   holds false confirmations to 5 %, and test it against wrong clocks and nearby wrong places.

**What changed since the pitch.** We first aimed to locate recordings from scratch. We narrowed the scope to
checking a claimed place and time, and now build and test the chain on real recordings with known ground truth.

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
distance bins (dots). Slant distance includes altitude (median 1,150 m); curves start at 0.5 km.*

# 4. From heard aircraft to recording time

With the hit chance $p_i = P(\text{hit} \mid d_i, v_i)$ we can judge a place from ADS-B tracks alone, without audio.
To keep place, background noise and flight corridors fixed, we use 20 days (07:00–21:00) of tracks at the NYC camera:
5,563 passes within 5 km, about 20 per hour (84 % jets). Keeping each pass with chance $p_i$ (thinning) gives a
stream of **usable flybys** with rate $\lambda(t) = \sum p_i$: on average **4.4 per hour**.

All counts below come from the archive and these chances, not from audio.

**Recording time.** Our working hypothesis is that usable flybys arrive at a constant rate through the day,
$\lambda = 4.4$ per hour, as a Poisson process. A recording of $d$ minutes then expects $M = \lambda d$ usable flybys,
and
$$P(\ge 1) = 1 - e^{-M}, \qquad P(\ge 2) = 1 - e^{-M}(1 + M).$$

| Goal | Recording length needed |
|:--|:--|
| 80 % chance of ≥ 1 usable flyby | 22 min |
| 80 % chance of ≥ 2 usable flybys | 41 min |

*Table 3. Recording length needed at a constant rate of 4.4 usable flybys per hour.*

Leaving one day out at a time, for clips from random start times:

| Clip | P(≥ 2 usable): observed / predicted |
|:--|:--|
| 10 min | 0.18 / 0.17 |
| 30 min | 0.59 / 0.65 |
| 60 min | 0.83 / 0.93 |

*Table 4. Check on held-out days at the NYC camera.*

The constant rate fits short clips well but is optimistic for long ones, because real traffic has quiet stretches.

# 5. Verifying a claimed time and place

Usable flybys tell us how much evidence the sky supplies; verification turns a clip's pass scores into a yes or
no. Each pass score is standardised within its hour and aircraft class and summed into a **clip score** $S$. A
logistic regression of true claims against the same clips at 24 shifted clocks turns $S$ and the number of passes
$n$ into one number $\Lambda$ (how much more likely the scores are under the true claim than under a wrong clock),
and we support a claim when $\Lambda$ passes a cut-off set to 5 % false support (details in the Appendix). Scoring
the clip as a whole matters: treating passes as independent counted the same noise several times and let a nominal
5 % cut-off confirm 27.7 % of wrong-clock NYC hours.

**Verification across clip lengths.** Model and 5 % cut-off are fitted leaving one stream or site out:

| Held-out recordings | 5 min | 10 min | 30 min | 60 min |
|:--|:--|:--|:--|:--|
| true claims supported, NYC | 36 % | 51 % | 75 % | 91 % |
| true claims supported, A2O | 20 % | 33 % | 59 % | 69 % |
| wrong claims supported (clock off 2.5–15 min) | 5.0 % | 5.0 % | 5.2–5.3 % | 5.4 % |

*Table 5. Clip score, leaving one NYC stream / A2O site out (from 2,196 / 1,344 five-minute to
183 / 112 one-hour clips; a clip with no pass is never supported).*

- **Calibration holds:** false support stays at 5.0–5.4 % on unseen recordings at every clip length.
- **Five minutes is rarely enough:** support climbs from 5 to 60 minutes as usable flybys accumulate (Fig. 2).
- **Hour edges:** each hour is scored alone, so shifted curves that run past its edge fail more often (34 % vs. 3.6 %
  near edges); results hold on the middle 30 minutes, where no shifted curve leaves the audio (Appendix).

![](figures/fig_cliplength_lr.png){width=68%}

*Figure 2. True claims supported by clip length at 5 % false support (95 % bootstrap intervals over streams/sites).*

**How many usable flybys confirm a clip?** Summing the §3 hit chances over a clip's archived passes gives its
expected hits, which links §4 to §5. On the 3,843 NYC clips of 5–60 minutes, expected hits predict support by
$\Lambda$ far better than clip length (held-out log-likelihood −2,159 vs. −2,488 for length and −2,680 for a
constant). About 1.2 expected hits give an even chance of support, and 2.8 give 80 %. This closes the chain: at 4.4 usable flybys per hour, the 41-minute recording of §4 (80 % chance of at least 2) expects $M = 3.0$ usable flybys, almost exactly the 2.8 expected hits that give an 80 % chance of verification. The fit is accurate below 3
expected hits (88 % of clips) and slightly optimistic above (89 % predicted vs. 83 % observed at 3–6 hits). A2O is
not included because the §3 hit model is NYC only.

![](figures/fig_decision_lr_nyc_speed.png){width=68%}

*Figure 3. NYC clips supported by $\Lambda$ against expected hits from the archive (95 % bootstrap intervals over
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

*Table 6. Wrong places, heard-passes-only evidence.*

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

**Not in the core model.** The usable-flyby rate is not really constant: it rises through the day (about 3 per
hour at 07:00 to 7 at 16:00), is about 0.6 times lower on weekends, and varies by about ±30 % from day to day.
A next step is to let the recording time depend on when the clip starts.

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

**The clip score model.** With $S$ the sum of standardised scores (each floored at −3),
$$\log \Lambda(S, n) = \beta_0 + \beta_1 \frac{S}{\sqrt{n}} + \beta_2 \log(1+n).$$

**The 1/24 weight.** Each clip gives one true claim and 24 wrong ones. Logistic regression estimates
$$\log \frac{P(\text{true} \mid x)}{P(\text{wrong} \mid x)} = \log \Lambda(x) + \log \frac{\pi_{\text{true}}}{\pi_{\text{wrong}}}, \quad x = (S, n).$$
Weighting each wrong claim by 1/24 makes both classes equally heavy, so the prior term vanishes and the log-odds is
$\log \Lambda(S, n)$.

**The features.** Under independence $S$ spreads like $\sqrt{n}$, so $S/\sqrt{n}$ puts clips of different sizes on
one scale; $\log(1+n)$ lets the baseline shift with $n$. Linear log-odds in $S/\sqrt{n}$ is enough to set a 5 %
cut-off, but its tail calibration (e.g. a quadratic term) will be checked before $\Lambda$ feeds a cost-based
threshold.
