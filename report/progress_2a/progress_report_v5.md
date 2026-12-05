---
title: "Can aircraft sounds confirm where and when audio was recorded?"
subtitle: "Progress report, ORCS E4200"
author: "Mathis Doutre · Jules Charrier · Pauline Arrighi"
date: "December 5, 2026"
---

# 1. The idea

Someone sends a reviewer an audio clip and claims: *recorded here, starting at this time*. Can the sky check that
claim? Aircraft broadcast their position every few seconds in public flight tracks. As a plane flies past a
microphone, the pitch of its engine drops (the Doppler effect), so the tracks tell us which pitch curves the clip
should contain, and when.

We are building this as a three-step chain:

1. **Which aircraft does a microphone hear?** Learn it from real recordings matched to flight tracks.
2. **How long must we record?** Apply that to a place's flight tracks to count the aircraft we can expect to hear.
3. **Does the clip match the claim?** Accept a claim only when the sounds fit the claimed time and place.

**What changed since the pitch.** We now assume the claimed start time is known to a few seconds: searching for an
unknown start never worked on real audio. And real recordings need tens of minutes, where our first tests on
simulated audio needed only a few, so "how long must we record?" became a central question.

**Data.**

| Source | What it gives | Size |
|:--|:--|:--|
| ADS-B flight archive (adsb.lol) | position and speed of each aircraft, every few seconds | all our days |
| New York City webcam | outdoor audio at one known building | 20 recordings, 183 h |
| Australian Acoustic Observatory | field recorders with exact places and GPS clocks | 13 sites, 112 h |

*Table 1. Data sources.*

A **pass** is one aircraft at its closest point to the microphone, within 5 km.

# 2. Which aircraft does a microphone hear?

For each pass we measure how clearly its predicted pitch curve stands out in the audio. A pass is **heard** when it
stands out much more than the same aircraft does at a wrong time. In New York, 23 % of passes are heard.

We modelled the chance of hearing a pass from its slant distance $d$ at closest approach and its ground speed $v$
(logistic regression):
$$\text{logit}\, P(\text{heard}) = \beta_0 + \beta_d \log\frac{d}{1\text{ km}} + \beta_v \frac{v}{100\text{ m/s}}.$$

| Parameter | Meaning | Estimate | Odds ratio | 95 % interval |
|:--|:--|:--|:--|:--|
| $\beta_0$ | log-odds of hearing a pass at 1 km, before speed | 0.68 | 1.98 | 0.32 to 1.16 |
| $\beta_d$ | effect of distance (per ×2.7 farther) | −1.34 | 0.26 | −1.62 to −1.06 |
| $\beta_v$ | effect of speed (per 100 m/s) | −1.20 | 0.30 | −1.62 to −0.86 |

*Table 2. Chance of hearing a pass, New York (intervals by resampling the 20 recordings).*

- **Distance:** each time the distance is multiplied by 2.7, the odds of hearing it are divided by about 4.
- **Speed:** each extra 100 m/s divides the odds by about 3. A fast plane crosses quickly and leaves a short pitch
  curve.

**Aircraft type adds nothing once speed is known.** Jets are heard less often because they are fast (about twice
the speed of propeller planes and helicopters), not because they are jets.

**Hearing also changes from day to day**, probably with weather and background noise: on a good day the odds of
hearing a pass are about 3 times higher than usual, on a bad day about 3 times lower. Using the first hour of a
recording to learn the day's level improves the predictions on the rest of it.

![](figures/fig_nyc_hit_logit.png){width=66%}

*Figure 1. Chance of hearing a pass against distance, at the typical speed of each aircraft type (lines), with what
we observed (dots). Distance includes altitude, so very few passes are closer than 0.5 km.*

# 3. How long must we record?

Giving each pass in the flight tracks its chance of being heard tells us how many aircraft we can expect to hear at
a place, without any audio. At the New York camera, about 20 aircraft pass per hour, and about **4.4 per hour** are
heard well enough to use. We call these **usable flybys**.

For now we assume they arrive at a constant rate through the day, at random (a Poisson process). A recording of
length $d$ then expects $M = 4.4 \times d$ usable flybys (with $d$ in hours), and the chance of at least 2 is
$1 - e^{-M}(1 + M)$.

| Goal | Recording length |
|:--|:--|
| 80 % chance of at least 1 usable flyby | 22 min |
| 80 % chance of at least 2 usable flybys | 41 min |

*Table 3. Recording length needed at the New York camera.*

We checked this on days the model did not see. For the chance of at least 2 usable flybys, it predicts 0.17, 0.65
and 0.93 for 10, 30 and 60-minute clips, against 0.18, 0.59 and 0.83 observed. It is right for short clips and a
bit optimistic for long ones, because real traffic has quiet stretches.

**Check on real detections.** We also measured waiting times directly on the 1,326 aircraft detected in the New
York audio. Arrivals are not Poisson: a quiet day stays quiet, so the chance of a detection does not stay constant
as we wait. A model where each recording day has its own rate (exponential-gamma, or Pareto II) fits much better
than a constant rate (Fig. 2). It gives an 80 % chance of a second detection after **42 minutes** (95 % interval 29
to 67), in line with the 41 minutes predicted above from the flight tracks.

![](figures/fig_nyc_detected_wait.png){width=60%}

*Figure 2. Share of New York recordings still waiting for a first detection: observed, constant rate
(exponential) and a rate that varies by day (Pareto II).*

# 4. Does the clip match the claim?

**Wrong times.** We score the clip at the claimed time and at 24 wrong times (the clock shifted by 2.5 to 15
minutes). We accept the claim when the claimed time scores clearly better. "Clearly better" is set so that a wrong
time is accepted only 5 % of the time. Every result below is tested on recordings the method never saw.

Our first try did not work. We treated each aircraft as independent evidence and multiplied their likelihood ratios
(naive Bayes). But aircraft in the same clip are not independent: they share background noise, and one plane's
harmonics show up several times, so the same evidence was counted more than once. With a cut-off meant to accept 5 %
of wrong clocks, it accepted 28 % of them. So we now score the clip as a whole.

| Clip length | 5 min | 10 min | 30 min | 60 min |
|:--|:--|:--|:--|:--|
| right time accepted, New York | 36 % | 51 % | 75 % | 91 % |
| right time accepted, Australia | 20 % | 33 % | 59 % | 69 % |
| wrong time accepted | 5.0 % | 5.0 % | 5.2 % | 5.4 % |

*Table 4. Accepting claims about time.*

![](figures/fig_cliplength_lr.png){width=66%}

*Figure 3. Right-time claims accepted by clip length, with 95 % intervals.*

**The chain fits together.** What decides whether a clip is accepted is how many aircraft we expect to hear in it.
About 3 expected usable flybys give an 80 % chance of acceptance. That is what the 41-minute recording of
Section 3 provides ($M = 4.4 \times 41/60 = 3.0$).

**Wrong places.** At the right time, we moved the claimed place 1 km and 3 km away. Here we count only aircraft that
were clearly heard.

| Claimed place | right place | 1 km away | 3 km away |
|:--|:--|:--|:--|
| accepted (one-hour clips) | 97 % | 30 % | 8 % |

*Table 5. Accepting claims about place (busiest New York recordings).*

A plane is heard along a wide corridor, so the method is much sharper on time than on place.

# 5. Where we are and what's next

| Expected at the pitch | Found so far |
|:--|:--|
| False confirmations can be held under 5 % | **Held**: 5.0 to 5.4 % on unseen recordings |
| Aircraft type matters for hearing | **Not held**: distance and speed are enough |
| A few minutes of audio are enough | **Not held**: about 40 minutes for a good chance |
| The method also checks the place | **Not yet**: a place 1 km away is accepted 30 % of the time |

*Table 6. What held and what did not.*

**What does not work yet.** Telling places apart: a place 1 km away is still accepted 30 % of the time. We think
we know why. A Doppler curve starts almost as a flat line (the plane approaching) and ends almost as a flat line
(the plane leaving). Those two lines depend only on the plane's speed, not on where the microphone is: seen from any
nearby spot, the plane comes in and goes out at nearly the same speed. Only the centre of the curve, where the pitch
drops, depends on the position. Our score adds up brightness along the whole curve, so most of it comes from the two
flat parts, which look the same from a wrong place.

**Data is our biggest limit.** Good recordings are rare: they must be outdoors, with an exact place and an accurate
clock. Sections 2 and 3 rest on one camera in New York, and the Australian sites hear few aircraft.

**Next steps.**

1. **Better on place (our main focus next).** Score only the brightness at the centre of the Doppler curve, where
   the pitch drops, since that is the part that depends on the position. A first try, requiring the curve to slope
   rather than stay flat, only cut wrong-place detections from 9.3 % to 8.8 %, so this needs more work. Then test against more kinds of wrong
   claims: small clock errors, nearby places, wrong days.
2. **More good data.** We plan to spend time finding more recordings with a known place and
   an accurate clock, so we can fit the hearing model and the recording time at many sites, not just one camera.
3. **Recording time by hour.** Traffic is not really constant: it rises from about 3 usable flybys per hour at
   07:00 to 7 at 16:00, drops on weekends, and varies by about ±30 % from day to day. The recording time should
   depend on when the clip starts.
