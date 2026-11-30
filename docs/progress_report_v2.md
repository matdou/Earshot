# Progress report (Stage 2a): verifying where and when a recording was made from the aircraft heard in it

ORCS E4200, Columbia University. Mathis Doutre, Jules Charrier, Pauline Arrighi. Draft v2 (to be moved to LaTeX).
Every number cites the repository file it comes from (paths relative to the repository root).

## 1. Question and hypotheses

A recording comes with a claim: place x and start time t. Public flight tracks (ADS-B) list every transponder-equipped
aircraft that passed. The question of the proposal stands: can the aircraft heard in the audio turn this into a
calibrated decision? The decision is *supported*, *contradicted* or *inconclusive*, and false claims must be
confirmed at most 5 % of the time.

- **H0:** the recording was not made at (x, t). Any match between audio and flight tracks is chance.
- **H1:** the recording was made at (x, t). Each passing aircraft is detected with a probability that depends on its
  type and distance.

The second question of the proposal also stands: how long must a recording be for a conclusive answer?

## 2. Data

- **Audio.**
  - 20 YouTube streams of one New York railcam, 186 h in total. All 20 come from the same camera, whose building is
    known. For questions about place, this is **one site**, observed on 20 days.
  - 14 Eclipse Soundscapes sites (4 h each).
  - 6 sites of the Australian Acoustic Observatory (A2O, GPS clocks), held out for later.
- **Flight tracks.** ADS-B archives (adsb.lol).
- **Sampling from ADS-B, not from audio.** Every aircraft passing within 1.5 km (slant) and below 1.5 km of altitude
  is a trial i. The trials are then labelled detected or not. Selecting only audible flybys would force
  P(detected) = 1.
- **Nesting.** The data are nested: site, then day, then hour, then pass. Passes on one day share weather and traffic,
  so they are not independent (Section 3).
- **Labels.**
  - Detected (Y_i = 1) means the Doppler test fires: the predicted pitch curve stands out from the neighbouring
    frequencies, with z above a threshold set at 5 % false alarms on wrong clocks of the same stream.
  - Y is therefore a noisy measurement of "audible". One of us labelled 44 passes of one stream by eye. Against
    these labels the detector catches 15 of 19 visible passes (sensitivity 79 %) and fires on 0 of 18 invisible ones.
    The 4 misses are faint distant jets (`results/youtube_nyc20/confusion_81zx.json`,
    slack_1s).

## 3. Exploratory analysis

- **Passes per hour are overdispersed** (`docs/figures/numbers.json`, counts).
  - Over 185 stream-hours the mean is 14.8 and the variance 116.4 (dispersion 7.9). A negative binomial beats a
    Poisson (likelihood ratio 936).
  - A Poisson with one rate per stream fits better still (log-likelihood -603 vs -678). The extra variance is
    between days.
- **Detection vs distance and type (Figure 1;** `docs/figures/numbers.json`, heard).
  - At the true place and time, 75 % of propeller passes are detected, 58 % of helicopter passes and 19 % of jet
    passes.
  - At clocks shifted by +-2 h, about 5 % are detected.
  - Detection falls with distance.

![Figure 1. Share of passes detected vs slant distance, by class (20 NYC streams).](figures/fig_heard_vs_distance.png)

## 4. Models

**Detection model.** logit p_i = b_class + b_dist log d_i, fitted at the true place and time
(`docs/figures/numbers.json`, logistic).

| Term | Estimate (log-odds) | SE |
|---|---|---|
| propeller vs jet | +2.68 | 0.31 |
| helicopter vs jet | +1.88 | 0.27 |
| log slant distance (km) | -0.74 | 0.24 |
| altitude (km), when added | +0.36 | 0.36 |

Altitude adds nothing once slant distance is known. Fitted leave-one-stream-out, the model is well calibrated when
pooled (Figure 2). Per stream, however, the predicted number of detections misses the observed number by up to ±25 %
on some days: 97 observed vs 73 predicted on one stream, 35 vs 51 on another (`results/youtube_nyc20/llr_check.json`,
streams). This is a day effect. The planned model adds random effects, logit p = b_class + b_dist log d + v_day
(+ u_site once there are several sites).

![Figure 2. Calibration of the detection model, leave one stream out.](figures/fig_calibration.png)

**Count model.** Passes per hour are negative binomial, with a rate per site and day (Section 3).

**Decision: likelihood-ratio test with an empirical null.** Under H1, Y_i ~ Bernoulli(p_i). Under H0,
Y_i ~ Bernoulli(a), where a is the chance rate measured on the same recording at wrong clocks (about 5 % here).
The score of a claim is

  Λ = Σ_i [ Y_i log(p_i / a) + (1 − Y_i) log((1 − p_i) / (1 − a)) ].

- A detected pass adds evidence for the claim.
- A missed pass subtracts, a lot when p_i was high: a propeller plane 300 m away with no trace in the audio is
  strong evidence against the claim. A missed jet 1.4 km away (p ≈ 0.2) costs almost nothing.
- The simpler reference statistic, the **count** N = Σ Y_i, ignores misses.
- The thresholds for *supported* and *contradicted* come from Λ computed at wrong clocks (and places) with the same
  search. This is a permutation null.

## 5. Calibration and validation

**Finding the clock (one site, 20 days).** For each stream we scan one clock offset for all aircraft over ±30 min
in 0.5 s steps, with the detection model fitted on the other 19 streams (`results/youtube_nyc20/llr_summary.json`).

- With Λ, the true clock beats every offset at least 60 s away on 18 of 20 streams. At the true clock Λ is large
  (+18 to +161); at the best wrong offset it is negative on 17 streams. Missed passes now count against wrong clocks.
- The count also finds 18 of 20, but with smaller margins. On one stream (11 detections) the count separates only
  weakly (11 vs 8), while Λ separates clearly (+18 vs +3).
- The two failures are the two streams with the fewest aircraft (4 and 7 detections). Both scores fail there.
  - On the first, Λ is at most +3.9 within ±30 min, at -3 s, and -1.6 near 0 s: far below the 1-hour threshold of
    8.6 below. The answer is *inconclusive*, not *contradicted*.
  - On the second, Λ is +5.2 near the true clock, against +7.8 at a wrong one.
  - Both are a lack of data, not a defect of Λ (`results/youtube_nyc20/llr_check.json`).

**Searching costs evidence.** At a fixed wrong hypothesis, about 5 % of passes are detected. At the best of 441 wrong
positions one hour off, 21 % are. Selecting the best hypothesis selects coincidences (look-elsewhere effect). The
decision threshold must therefore be the null distribution of the **maximum** of Λ under the same search. We measure
it directly: the 95th percentile of max Λ over wrong offsets is 8.6 for 1-hour windows and 5.9 for 4-hour windows
(`results/youtube_nyc20/llr_check.json`, threshold).

**Place.** Adding the 20 streams' position maps (50 m grid, ±400 m, count score), the best point is 158 m from the
building, west-north-west (`results/youtube_nyc20/pooled_position.json`). The building scores 2 % below the best
point. Left-one-stream-out, the pooled estimate stays within 100-158 m. The westward offset is systematic: either the
microphone sits west of the building we took as truth, or the model has a geometric bias. Single streams land at a
median of 150 m.

**Out of site (next).** All of the above uses one site. Detection depends on the site (city noise, mostly jets in New
York; small planes at rural sites), so the model must be tested elsewhere. **We contacted the Australian Acoustic
Observatory, which shared the exact coordinates (5-10 m) of 24 sensors at 6 sites.** The public positions are offset
by about 150 m. These sites, with GPS clocks, are our out-of-distribution test set: leave one site out.

## 6. Duration

**Measured (Figure 3).** We cut each stream into windows of 1 to 10 consecutive hours. A window "finds" the clock
when its best offset is within 2 s of the stream's clock and beats every offset at least 60 s away
(`results/youtube_nyc20/llr_check.json`, curves; 95 % intervals by resampling streams, not windows).

| Length | 1 h | 2 h | 3 h | 4 h | 6 h | 8 h |
|---|---|---|---|---|---|---|
| windows (streams) | 186 (20) | 166 (20) | 146 (20) | 126 (20) | 86 (20) | 46 (19) |
| count | 0.42 | 0.57 | 0.70 | 0.78 | 0.85 | 0.96 |
| Λ | 0.52 | 0.66 | 0.74 | 0.78 | 0.81 | 0.91 |
| Λ − count, 95 % CI | [+.04, +.14] | [+.03, +.15] | [−.01, +.10] | [−.05, +.05] | [−.12, +.02] | [−.16, +.04] |

- **Λ gains for short recordings, 1-2 h,** where evidence is scarce. The interval excludes 0.
- **The apparent loss at 6-8 h is not significant,** and it comes from the criterion:
  - with a ±5 s tolerance it disappears (8 h: count 0.96, Λ 0.98);
  - against a reference clock common to both scores (16 streams where they agree within 1 s), it shrinks to
    -0.03 to -0.04, with intervals including 0.
- The windows overlap and come from 20 streams of one site. Long windows rest on few streams (8 h: 19 streams,
  46 windows).

![Figure 3. Share of windows whose clock is found, vs recording length (count and Λ).](figures/fig_duration_llr.png)

**Predicted.** Under H1, one pass contributes on average KL(p_i‖a) nats to Λ. A propeller pass at 1 km (p = 0.76)
gives about 1.7 nats; a jet pass at 1 km (p = 0.21) about 0.16. One close propeller pass is worth about ten jet
passes. Summed over passes, the median stream gains 8.8 nats per hour (`results/youtube_nyc20/llr_check.json`,
kl_per_hour). The measured 1-hour threshold is 8.6 nats. So the model predicts that a typical stream reaches the
threshold in about one hour, about half of the time. We measured 0.52 at 1 hour. Predicted lengths for other sites
follow from their pass rates and class mix (count model × KL).

## 7. Limitations

- **One urban site so far.** The 20 streams share a camera: place results rest on one site, and the model's
  transfer to other sites is untested (next: A2O with exact coordinates).
- **Day effects.** Detection varies between days (±25 % in predicted vs observed detections), so passes are not
  independent. Standard errors that treat them as independent are too small. A mixed model is planned.
- **Detector-defined labels.** p models "the detector fires", not "a person can hear it". The hand labels (44 passes)
  measure the gap.
- **Aircraft without ADS-B** (no transponder, military, out of range) are ignored. This is safe, since they cannot
  make a false claim look true, but it wastes evidence: a strong Doppler line that no tracked aircraft explains
  should count against the claim. Future work.
- **Busy sites come out inconclusive.** At an airport, tones are everywhere, so the chance rate a measured at wrong
  clocks is high, log(p/a) shrinks, and Λ stays small. The method then answers *inconclusive*. That is the honest
  answer, and it is what calibrating on the recording buys: a fixed tolerance (±5 s in [1]) would confirm almost
  anything there. The method can fail by saying "I don't know", not by confirming a false claim.
- **Few low aircraft outside cities.** The busiest A2O site sees about 4 close passes per daytime hour. Long
  recordings will be needed there.

## Appendix: engineering choices

- **Per-aircraft clock offset removed.** A ±4 s slide per aircraft, as in [1], gave fewer detections above chance
  than none (613 vs 640, 20 streams). One clock per recording instead (`docs/ablation_offset.md`). The clock scan also
  found real stream clock errors (5 s to 108 s).
- **Only tonal Doppler lines count.** Broadband loudness produced flat 60 s "detections" unrelated to aircraft.
- **Search grids.** Coarse to fine (200 m then 50 m, 0.5 s clock steps), compiled code on 4 cores.
- **Synthetic check.** On recordings rendered from real tracks, false claims were supported 3 % of the time
  (9 of 300) and true claims verified 10 of 10. Eclipse Soundscapes: 5 of 14 sites placed, 4 within 500 m
  (`README.md`).

## References
[1] Colsto (2026). *I discovered a sound that leaks your exact location (and it's everywhere)*. YouTube.
