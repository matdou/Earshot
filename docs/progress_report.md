# Progress report (Stage 2a): verifying where and when a recording was made from the aircraft heard in it

ORCS E4200, Columbia University. Mathis Doutre, Jules Charrier, Pauline Arrighi. Draft, to be moved to LaTeX.
Every number traces to a file in the repository. Figures: `docs/figures/`, made by `scripts/report_figures.py`.

## 1. Research questions: what changed

The proposal asked whether public flight tracks (ADS-B) can turn background aircraft noise into a calibrated decision:
*supported*, *contradicted* or *inconclusive*, with the rate of false confirmations kept under a cap. It also asked how
long a recording must be. Both questions stand. We sharpened them in three ways.

1. **Two tasks, one score.** *Verify* checks a claimed place and time. *Locate* finds the place within a few km when
   the time is known. Both rank the claim against wrong times and places scored on the same recording.
2. **The unit of evidence is a tonal Doppler line.** A flyby counts as "heard" only when its predicted Doppler curve
   (pitch falling as the aircraft passes) stands out from the neighbouring frequencies. Broadband loudness is
   excluded: by eye, its "detections" were flat 60 s blocks unrelated to the aircraft.
3. **Calibration happens on the recording itself.** Prior work (Colsto's Oyster Bay video [1] and its reproductions)
   uses fixed tolerances: a +-5 s window, a hand-set radius, a sweep over timing and pitch. We replace each of these
   with a threshold measured on the same recording at wrong times.

## 2. Methods: what changed

**Sample.** The sample comes from ADS-B, not from what is audible. Every aircraft that passes within 1.5 km (slant)
and below 1.5 km of altitude is a trial, and is then labelled heard or not heard. Selecting only visible flybys would
force P(heard) = 1.

**Per-flyby test.** For each pass we predict the Doppler curve at the claimed place and time. The statistic z is the
standardised contrast between the power on the curve and the power in the bands beside it, maximised over the
engine's unknown base pitch. The threshold is the 95th percentile of z for the same class (jet, propeller,
helicopter) at wrong moments of the same stream, so each pass has a 5 % false-alarm rate by construction. This is a
permutation-style null: an A/B comparison between the claimed clock and shifted clocks.

**Claim-level decision.** The number of aircraft heard is a count. Under a wrong claim it should follow the chance
rate measured on that recording. The p-value is the rank of the claim among wrong clocks (or places) scored the same
way.

**What we learned about searching.** Taking the best of many hypotheses inflates chance. On one stream, the per-pass
rate is 5 % at a fixed wrong clock, but **21 %** at the best of 441 wrong positions one hour off. This is the
multiple-comparisons (look-elsewhere) problem. When the place or time is searched, the threshold must therefore be set
on the claim's maximum score, not pass by pass.

**Ablation: no per-aircraft time offset.** Following [1], our test let each aircraft's curve slide by up to +-4 s.
Over 20 streams (2,732 passes), removing the slide gives more detections above chance (640 vs 613). On one stream
labelled by eye, the slides kept by visible aircraft are within 1 s. The large slides serve doubtful or false matches,
such as a helicopter "heard" on a horizontal line only through a +4 s slide. We now fit **one clock per recording**
instead (details: `docs/ablation_offset.md`).

**Labels and confusion tables.** One of us labelled 44 passes of one stream by eye (visible / not visible / unsure).
At the true place and time, with a +-1 s offset, the detector gives TP 15, FN 4, FP 0, TN 18. The four misses are
faint distant jets.

## 3. Preliminary results

**Data.** 20 YouTube streams of one New York railcam (186 h, camera building known), 14 Eclipse Soundscapes sites
(4 h each), 6 sites of the Australian Acoustic Observatory (A2O, GPS clocks) and synthetic recordings rendered from
real flight tracks. ADS-B comes from adsb.lol.

**Who is heard (Figure 1).** At the true place and time, 75 % of propeller passes, 58 % of helicopter passes and 19 %
of jet passes are heard, against about 5 % at clocks shifted by +-2 h. Detection falls with slant distance. A
logistic fit on log distance gives 76 % / 58 % / 21 % at 1 km. Jets are often too high-pitched or masked by city
noise. This is the "probability a plane is heard" model of the proposal. With class, log slant distance and altitude
together (logistic regression, 2,707 passes), class dominates: propeller +2.68 (SE 0.31) and helicopter +1.88 (0.27)
log-odds over jets. Distance lowers the odds (-0.74 per log km, SE 0.24). Altitude adds nothing once slant distance is
known (+0.36, SE 0.36).

![Figure 1](figures/fig_heard_vs_distance.png)

**The clock is identifiable (Figure 2).** At the camera, we apply one clock offset to every aircraft and scan it over
+-3 h in 0.5 s steps. The number of aircraft heard over 10 h peaks at -0.5 s (102), against at most 34 anywhere else
(mean 14). Over the 20 streams, the peak is clear on 18. The two failures have only 4 and 7 aircraft. The scan also
measured real clock errors of the streams (5 s to 16 s, and 108 s on one) that a +-4 s per-aircraft slide could not
have absorbed.

**How long must a recording be (Figure 3).** We cut each stream into windows of 1 to 10 consecutive hours and ask
whether the window alone finds the stream's clock (best offset within 2 s of it, and above every offset at least 60 s
away). One hour finds it 42 % of the time, 4 hours 77 %, 8 hours 96 %. This is the proposal's duration curve, measured
at one busy urban site. (The reference clock comes from the full stream, so the shorter windows share some of its
data: slightly optimistic.)

![Figure 3](figures/fig_duration.png)

![Figure 2](figures/fig_clock_scan.png)

**Place and time found by audio alone.** Searching position (+-800 m) and clock jointly, with no per-aircraft offset,
the best point at the right time beats the best point one hour off on 19 of 19 streams (e.g. 103 vs 31 on the
labelled stream). On 17 streams the best point is within 280 m of the camera (6 exactly on it, 200 m grid). All 20
streams come from the same camera, so this spread is the estimation error. Pooling the 20 streams on a 50 m grid is
running. *[result to add]*

**Verify on synthetic recordings.** On rendered recordings, false claims are supported 3 % of the time (9 of 300,
cap 5 %). True claims are verified 10 of 10. Eclipse Soundscapes: 5 of 14 sites placed, 4 of them within 500 m.

**Flyby counts are overdispersed.** Close low passes per stream-hour: mean 14.8, variance 116.4 (dispersion 7.9). A
negative binomial beats a Poisson by far (likelihood ratio 936). A Poisson with one rate per stream fits better still
(log-likelihood -603 vs -678). The excess variance is mostly between days (traffic, weather), not within a day. For
the duration question, rates must be estimated per site and day, not pooled.

## 4. Current barriers

- **Few low aircraft outside cities.** At the busiest A2O site, 4 close passes per daytime hour; most sites see almost
  none. Long recordings are needed. This is the proposal's duration question, now with measured rates.
- **Noisy ground truth.** Public positions of acoustic sites are deliberately offset, and webcam clocks are off by
  seconds to minutes. **We contacted the Australian Acoustic Observatory; they agreed to share the exact coordinates
  (5-10 m) of 24 sensors at 6 sites, which publish positions offset by about 150 m.** This gives exact ground truth
  on independent sites with GPS clocks.
- **Calibrating a search.** The per-pass threshold does not hold when the place or time is searched (Section 2). We
  will calibrate the decision on the maximum score over wrong clocks, with the same search effort.
- **Compute.** Each stream-hour of search is minutes of compiled code on 4 cores. We keep grids coarse first, then
  refine.

**Next steps.** Negative binomial counts per site and day, and the implied
waiting time to the n-th flyby; claim-level calibration of verify and locate; held-out evaluation on the A2O sites
with exact positions; the duration curve (probability of a conclusive answer vs recording length).

## References
[1] Colsto (2026). *I discovered a sound that leaks your exact location (and it's everywhere)*. YouTube.
