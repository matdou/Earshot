# Ablation: per-aircraft clock offset

**Update (benchmark, `scripts/bench_detection.py`, `results/bench/`): propellers are the exception.** On the standard
benchmark (6 NYC streams, 113 A2O hours at exact sensor positions), removing the offset costs propellers 2 points in
NYC and 6 points in A2O. One constant shift for all propellers recovers part of it, but its best value differs by site
(A2O +1..+3 s, NYC 0..+1 s): that is a recording clock error, now corrected for A2O (+2 s, `scripts/a2o_clock.py`,
`results/a2o_clock/`). After that correction a residual gap remains (v2 without offset 70.9 % vs v1 75.7 %), and a
+-2 s search per propeller closes it (74.8 % A2O, 72.3 % NYC vs 70.2 % for v1): small aircraft's ADS-B timing varies
from one aircraft to the next. With per-recording A2O clocks (leave one hour out), propellers +-2 / +-3 / +-4 s: A2O 72.8 / 73.8 / 76.7 %, NYC 72.3 /
71.3 / 70.2 % (2-4 passes either way, within noise). Decision: no offset for jets and helicopters; propellers keep
the v1 search of +-4 s.


**Decision: the contrast detector tests each aircraft at the stream clock, with no per-aircraft offset (0 s).** The
clock itself is found once per recording (one offset shared by every aircraft), not per aircraft.

## What the offset was
Each aircraft's predicted Doppler curve could slide in time by up to ±4 s (later ±1 s, in 0.5 s steps) on top of the
stream clock, and the best slide was kept. The idea was that a transponder may report late, or the clock may be a
little off. We never looked for such delays specifically; the question here is only whether the freedom helps.

## Why it does not help
A slide is kept because it maximises the score, so it helps noise as much as signal. The aircraft that need a large
slide to be "heard" are mostly outliers: a horizontal line, broadband noise, or another sound that the curve reaches
only after sliding. Real detections sit at 0 to ±0.5 s. The threshold (95 % of wrong moments) is computed with the
same freedom, so a wider slide also raises the threshold, which costs the faint real aircraft.

## Evidence

### 1. All 20 NYC streams (2,732 close low passes, true position; `results/youtube_nyc20/ablation_contrast.json`)
| Offset | Heard | False-alarm rate at ±2 h | Above chance |
|---|---|---|---|
| ±4 s | 748 | 4.9 % | 613 |
| **0 s** | **783** | 5.2 % | **640** |

Jets gain the most: 318 heard / 225 above chance with 0 s, against 285 / 196 with ±4 s.
The false-detection study (`youtube_nyc_falsedet.py`, thresholds re-fitted on the wrong moments) gives the same
picture: ±1 s 789 heard / 648 above chance, 0 s 769 / 636. ±1 s and 0 s are about equal; ±4 s is worse.

### 2. One stream labelled by eye (81zx, hours 6-7, 37 aircraft: 19 visible, 18 not; `youtube_nyc_confusion.py`, `youtube_nyc_clockscan.py`)
| Offset | TP | FN | FP | TN |
|---|---|---|---|---|
| ±4 s | 14 | 5 | 0 | 18 |
| ±1 s | 15 | 4 | 0 | 18 |
| 0 s (clock scanned once for the stream) | 13 | 6 | 2 | 16 |

- With ±4 s, the slides kept by visible aircraft are -1 to +0.5 s. The exceptions are the doubtful ones: one at +4 s
  ("only the left half fits") and one at -2.5 s ("curves too low"). Aircraft that are not visible pick slides spread
  evenly over ±4 s, which is what noise does.
- On a wrong time and place, 3 of the 4 false detections were rotors sitting on a horizontal line. The strongest one
  (z = 22.9) was heard only through a +4 s slide.
- 0 s and ±1 s differ by two aircraft, within the noise of 37 labels. (The 0 s matching keeps one pass per aircraft
  and hour, so these counts are ±1.)

### 3. Searching position and time, 0 s offset (`youtube_nyc_jointscan.py`)
On 81zx, a ±1 km × ±10 s grid lands on the building (0 m) at clock 0 s with 103 aircraft heard. The second best is 92
(220 m away, -2 s: the same hill). With the ADS-B one hour late, the best of the whole grid is only 31.
On all 19 other streams, the best score at the right time is above the best score one hour off (19 of 19). The best
point is within 200 m of the building on 13 of them (coarse 200 m grid, ±5 s). The streams that miss the building or
hit the edge of the clock window are the weak ones (fewer than 10 aircraft) and the five with a clock already known to
be 5-8 s off (oViq, HYJZ, i5YO, BL8Y, YmNC).

## What changes
- `earshot/contrast.py`: default clock slack 0 (a single shift of 0 s). Thresholds are recomputed with the same
  setting, as before.
- The stream clock is searched once, for all aircraft together (as `youtube_nyc_clockscan.py` does), instead of a slide
  per aircraft.
- If late transponders turn out to matter, they should be studied directly. They should not be absorbed by a free
  slide on every aircraft.
