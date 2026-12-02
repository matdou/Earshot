# Earshot: detailed results (former README)

This was the project README until 2026-11-22. It is kept as the detailed, chronological account of the
method and results; the short newcomer README is now `../README.md`. Paths are relative to the repo root.

Find out where an outdoor recording was made, from the aircraft you can hear in it.

Aircraft broadcast their position every second (ADS-B), and the archives are public. A propeller plane or a
helicopter passing by leaves a falling tone in a recording (Doppler); a jet leaves a bump in loudness. For any
candidate place and start time, the archived flight tracks say which tones and bumps the recording should contain,
and when. Earshot scores how well the recording fits, and counts on the recording itself how often a wrong place
or a wrong time would fit as well.

## Goal

**Given a recording and the time it started, say whether it was made at a claimed place, or find the place inside
a box of a few kilometres, with a p-value measured on that recording, from public data only.**

| The pipeline must be | Meaning | Where it stands |
|---|---|---|
| honest | a false claim is supported at most 5 % of the time | 3 % (9 of 300 false claims, rendered recordings) |
| performant | true claims are supported, places are found | rendered: 10 of 10 true claims supported, 10 of 10 places found (median error 152 m); real: 5 of 14 public sites placed with four hours of audio |
| quick | minutes on a laptop | a 10 x 10 km search with its p-value takes 1 to 10 minutes on 4 cores (median 2.5); one place and start is scored in 0.14 s |
| data based | every number in the score is a distribution fitted on data, with its sample and its script | the five below |

Status: research prototype. It works on rendered recordings (real traffic, real background noise, simulated
aircraft sound) and, with hours of audio rather than minutes, on real public recordings.

## The two questions

```bash
python -m earshot verify recording.m4a day.parquet --lat 32.73 --lon -96.72 --time 2025-07-15T21:13:59Z
python -m earshot locate recording.m4a day.parquet --near 32.78 -96.80 --radius-km 5 --time 2025-07-15T21:13:59Z
```

- **verify**: the claimed place and time are scored, then 150 wrong times at that place and 150 wrong places at
  that time. p is the share that fit at least as well. Answers `SUPPORTED`, `CONTRADICTED` or `UNDETERMINED`.
- **locate**: every place of a grid over the box is scored and the best one refined; the same search is then run
  at 19 wrong start times. p is the share of wrong starts whose best place fits at least as well. Answers
  `LOCATED` or `NO MATCH`.

If the recording had nothing to do with the place and time, the claim would be one more draw from the pool of
wrong ones, so p is exact: a permutation test, with no fitted constant and no count of hypotheses. The smallest
p is 1 / (number of wrong ones + 1).

## The model: five distributions

The score of a place and start is a sum of log likelihood ratios, one per aircraft that the tracks put in range
(`earshot/locate.py` `full_score`, `earshot/evidence.py`). Each ratio is built from measured distributions:

| What | Law | Fitted on | Script |
|---|---|---|---|
| Is a propeller aircraft at distance r found? | logistic in log r: 0.92 up to 2 km, 0.47 at 4 km, 0.04 at 6 km | 110 rendered flybys | `scripts/fit_likelihoods.py` |
| Does a jet at distance r make a loudness peak? | logistic in log r: 0.83 up to 1 km, 0.45 at 2 km, 0.07 at 5 km | 272 rendered flybys | `scripts/fit_likelihoods.py` |
| How far is a heard flyby from its track time? | Laplace, scale 5.0 s (beats normal and Student t by AIC) | 29 real flybys | `scripts/timing_error_law.py` |
| How often does the test fire on a wrong flight? | binomial rate per distance band, exact 95 % upper limit, measured on the recording being scored (it varies by a factor 0.2 to 9 between recordings) | 600+ wrong hypotheses per recording | `earshot.locate.calibrate_chance`, `scripts/chance_by_recording.py` |
| How well does a wrong time or place fit? | empirical, by permutation on the recording | 19 to 300 wrong hypotheses per question | `earshot/cli.py` |

Two more describe where the method can work at all: how many propeller aircraft pass within 2.5 km of a place
per half hour (about 4 % of the US has at least one; `scripts/exposure_map.py`), and whether those counts are
Poisson (`scripts/flyby_dispersion.py`).

## Results

**Rendered recordings** (10 US regions, 30 minutes each, truth known).

- verify (`scripts/rank_eval.py --grade`, `results/rank_eval_grade/`): 10 of 10 true claims supported, each at
  the smallest p the test can give; 9 of 300 false claims supported (3 %; allowed 5 %).
- locate (`scripts/locate_eval.py`, `results/locate_eval/`): 10 of 10 located at the true start, 71 to 711 m
  from the truth (median 152 m, 9 of 10 within 350 m); at a wrong start, 9 of 10 answer `NO MATCH` and 1 is
  falsely located (p = 0.05, the rate the test allows). A search takes 1 to 10 minutes on 4 cores (median 2.5).

**Real public recordings** (Eclipse Soundscapes, AudioMoth recorders, 2024-04-08; `docs/data_science.md` 4.8).
Their coordinates are typed in by volunteers and can be kilometres off, so the test is internal: a recorder does
not move, and a place chosen from three hours must fit the fourth, which hears other flybys. All 14 sites of the
pilot, four hours each, a 10 x 10 km box around the reported coordinates. A site counts as placed when that holds
for at least three of its four hours (by luck: about 1 site in 2,000):

| Site | Heard | Best place of the four hours | The place chosen without an hour, ranked by that hour among 1,681 places |
|---|---|---|---|
| 912 | propeller aircraft | 100 m from the reported coordinates | best 0.1-0.6 %, three hours of four (four of four with the grid centred 1.5 km away) |
| 756 | propeller aircraft, jets | on the reported coordinates (to 250 m) | best 0.5-0.7 %, three hours of four |
| 917 | propeller aircraft | on the reported coordinates (to 250 m) | best 0.3-0.8 %, three hours of four |
| 910 | propeller aircraft, a helicopter | 500 m from the reported coordinates | best 0.1-0.3 %, three hours of four |
| 755 | jets | 2.25 km from the reported coordinates; the four leave-one-out places within 354 m | best 0.4-2.6 %, four hours of four |
| 921 | propeller aircraft, most of them missed | 250 m from the reported coordinates; not counted as placed | best 0.2 %, two hours of four |
| 8 others | little or nothing | not placed, and nothing claimed | hours do not confirm one another |

**More sites** (`scripts/eclipse_more.py`, `results/eclipse_more/`). The 98 other sites of the dataset were ranked
by propeller traffic within 3 km, from ADS-B alone, and the 20 busiest run the same way: 7 more placed. With
them, 292 real flybys at 13 sites (70 found) feed the search for the detection model
(`scripts/detection_models.py`, leave-one-site-out likelihood): distance and altitude carry it; aircraft type,
speed, background level and site effects add nothing measurable yet.

**A/B test of the detection law** (`scripts/ab_detection_law.py`, `results/ab_law/`). On 116 real flybys at six
of these sites the law fitted on rendered audio has log-likelihood -108.5; a logit in log r fitted on them has
-61.4 (0.62 at 1 km, 0.39 at 2 km, 0.12 at 6 km), and adding altitude -52.8 (`scripts/detection_models.py`).
Rerunning the 14 sites with the real law, each time fitted without the site under test: 6 sites placed against 5
(921 becomes the sixth), 24 hours of 56 confirmed against 21 (4 hours gained, 1 lost; sign test p = 0.38, so not
yet a proven gain). With altitude added (fitted the same way): the same 6 sites, 23 hours (3 gained, 1 lost), and
on rendered cases 2 of 120 false claims supported (4 with log r) but ames_ia lost by both real laws. The score
keeps the rendered law: neither real law is yet a clear gain.
Refitted on the 292 flybys and rerun on all 34 sites (`results/ab_law_alt292/`): 12 placed either way (3
gained: 921, 835, 861; 3 lost: 918, 53, 146; sign test p = 1), 51 hours against 53. Rendered cases: 10 of 10 true
hours supported, 2 of 120 false; locate 9 of 10 (ames_ia lost again, median error 90 m), 9 of 10 wrong starts
rejected. A far better likelihood on flybys does not place more sites: the rendered law stays.

**Triage: which hours are worth the search?** (`scripts/triage_model.py`, `results/triage/`). Logit of "hour
confirmed" (place chosen without the hour in its best 5 %, rendered law) on ADS-B traffic at the reported point, 136
hours at 34 sites, SEs clustered by site, leave-one-site-out CV. Nothing beats the constant (P = 0.39, CV log-loss
0.686): best is log(1 + props within 2 km) + log(1 + jets within 2 km), 0.662 (diff 0.024, SE 0.037), coefficients
0.47 (se 0.38) and 1.41 (0.56), CV AUC 0.54; closest approach, background level, expected finds under the real law
and the other hours' traffic add nothing. Keeping 90 % of confirmations means analysing 96 % of hours (P >= 0.26).
Failures are not mainly missing traffic: hours with < 1 expected find confirm 37 % (22 of 59), the others 40 % (31
of 77). Where flybys were tested, unconfirmed hours found 9 of 11.4 expected, confirmed ones 61 of 58.7: detection
matches the law. The outcome belongs to the site: 13 sites confirm 0 hours of 4 and 4 confirm 4 of 4 (4.7 and 0.8
if hours were independent), and site traffic does not rank placed sites (AUC 0.38). Sites were chosen for traffic,
so the range of traffic is narrow; 136 hours is small.

**Why whole sites fail** (`scripts/site_failures.py`, `results/site_failures/`; 13 sites with 0 of 4 hours, 4 with
4 of 4; every search also run with the clock centred 2 h off as a null). H1, clock: choosing the clock on the other
three hours only (reported point, 16 s scan, 2 s refinement; maps ±5 km at 500 m) places 4 of the 13 already within
±90 s (367, 783, 836, 903; clocks -14 to -42 s: arm A's ±30 s scan sat at a place chosen at the wrong clock), null
0 of 13; ±10 min places the same 4, ±60 min 3 (null 0 of 13 and 0 of 4 controls, null hour rate 1.5 %). No clock
beyond ±90 s rescues anything. Controls under the same search: 2 of 4 placed (755, 115; 53 and 146 lost), and 755
is placed by the null at ±90 s too (null hour rate 7.4 %). H2, box ±15 km (750 m): 0 of 13 placed, 3 of 4 controls,
null hour rate 11.8 % and 836 placed by the null: a wider box only adds false matches. H3: background no different
(median -0.21 against -0.17 at placed sites, site Mann-Whitney p 0.98), but at the reported point and arm A clock
the 0-of-4 sites find 1 of 44.3 expected props within 2 km (placed sites 12 of 45.2; closest flyby found 2 of 43
hours against 8 of 36). So about a third of the all-fail sites are a fragile clock/place search, not the site; the
rest hear almost nothing where and when the traffic says they should (shielding, noise outside the band, or wrong
coordinates beyond 15 km), and confirmation at a site is sensitive to the search details (17 sites, one null shift).

**5 of 14 sites placed**, four of them within 500 m of the coordinates the volunteers gave. The command line on
the four-hour file of 912, search box centred 1.5 km from the reported point:

```
LOCATED
  best place LAT, LON   start 2024-04-08 15:06:03 UTC
  measured on this recording: the same search at 19 wrong start times found a place fitting as well 0 times (p = 0.05; best place at the stated time 41.8, best at a wrong time 9.8)
  propeller aircraft and helicopters heard where predicted: 9 (C72R at 2.2 km, P28A at 1.0 km, ...); predicted but not heard: 13
```

That place is 181 m from the reported coordinates.

## Quick start

Needs Python 3.10+ and `ffmpeg` on the path; use a virtual environment.

```bash
pip install numpy scipy pandas pyarrow matplotlib soundfile pillow scikit-learn numba pytest
```

One day of ADS-B traffic for a region (adsb.lol archive, any day since 2023; a few GB of download):

```bash
python scripts/fetch_adsblol_day.py 2025.07.15 24,50,-125,-66 data/adsb_20250715_conus_low.parquet 15000
```

Then `verify` or `locate` as above. `--time` is the time of the first sample (a phone's file timestamp is
enough); `--pos-tol 250 --time-tol 5` tell `verify` how precise the claim is. Each answer comes with its p-value
and the aircraft it rests on; `python scripts/explain.py` draws what each aircraft contributes at a given place.

**More data, 2026-11-19.** With exact GPS clocks (Australian Acoustic Observatory), 3 of 11 site-days place
and a wrong-time null places none, but Australian low-level traffic is thin: the clock is not the limit, the
number of close passes is (`results/a2o_locate/`). Ranking all 295 A2O sites by close low traffic on 14 days does not help:
the busiest site averages 0.9 close passes per daytime hour, no sampled site-day reaches 3, and 22 targeted
site-days place 5 times (null 2) and verify 11 times (null 2 of 21), no better than the first set (`results/a2o_targeted/`). On Eclipse, 4 of the 13 sites that never place come back
with a clock 14 to 42 s off; the other 9 hear almost none of the aircraft the archive puts nearby
(`results/site_failures/`). A first batch of finished EarthCam streams
(7 usable of 59, 27 h) adds little: half the single cameras carry no audio, close prop traffic is thin, and
only 2 of 70 close passes are heard by the current tonal test, which misses helicopter tail-rotor lines
(`results/youtube_eval/`). A by-ear check of 10 finished SkylineWebcams streams found none with live
sound. One channel the user checked by ear does have clean ambient sound: 20 finished streams of a fixed railcam at
Spuyten Duyvil, New York (186 h, 2023-12 to 2026-10; `python -I scripts/youtube_eval.py ... --batch nyc20`,
`results/youtube_nyc20/`). It is busy: 1,186 close (<= 3 km) low (<= 1,500 m) passes, 6.4 per hour, 68 % helicopters
(805; Hudson tours), 333 propeller aircraft. The tonal test hears 16.5 % of the props (null at -2 / +2 h: 1.3 %) but only
5.6 % of the helicopters (null 3.4 %). A new broadband test (`earshot/rotor.py`: band-level rise at the predicted closest
approach) hears 9.3 % of the helicopters (null 4.9 %; 65 % within 500 m slant, null 8 %); a blade-passage modulation test
finds nothing (4.7 %, null 4.9 %). Verify supports the stated start in 14 of 20 streams (null 4 of 40), 10 of 20 with the
clock searched in +-5 min (null 1 of 40); locate places 2 of 20 in the +-1.5 km box (null 0), both at the box edge in different directions: no credible position. Enough predicted passes for a
labelled set, not enough heard ones: about 100 heard per 20 streams. Follow-up (`scripts/youtube_heard.py`, `results/youtube_nyc20/heard_before_after.json`): each hour's clock taken
from the other hours of its stream (leave one hour out), the camera position re-fitted on a 333 m grid by heard-vs-null
contrast, cross-validated (fit on half the streams, scored on the other half; both halves move 333 m), a tonal test
on 250-800 Hz rotor lines, and tonal thresholds set at 5 % false alarm at random moments. Held out, any detector hears
452 of 1,224 low passes (36.9 %, null 12.4 %; props 38.6 % vs 8.8 %, helicopters 36.7 % vs 13.7 %): 300 above chance,
against 124 for the old detectors on the same passes (16.5 %, null 6.4 %). The rotor-line test alone hears 22 % of
helicopters (null 3.5 %). So more heard passes per stream hour (about 1.6 above chance), which makes downloading
more streams of this camera worthwhile for a labelled set. True position, first estimate (user-identified from the video and a map; later refined to the exact building, 134 m
away, see "New truth" below; the numbers in the rest of this paragraph are against the first estimate; exact value only in
`data/youtube/cams.json`; first guess 334 m off, the 333 m acoustic fit 87 m off; `scripts/youtube_nyc_truth.py`,
`results/youtube_nyc20/truth_*.json`). Heard at truth, leave-one-hour-out clock, any detector: 507 of 1,230 low passes
(41 %, null 13 %, 347 above chance) against 434 (262 above) at the first guess and 499 (335) at the fit; helicopters 349 of
850 (227 above, first guess 148), props 142 of 335 (110, first guess 106). By slant at truth: < 500 m 83 % (null 9 %),
0.5-1 km 50 % (16 %), 1-1.5 km 44 % (12 %), 1.5-2 km 23 % (12 %), 2-3 km 19 % (13 %). Localisation against truth (box
+-1.5 km around the first guess, 200 m grid then 50 m around each maximum, truth not used): the heard-vs-null contrast
lands 26 m (even streams) and 206 m (odd streams) from truth, 206 m on all 20; the repo full_score 139 m / 223 m, 81 m on
all 20. The same fits with the clock moved +-2 h land 220-2,300 m off (a random point in the box: median 1,200 m). Per
stream (200 m grid): median 308 m (contrast) and 499 m (full_score), 7 and 8 of 20 under 300 m; nulls 1,388 m and
1,981 m. So 20 streams of this camera locate it to about 100-200 m; one stream does not. Clock: the GLEX jet pass
(81zxtE82Eik hour 7) has its best curve shift at -3 s at truth, at the fit and -4 s at the first guess (f0 fitted per
position, 723-755 Hz, z ~4): the offset is in the clock, not the position. A CRJ9 engine tone (~388 Hz) is heard
on 61 low close passes (z > 4 and above both +-2 h nulls; `scripts/youtube_nyc_jets.py`,
`results/youtube_nyc20/jet_residuals_summary.json`): residual median -2 s, median absolute deviation 1 s, at truth
and at the fit alike. Per stream most streams sit at -2 to -4 s; three sit at +5, +11 and -16 s, i.e. their
leave-one-hour-out clocks (16 s step) are off by that much. Related work: AircraftWitness (arXiv 2611.08791) measures how often this kind
of locating works; this project focuses on the decisions built on it.

Ablation of the local-contrast tonal test (`scripts/youtube_nyc_ablation.py`, `results/youtube_nyc20/ablation_contrast.*`;
20 streams, truth, corrected clock; A = local contrast vs best-minus-median over f0, B = slant < max(1500 m, 2 x CPA)
vs +-40 s, C = clock slack +-4 s vs 0; threshold per stream/class at 5 % false alarm on wrong moments, same max over
shifts there). Tonal only, heard / null rate (+-2 h) / above chance; passes rotor 700, prop 193, jet 1,855, all 2,775:

| ABC | rotor | prop | jet | all |
|---|---|---|---|---|
| 000 | 240 / 0.041 / 211.0 | 84 / 0.044 / 75.6 | 143 / 0.050 / 49.5 | 470 / 0.048 / 338.0 |
| 001 | 254 / 0.043 / 223.9 | 89 / 0.063 / 76.9 | 146 / 0.052 / 50.0 | 491 / 0.050 / 351.2 |
| 010 | 217 / 0.052 / 180.7 | 103 / 0.063 / 90.9 | 192 / 0.048 / 102.6 | 516 / 0.050 / 377.2 |
| 011 | 239 / 0.059 / 197.7 | 107 / 0.074 / 92.8 | 206 / 0.047 / 119.6 | 556 / 0.052 / 412.5 |
| 100 | 347 / 0.042 / 317.4 | 100 / 0.052 / 90.0 | 156 / 0.046 / 70.1 | 608 / 0.046 / 481.7 |
| 101 | 373 / 0.040 / 345.1 | 113 / 0.055 / 102.5 | 161 / 0.047 / 73.1 | 652 / 0.046 / 524.7 |
| 110 | 321 / 0.053 / 283.6 | 131 / 0.074 / 116.8 | 286 / 0.051 / 192.0 | 744 / 0.053 / 597.4 |
| 111 | 336 / 0.047 / 303.1 | 136 / 0.071 / 122.3 | 286 / 0.047 / 199.6 | 763 / 0.048 / 628.9 |

With loud_mid OR-ed in: 000 rotor 235.9, prop 74.0, jet 139.0, all 455.5 above chance; 111 rotor 305.4, prop 115.7,
jet 277.7, all 706.6. Local contrast (A) is the largest single gain (+144 all, mostly rotors); the distance window
(B) carries the jets (+53 alone, +130 with A) but costs rotors (~-30); clock slack (C) adds a little everywhere (+13 to +43).

New truth (the user identified the exact building; `cams.json` `nyc_spuyten_duyvil_truth`, 134 m from the first
estimate: +100 m east, +89 m north; 299 m from the first guess). Everything at "truth" redone (20 streams). Headline: heard (tonal) 900 of 2,733 low passes, 757 above chance
(null 5.2 %), with the leave-one-hour-out joint-fit clock and +-1 s slack.

- Clock (`youtube_nyc_jets.py`, `youtube_nyc_shift.stream_shifts`): 247 jet passes kept (was 264); per-stream jet
  residual unchanged in 11 of 20 streams, changed by -1 to +3 s in 9 (largest: HYJZ -3.5 -> -0.5, BL8Y -2.5 -> +0.5).
- Heard = tonal contrast only (`youtube_nyc_contrast.py`). loud_mid (broadband band-level rise) is no longer counted:
  loud-only "detections" are flat 60 s blocks, not aircraft lines. It stays a separate column. Heard / passes, null
  rate (+-2 h), above chance, against the first estimate in brackets: rotor 361 / 685, 4.0 %, 333.8 (343.1); prop
  134 / 190, 8.4 %, 118.1 (122.3); jet 285 / 1,831, 4.9 %, 195.9 (199.6); all 786 / 2,732, 4.9 %, 651.9 (668.6).
  loud_mid alone flags 290 passes (null 5.3 %, 144.9 above chance), loud_mid without a tonal hit 213 (79.4 above
  chance, almost all jets: 171, 83.9 above chance; rotors -2.2, props -5.5). So for jets the broadband rise does go
  with the aircraft above chance; for rotors and props it adds nothing.
- Joint position + clock fit (`youtube_nyc_jointfit.py`): per stream, the summed contrast z of the tonally heard
  passes on a +-600 m grid (50 m) around truth x clock -10..+10 s (0.5 s) on top of the corrected clock; every
  selected pass kept (920 of 920; no grid point lacked a window). Passes heard at truth (S1, biased towards truth):
  median 71 m from truth, 11 of 20 streams within 71 m, 16 within 112 m, 19 within 160 m; the one far off
  (WXXW) has no heard pass. Pooled over streams (each stream its own clock): 50 m (50 m west). Leave-one-hour-out
  medians mostly equal the full fit (e.g. 81zx: 50 m, every hour-out fit within 71 m, clock +0.5 s in all).
  Truth-blind selection (S2: passes heard from the first guess, 300 m away): median 100 m, 12 of 20 within 112 m,
  15 within 160 m, none at the grid edge; pooled 71 m. The fits lean west (S1 mean -73 m east). The clock is pinned
  to about +-0.5 s per stream (81zx: z sum -54 at +-1 s from the best); for 5 streams the best clock sits 5-8 s
  from the jet-residual clock (oViq +5, HYJZ -8, i5YO +8, BL8Y -5, YmNC +5.5; positive: sound later than predicted).
- Clock from the joint fit, leave one hour out (`results/youtube_nyc20/loho_clocks.json`: per stream and hour the
  best clock at the truth point from the other hours' passes; that hour's audio not used), then the same contrast
  test with thresholds and nulls done the same way. Above chance (heard / null rate): slack +-1 s 757.0 (900 / 5.2 %;
  rotor 367.2, prop 128.2, jet 255.6), slack +-4 s 714.1 (853 / 5.1 %), against 651.9 with the jet-residual clock
  and +-4 s. Adopted (+-1 s, +16 %): the fitted clock is better than the jet residual, and with it a tighter slack
  helps. The jet residual plus the joint-fit clock gives -3.5 to -4.5 s for most streams (i5YO: -12 + 8 = -4 s);
  oViq (+9 s) and HYJZ (-8.5 s) stand out.
- Ablation at the new truth (`youtube_nyc_ablation.py`, jet-residual clock; heard / null rate / above chance):

| ABC | rotor | prop | jet | all |
|---|---|---|---|---|
| 000 | 232 / 0.037 / 206.5 | 77 / 0.058 / 65.9 | 154 / 0.050 / 61.8 | 467 / 0.047 / 337.6 |
| 001 | 239 / 0.048 / 206.2 | 86 / 0.061 / 74.4 | 137 / 0.054 / 37.7 | 464 / 0.053 / 319.4 |
| 010 | 221 / 0.043 / 191.6 | 102 / 0.081 / 86.7 | 197 / 0.047 / 110.9 | 523 / 0.049 / 389.9 |
| 011 | 223 / 0.053 / 186.9 | 103 / 0.072 / 89.2 | 200 / 0.044 / 119.6 | 529 / 0.048 / 398.0 |
| 100 | 336 / 0.041 / 308.2 | 104 / 0.078 / 89.2 | 165 / 0.040 / 91.2 | 609 / 0.043 / 491.6 |
| 101 | 361 / 0.040 / 333.8 | 105 / 0.067 / 92.3 | 160 / 0.046 / 75.0 | 631 / 0.046 / 504.7 |
| 110 | 330 / 0.047 / 297.8 | 129 / 0.081 / 113.7 | 318 / 0.051 / 224.8 | 783 / 0.052 / 640.0 |
| 111 | 323 / 0.041 / 295.2 | 134 / 0.084 / 118.1 | 285 / 0.049 / 195.9 | 748 / 0.049 / 613.4 |

  The per-class choice holds for rotors (101) and props (111); jets now do better without slack (110: 224.8 vs
  195.9; equal at the first estimate), in line with the gain from the fitted clock.
- Legacy detectors (`youtube_nyc_shift.py`, ring tonal tests + loud_mid as before, jet-residual clock), above chance
  at the new truth vs the first estimate: z > 4 298.0 (274.8); thresholded + loud_mid 468.1 (414.0).
- Verify (`youtube_nyc_verify.py`, tonal): 17 of 20 (null 3 of 40); with loudness 16 of 20 (null 4 of 40).
- The Numba contrast kernel misaligned the Doppler ratio when frames fell before the spectrogram at a shift (hour
  starts); fixed and 3x faster (heard count unchanged: 652.4 -> 651.9).

False detections (`scripts/youtube_nyc_falsedet.py`, 20 streams; outputs and example spectrograms stay local). The
same tonal test and thresholds at wrong hypotheses: truth at +-2 h and at the 8 wrong moments; 1, 3, 8 km from truth
in 8 directions plus 8 random places (1-8 km), at the right time and at +-2 h (the ADS-B box ends ~10 km out; +-1 day
is not loaded). Heard rate: truth, right time 786 / 2,732 (28.8 %); truth +-2 h 5.0 %; truth, wrong moments 5.1 %;
wrong place, right time 9.3 % (40,370 tests); wrong place, wrong time 6.2 % (77,712). Diagnosed causes of the 9,900
false 'heard' (first rule that applies): another real aircraft heard at truth whose curve is within 10 Hz on half the
frames 866 (8.7 %); the tested aircraft's own real sound at the wrong geometry 758 (7.7 %, almost all at wrong place /
right time: that excess over 5 % is real sound, the place ambiguity of a single pass, not a detector fault); a
stationary line (fixed bin as bright 30-330 s outside the window) 121, the same on a harmonic only 108; broadband
transient 2; none of these ("noise") 8,045 (81 %, 6,077 of them jets: the upper 5 % tail that the threshold allows by
design). By eye, many "noise" rotor cases sit on slowly drifting low lines (60-120 Hz) and bridge / train transients
that the strict rules miss. Remedies (truth heard / +-2 h false-alarm rate / above chance): baseline 786 / 5.0 % /
649.7; stationary veto 751 / 4.8 % / 618.8; slope (curve must beat a constant-frequency line at the same frames by
z >= 1) 618 / 1.9 % / 566.4, where a plain higher threshold at the same 1.9 % keeps only 584; slope with the threshold
lowered 1.25 to 4.6 % false alarm: 788 / 4.6 % / 662.6 (and wrong place, right time 8.8 % vs 9.3 %); cross-aircraft
exclusion 763 / 4.95 % / 627.8; transient veto no change; clock slack re-thresholded on the wrong moments: +-1 s 789 /
5.15 % / 648.3, 0 s 769 / 4.9 % / 635.7. The slope requirement is the one remedy that improves the trade-off
(+34 true detections at equal false alarm; thresholds tuned on the same data, so a small optimism); the others only
move along it.

**Jets: what the detector misses and how to tune it (2026-12-01/02).** Pass table with registration and ICAO type:
`results/youtube_nyc20/passes_identified.csv` (2,733 close low passes, 1,298 aircraft; classes match ICAO Doc 8643
for every typed pass, 26 untyped). Jet detection depends on the engine, not the geometry: all jets pass at about
1.1-1.5 km on the LaGuardia approach, so distance has no leverage, while A220 (BCS1/BCS3) and A321neo are detected
34-45 % against 5 % for the A321ceo and 8 % for the 737-800 (same airframe A321 vs A21N: 5 % vs 39 %). By eye, the
"invisible" close A321s have real tonal lines that follow the predicted Doppler curve without any shift, but they are
weak, visible only a few seconds around closest approach and sit inside the engine's broadband noise
(`results/youtube_nyc20/jetband_81zxtE82Eik.*`). Things that did not help: widening the f0 band to 3,800 Hz alone
(+1-2 points), three harmonics (worse: 17 % vs 30 % on 81zx; jet lines are not one harmonic series), whitening.
Tuning (`scripts/youtube_nyc_jettune.py`, `results/youtube_nyc20/jettune.csv`; tuned on 81zx, checked on DL7G and dpeo,
threshold re-fitted on wrong offsets each time, 5 % false alarm per stream). Share of jets detected, mean of the three
streams: current (whole distance window, 300-2000 Hz, no blur) 26 %; frames within +-6 s of closest approach only
36 %; 8 Hz frequency blur only 29 %; band to 3,800 Hz only 28 %; all three 49 % (81zx 51 %, DL7G 47 %, dpeo 48 %).
Removing one from the best: no short window 33 %, no blur 38 %, band 2000 Hz 45 %. Short window and blur work
together. An f0 band per aircraft type learned on the other two streams adds +2 to +5 points
(`scripts/youtube_nyc_jettype.py`, `results/youtube_nyc20/jettype_*`): not worth the extra table, dropped. A window
scaled with the pass, W = k x slant / ground speed (median 9.7 s for these jets), does no better than a fixed one
(best k = 0.75: 50.6 % vs fixed 8 s 49.8 %, fixed 6 s 49.7 %; `scripts/youtube_nyc_jetwindow.py`,
`results/youtube_nyc20/jetwindow.csv`): the jets' geometry is too uniform here to tell, so a fixed +-6-8 s is kept.
Blur: 8-16 Hz are equivalent (49-51 %), 4 Hz is worse (46-47 %); 8 Hz is kept. Retained for jets: +-6 s window,
8 Hz blur, f0 300-3,800 Hz, one line. Not yet applied to the 20-stream pipeline. Propellers and helicopters
(`scripts/youtube_nyc_classtune.py`, `results/youtube_nyc20/classtune.csv`; 9 streams, 141 propeller and 381 helicopter
passes, thresholds pooled over streams): the jet settings do not transfer. Frequency blur hurts both (propellers 77 %
to 55 % at 8 Hz with their default window, helicopters 63 % to 37 %): their lines are steady and the 6 harmonics or
3 harmonics already integrate them. A shorter window hurts helicopters (63 % default +-40 s, 60 % at +-20 s, 38 % at
+-6 s) and helps propellers slightly (77 % default, 84 % at +-12 s without blur, small sample). Kept: jets only.
Number of harmonics (`scripts/youtube_nyc_harmonics.py`, `results/youtube_nyc20/harmonics.csv`, thresholds re-fitted per
variant): more harmonics detect more. Propellers 1 / 2 / 3 / 6 harmonics: 45 / 67 / 71 / 77 % (6 is the current
setting). Helicopters: 37 / 54 / 63 / 67 % (3 is the current setting; 6 gains 4.5 points). Taking the best of
{1, 2, 3, 6} per pass is worse (propellers 58 %, helicopters 50 %): the choice raises the threshold more than it adds
signal. Passes with only one or two audible harmonics (N893AP, K100) exist but are the exception.

**Day effects in the detection model (2026-12-02, Jules; `scripts/youtube_nyc_day_effect.py`,
`results/youtube_nyc20/day_effect.json`).** Same data as the report's logit (`passes_identified.csv`: 2,707 close low
passes of jets, propellers and helicopters at the true position and clock, 892 heard). The share heard moves far more
between streams than class and distance explain, so passes of one day are not independent. Models (maximum likelihood,
`GenericLikelihoodModel` as in the course): M0 pooled logit (class + log slant), log-likelihood -1467.5, AIC 2943;
M1 two latent classes of days (54 % of days with the intercept 1.09 lower), -1417.6, AIC 2847; M2 random day
intercept v ~ N(0, tau^2), -1386.6, AIC 2783, tau = 1.19 (95 % CI 0.85-1.65), LR 162 against M0 (p ~ 1e-37, tau = 0
on the boundary), latent intra-day correlation 0.30. Continuous beats two classes. Standard errors of M0 are too small:
cluster-robust by stream they double (intercept 0.07 -> 0.15, propeller 0.18 -> 0.40, helicopter 0.10 -> 0.30); under M2
the class effects grow (propeller +2.71, helicopter +2.10) and the distance slope shrinks (-0.64 -> -0.41, SE 0.22).
Out of sample (leave one stream out, the held-out stream's passes taken jointly), M2 gains 85 nats (-1409.7 vs -1494.9,
better on 14 of 20 streams), and the 90 % predictive interval of a stream's number of detections covers 18 of 20
streams against 7 of 20 for M0. What the day effect is: the background level (rms dB) explains none of it (p = 0.90).
The size of the stream's clock correction (log |correction|) explains 61 % of tau^2 (p = 0.002): the worst days are
WXXW (clock corrected by 108 s, odds x0.05), 8T09 (-16 s) and HT4K (-9 s), so part of the "day effect" is probably
residual clock error rather than weather. Without WXXW, tau = 0.70 (LR 99, p ~ 1e-23): odds x0.41 on a bad day
(10th percentile) to x2.46 on a good one (90th). Nested day + hour effects (M4): tau_day 1.12, sigma_hour 0.47
(LR 21 against M2), so most of the variation is between days, not hours, and a longer recording on the same day does
not average it out. Duration (expected evidence per hour of each stream's own passes against the 5 % chance rate,
thresholds of `llr_check.json`, tau = 0.70): bad day 3.2 nats/h, median 7.1, good 12.5; within 1 h 0 %, 30 % and
70 % of streams reach the threshold, within 4 h 80 %, 90 % and 90 %. Next: put the day effect in Lambda (integrate
p over v, or estimate v from the recording's own wrong clocks) and recheck the clocks of WXXW, 8T09, HT4K.

## Limits

- Needs aircraft with ADS-B passing within a few kilometres. Cities near general-aviation airports and under
  arrival routes work; the open countryside mostly does not.
- A single aircraft gives a line of possible places, not a point: enough to verify, not to locate.
- The two detection laws come from rendered audio. Real flybys are fainter (z 4-8 against 10-40), so real
  recordings need hours where rendered ones need 30 minutes, and aircraft predicted but not heard are punished
  too hard (site 921). Refitting them on real flybys is the next step.
- The start time must be known to a few seconds. The earlier search over an unknown hour was removed (slow, and
  it never worked on real audio); it is in git history at commit `1735228`.

## Where things are

| | |
|---|---|
| `earshot/locate.py`, `evidence.py` | the score and its likelihood ratios |
| `earshot/kernel.py` | the compiled inner loop: brightness of the spectrogram along a Doppler curve |
| `earshot/cli.py` | `verify`, `locate` and the permutation p-values |
| `earshot/audio.py`, `loudness.py`, `adsb.py`, `traffic.py`, `physics.py`, `terrain.py` | spectrogram, loudness peaks, flight tracks, Doppler geometry, ground elevation |
| `scripts/` | data, fits, evaluations, figures; `scripts/README.md` says which is which |
| `docs/data_science.md` | the lab notebook: every measurement, with sample sizes |
| `docs/handoff.md` | current state and next steps |
| `tests/` | `python -m pytest -q tests` (8 seconds) |

Privacy: never commit audio, ADS-B data, or anyone's recording results or coordinates (`results/user_rec/` is
ignored by git).
