# Feasibility study: aircraft-Doppler audio geolocation

Status as of 2026-11-07. Code in `earshot/` (one module per stage), experiment scripts in `scripts/`,
outputs in `results/`. Plan and ideas: `docs/plan.md`.

## Bottom line

Feasible, with exposure as the main limit.

- On the real Centre Island / Oyster Bay recording, the pipeline located the microphone **144 m** from
  the published answer. It searched a 150 x 150 km box with two automatically detected flybys and the
  start time given. The result beat decoy traffic by a margin of 35-52 and was called "located".
- Scanning the start time over +-5 min (10 s steps) picks the true start uniquely: 262 against 233
  for the next-best offset. The peak is about 10 s wide, so a blind time search needs finer steps or
  a time-tempered coarse pass.
- In simulation on real traffic, accuracy is good whenever a usable propeller flyby exists: about
  70 % within 1 km with one flyby, and nearly all within 1 km with two. The binding constraint is
  whether an ADS-B-tracked propeller aircraft passes within hearing range. With a 3 km range that
  happens in 9 % (1 min), 17 % (5 min) and 27 % (15 min) of recordings at random points in 10 US
  metro areas.
- Local precision is not the problem: the Cramér–Rao bound is metres. Codecs at 24–128 kb/s are not
  the problem. Jets mostly cannot be used.

## 1. Local identifiability (E1, `scripts/history/e1_identifiability.py`)

Cramér–Rao bound on microphone position from ridge log-frequency sampled at 1 Hz, measurement noise
σ(log f) = 0.001, audible within 3 km slant range, real trajectory known. Unknown source tone modelled
as a polynomial in time of degree p (p = −1: tone known).

| Case (h = 300 m) | offset 300 m | offset 1 km | offset 2 km |
|---|---|---|---|
| one straight pass, p = 0 | 2 m | 3 m | 6 m |
| one straight pass, p = 2 | 2 m | 4 m | 27 m |
| one straight pass, p = 3 | 3 m | 6 m | 63 m |
| two crossing passes, p = 2 | 2 m | 3 m | 4 m |

1-σ major axis. Directly under a straight track the problem is singular (mirror ambiguity); a turn
or a second flight removes it. With the recording clock unknown, one pass degrades to 165–840 m
along track; two passes keep it under 11 m.

Reading: locally the signal is extremely informative. Feasibility is decided by global ambiguity,
model error (sound speed, wind, ADS-B errors) and exposure, not by local precision. The bound ignores
ADS-B position and timing errors (tens of metres, ~0.3 s), which set the practical floor.

## 2. Real aircraft audio (E3, `scripts/history/e3_real_audio.py`)

AeroSonicDB (Adelaide; 642 ADS-B-labelled 20 s aircraft clips, 1,248 no-aircraft clips).

| | Piston | Turboprop | Turbofan | Turboshaft |
|---|---|---|---|---|
| recall at 5 % false alarms on no-aircraft clips | 100 % | 98 % | 10 % | 100 % |
| straight-pass fit residual, median σ(log f) | 0.0042 | 0.0044 | 0.012 | 0.0037 |

Detection AUC 0.89 overall. Propeller and rotor tones are measurable to ~0.4 % per frame with a naive
tracker; jets mostly are not (broadband). The straight-pass slant distance is biased (median d/alt =
0.78 at the 3 km-trigger site): the speed–range confound in the plan is real, so localization should
use ridge points against real trajectories, never the fitted (v, d).

## 3. Codecs (E4, `scripts/history/e4_codecs.py`)

Synthetic propeller flyby in real suburban background, re-encoded. Fraction of 0.25 s frames tracked
within 0.5 % of the true frequency, harmonic stacking on:

| SNR (1 Hz band) | WAV | MP3 128k | MP3 64k | AAC 128k | AAC 64k | Opus 96k | Opus 24k VoIP |
|---|---|---|---|---|---|---|---|
| +5 dB | 0.09 | 0.10 | 0.09 | 0.09 | 0.06 | 0.13 | 0.06 |
| +10 dB | 0.68 | 0.68 | 0.68 | 0.68 | 0.67 | 0.69 | 0.67 |

At these bitrates codecs did not remove tones that the tracker could otherwise follow; the tracker's
own threshold (~+10 dB in a 1 Hz band) is the binding limit. Not tested: phone noise suppression,
platform loudness processing, very low bitrates.

## 4. End-to-end on real traffic (E2, `scripts/e2_real_traffic.py`)

Real ADS-B (adsb.lol, 2025-07-15, propeller/rotor/unknown only) around 10 US areas, microphones at
random points in 40 × 40 km boxes, local daytime, known recording time. Measurements simulated with a
generator richer than the solver: true sound speed 5–35 °C, wind up to 8 m/s, rpm random walk plus
power steps, per-flight audibility range ±40 %, 80 % detection, 15 % of audible aircraft absent from
ADS-B, ADS-B biases (15 m horizontal, 25 m vertical, 0.3 s), road-vehicle clutter 0.3/min.
Solver: coarse-to-fine grid search (200 → 40 → 8 m) with a quadratic rpm polynomial profiled out
per curve, clutter floor and missed-detection penalty. Decoys: same audio vs traffic from 2–3 h away.

Hearing range 3 km, 360 simulated recordings (10 areas x 3 lengths x 12 random points):

| Recording | ADS-B flybys heard (mean) | >= 1 usable | >= 2 usable | located < 1 km (all) | < 1 km given >= 1 | < 1 km given >= 2 | median error, >= 2 |
|---|---|---|---|---|---|---|---|
| 1 min | 0.09 | 9 % | 0 % | 4 % | 45 % | – | – |
| 5 min | 0.24 | 17 % | 4 % | 12 % | 75 % | 100 % | 36 m |
| 15 min | 0.44 | 27 % | 8 % | 18 % | 69 % | 90 % | 48 m |

Abstention: answering only when the best score beats the best decoy by 10 leaves 20 % answered, of
which 52 % are correct within 1 km. Most wrong answers come from recordings whose only curves are
clutter or aircraft missing from ADS-B. The decoy test needs to be stronger (more decoys, and a
calibrated tail fit as in dopplertrack).

Of the recordings with at least one usable flyby, 10 % failed because the search missed a
higher-scoring truth (the coarse grid). 24 % failed through ambiguity or model error.

Hearing range 6 km (a quiet site, as at Centre Island). A first run had a coverage bug that dropped
curves beyond 7.5 km, so its figures are conservative: 15 min recordings had >= 1 usable flyby in
68 % of cases and were located within 1 km in 60 %. With the decoy margin at 10, 46 % were answered
and 86 % of those were correct. Corrected rerun (121 of 160 recordings): 5 min -> >= 1 usable 45 %, located < 1 km 27 %;
15 min -> >= 1 usable 53 %, >= 2 usable 32 %, located < 1 km 42 %, and 100 % (median 78 m) when
two flybys are usable. With decoy margin 20, 37 % are answered and 82 % of those are correct.

Not run to completion: a 300 km state-sized box (too slow with the current grid engine). The
look-elsewhere effect at that scale is the next thing to measure.

## 5. The Centre Island / Oyster Bay recording (real audio)

The user's file is the reference clip from colsto's video (2026-09-08), whose answer is public
(40.876466, −73.524951; first sample 20:17:30 UTC, per dopplertrack). It is therefore a known-answer
check, not a blind test.

Steps, all automatic except the start time:

1. Spectrogram (`earshot/audio.py`): 59:37 of AAC 128k audio, 2 s STFT, whitened 40–450 Hz.
2. Oracle (`scripts/history/oracle_known_point.py`). The real ADS-B tracks, modelled at the published point
   and start time, predict the PC-12 N22NY at 35.93 min with closest approach 6,080 m. That matches
   dopplertrack's 20:53:25 UTC and 6.1 km, and the curve sits on its ridge at z = 13 against
   time-shifted nulls. The King Air N93CQ's predicted curve sits exactly on the 51 min ridge
   (`results/centre_island/kingair_check.png`). Brightness peaks at zero time shift.
3. Events (`earshot/events.py`): 72 candidate sweeps in 160 s of compute. The two strongest are the
   PC-12 (straight-pass d = 6.2 km) and the King Air (d = 1.6 km against 3.6 km true, the speed–range
   confound). The rest are fragments and clutter.
4. Search (`scripts/history/locate_recording.py`): top-2 and top-5 events, 150 x 150 km box centred on
   (40.85, −73.50), propeller/rotor traffic from adsb.lol 2026-09-08 up to 25,000 ft.

| Run | Best point | Error | Best score | Best decoy (of 4) | Verdict |
|---|---|---|---|---|---|
| top 2 events | 40.87770, −73.52444 | 144 m | 261.7 | 209.4 | located |
| top 5 events | 40.87770, −73.52444 | 144 m | 261.7 | 227.0 | located |
| reference (dopplertrack, regional, 2 events) | | 123 m | | | |

The published point scores 249.4, so the remaining 144 m is model error (sound speed, wind, ADS-B
error), not a search miss.

Clock-offset scan (start unknown within +-300 s, 10 s steps, 50 km box): offset 0 scores 261.7, the
next best (+150 s) 232.6, and most others 205–215, about the decoy level. The +-10 s offsets already
drop to about 211.

**Blind place + start time** (`scripts/history/blind_time_search.py`, date known, start within ±30 min,
150 km box). The two events are joined to flight pairs whose heard closest approaches are as far
apart as the events: 846 flights, 62,291 (place, flight pair, start) candidates in 6 s. They are
scored cheaply (5 min), and the best 10 distinct ones are refined with all flights.

| Rescoring of the 10 refined candidates | truth (101 m, start +1 s) | best impostor |
|---|---|---|
| 2 events, quadratic rpm drift (default) | 257.7 | 310.6 (31 km, +664 s) |
| 10 events (8 are mostly clutter), quadratic | 257.7 | 329.8 |
| 2 events, + association penalty log(#flights) and Pd 0.8 | 257.7 | 307.3 |
| 2 events, linear rpm drift | 214.2 | 266.1 |
| 2 events, constant rpm | 196.9 | 200.3 (29 km, +1793 s, edge of window) |

Reading:

- The true place and time are found as a candidate, at 101 m and 1 s, but do not rank first.
- The free rpm polynomial lets wrong geometries bend onto the data (plan, idea 16). Holding rpm
  constant removes almost every impostor.
- Extra low-quality events help impostors in dense traffic more than they help the truth.
- Next: fit sound speed and wind as recording-level unknowns (the truth loses score under the
  strict model), use a prior on rpm drift learned from clean flybys instead of a fixed degree,
  and rank events by quality before adding them.

**Fixing the impostors** (`scripts/history/rescore_nuisance.py`, `scripts/history/rescore_negative.py`). The same
10 candidates were rescored. Sound speed, wind (0, 4 or 8 m/s from 8 directions) and a ±2 s start
shift are fitted per candidate, with every candidate getting the same freedom.

| Scoring | truth | best impostor | truth rank |
|---|---|---|---|
| quadratic rpm, sound speed free 335–351 m/s | 267.4 | 312.9 | 2 |
| soft rpm prior (τ = 0.003), sound speed free | 212.9 | 246.7 (wants c = 335 m/s, i.e. −2 °C) | 2 |
| soft rpm prior, c 343–349 m/s, aircraft-type check | 210.9 | 221.7 | 2 |
| constant rpm, c 343–349 m/s | 203.8 | 199.9 (29 km, edge of window) | 1, margin 4 |
| **+ negative evidence** (−20 per loud prop within 2.5 km with no matching ridge) | **203.8** | **119.9** | **1, margin 84** |

Missing loud propeller aircraft per candidate: truth 0; the impostors 1–13 (Pipers, Cessnas, Cirrus,
Bell 407, H-60 near the airports). Impostors win by bending curves with rpm drift or implausible
weather, and they sit in busy airspace where something loud should have been heard.

Caveats:

- The −20 penalty and constant rpm were chosen on this one recording. They need checking on other
  recordings, especially for masking (wind gusts, traffic) and for aircraft that change power during
  a pass. The proper version is a learned audibility model P(heard | range, type, background).
- The blade-pass table changed nothing here (the impostors matched plausible types).
- The time window was ±30 min. A full-day search needs the cheap-score stage vectorised (currently
  about 5 min per hour of window).

**Integrated blind pipeline, v3** (vectorised cheap score: 62k candidates in 40 s; silence check on
the top 300 distinct candidates in 5 min; 25 refined; 12 min total for a 1 h window). With constant
rpm and c = 346 m/s throughout, a cluster of impostors 17–27 km away at +25 min wins (213–219). They
have no loud props nearby, so the silence check cannot remove them. The truth scores 185 under the
same model (best refined near-truth candidate: 1.7 km, −12 s, 191).

Why: the King Air was descending and changing power, so its tone really drifts. Constant rpm
penalises the true answer (its residual at the truth is 2.3 % with constant rpm against 0.7 % with
drift), while allowing drift lets impostors bend onto the data. The faint Twin Comanche at 23 min
adds nothing at the truth: its ADS-B track has gaps (4 pieces), and the interpolated trajectory
probably misplaces it.

Status: with two events, the blind place + time result depends on modelling choices tuned on this
recording. It is not yet a robust capability. What would make it one:

- an rpm prior learned from labelled flybys, allowing drift in proportion to flight phase (climb and
  descent versus cruise) instead of a fixed degree;
- trajectory uncertainty across ADS-B gaps (plan, idea 20), so the faint third flyby can count;
- a calibrated audibility model for the silence term;
- more independent flybys (longer recordings, quieter sites).

**Jets are audible through loudness, not tones** (`scripts/history/jet_loudness.py`, `earshot/loudness.py`).
The broadband level from 300 Hz to 3 kHz (6 s smoothing) has 25 peaks more than 3 dB above the
local 2-minute median in the hour. Of the 14 jets passing within 3 km of the true point, 11 have a
peak within ±10 s of their predicted heard closest approach; a random time hits a peak 15 % of the
time. The B38M at 839 m is +18.8 dB, the B763 at 1.2 km +10.2 dB. That gives a timing likelihood per
nearby jet: +log(0.8/0.15) on a peak, +log(0.2/0.85) off one.

**Full evidence, honest error floor.** The last missing piece was the Doppler error model. Treating
each 1 s ridge sample as independent with 0.3 % noise made one curve worth hundreds of points, so
small model errors (weather, ADS-B, rpm) decided the ranking. With a 1 % floor (measurement plus
model error), rpm drift allowed (degree 2), c = 346 m/s, and the loudness and silence terms, all
20 candidates from both earlier searches rank:

| Rank | Candidate | Total | Doppler | Loudness (jets on peak) | Silence |
|---|---|---|---|---|---|
| 1 | truth | 169.7 | 155.9 | +13.8 (10/12) | 0 |
| 2 | search's own answer, 0.1 km, +1 s | 167.5 | 155.4 | +12.2 (9/11) | 0 |
| 3 | 23.8 km, +1755 s | 149.6 | 149.6 | 0 (no jets near) | 0 |
| 4 | Stamford impostor, 31 km | 144.3 | 164.3 | 0 | −20 |

With the 0.3 % floor the Stamford impostor still wins (288.9 against 272.6).

**End to end, blind place + start (±30 min window), v4.** Cheap join and score, then silence and
loudness screening of 300, then 30 refined; 15 min in total. Result: **177 m from the published
point, start error 0 s**, 9 of 12 nearby jets on loudness peaks, margin 17 over the runner-up
(23.6 km, +29 min, no jets near it to test). **Full-day window** (start anywhere 10:00–23:00 UTC; 4,873 flights; 787,873 candidates; cheap stage
9 min; 37 min in total): **rank 1 is the same answer, 177 m and 0 s**, with 9 of 12 jets on loudness
peaks. The margin shrinks to 8.5 points. The runners-up are 45–86 km away and 6–10 h earlier, mostly
in places with no jets nearby (loudness then gives 0, so it can neither confirm nor refute them). Over a
13 h window the true answer still wins, but with a thin margin and on one recording: a calibrated null
over the screened candidates (as in dopplertrack) is needed before calling it "located".

Speed: 37 min down to 18 min with the same result (flight tracks built once; the silence check only
predicts ±5 min around each closest approach and caches ridge tracing per window). The stages now
take: join 45 s, cheap scoring 10 min, silence and loudness screening of 800 candidates 70 s,
refinement of 40 candidates 7 min. Tightening the join tolerance to ±12 s was tried and reverted:
it dropped the true candidate, because the 1 km / 10 s closest-approach table adds several seconds
of timing error on top of the events' 4–6 s.

**Ground-truth tailoring** (`scripts/history/gt_tailor.py`, `earshot/terrain.py`).

Other open ground truth. AeroSonicDB has 642 labelled clips (ICAO address, time, site), but no open
tracks exist for its dates. adsb.lol's 2023 archive starts in April and has no feeders near Adelaide
(Australia present, zero points within 1° of the sites on 2023-04-06). ADSBExchange's free 1st-of-month
samples cover 9 clips on 2023-03-01 (site 1, 500 m from the runway end). They were fetched with curl,
one file per second (391 snapshots, `scripts/history/fetch_adsbx_curl.sh`, `scripts/history/adsbx_to_parquet.py`), and
compared in `scripts/history/gt_aerosonic.py`. The clip clock is local daylight time (UTC+10:30), confirmed by
all 9 tracks.

| Clip | CPA | matched ridge points, baro alt | GNSS alt | control (track 90 s off) |
|---|---|---|---|---|
| BE20 (turboprop) | 273 m | 33 | 59 | 0 |
| DH8C (turboprop) | 201 m | 19 | 27 | 0 |
| B412 (helicopter) | 990 m | 69 | 69 | 0 |
| other 6 (B738 x3, E190, C172, B412 far) | 218–1,537 m | 13–65 | 15–67 | 8–67 (not discriminative) |

For close, low passes near a runway, GNSS altitude nearly doubles the matched points against
barometric altitude; the track loader already prefers GNSS altitude when present. Six clips match as
well against the wrong-time control (jets without tones, a distant pass with almost no Doppler), so a
control is required for any per-clip claim. With three decisive clips, a fit of the microphone
position (500 m grid) is flat. More days are needed; OpenSky research access would open all 642.

Height map. AWS Terrain Tiles (open, ~30 m) are now wired in: Denver 1,597 m (actual ~1,609), Mount
Lofty 692 m (~710). The Centre Island point is at 1.4 m, not the 10 m assumed before.

Residual of predicted vs measured ridge at the true point (log f, best over wind):

| Aircraft | constant rpm | rpm drift (degree 2) | effect of terrain 1.4 vs 10 m, GNSS vs baro, ±60 m pressure error |
|---|---|---|---|
| PC-12, cruising, 6.1 km | 0.22 % | 0.16 % | ≤ 0.03 % |
| King Air 350, descending, 3.6 km | 1.8 % | 0.66 % | ≤ 0.01 % |

At these ranges height details do not matter. The King Air misfit is a power change during descent,
not geometry or weather. Choosing the rpm allowance per flight from ADS-B (cruise: tight;
climbing, descending or decelerating: loose; `SearchConfig.rpm_tau_phase`) classifies both aircraft
correctly. It does not improve the blind ranking on the union of all candidates, though: margins
of 9.9 (τ 0.001 / 0.02) and 5.0 (τ 0.002 / 0.05), against 10.3 with free degree-2 drift (truth 169.7,
best impostor 159.4, 54 km away, 9.3 h earlier, no jets nearby). Free drift stays the default.

**Calibrated verdict** (`earshot/verdict.py`). All candidates except the winner are treated as wrong.
Their upper tail is fitted as exponential, and p = exp(−rate × lead) is the chance that a wrong winner
leads by that much. Located if p < 0.05, ambiguous if p < 0.5. On the earlier blind runs: ±30 min
window p = 0.36 (ambiguous); full day p = 0.63 (no match). The right answer wins, but not decisively.

**Track-before-detect for faint flybys** (`earshot/trackscore.py`). For a candidate (place, start), each
prop flight's predicted curve is scanned over its type's blade-pass range, and the brightness along it
is compared with time-shifted copies (a z-score). No detection threshold is applied, so faint flybys
count. At the true point: PC-12 z 7.4, **Twin Comanche z 7.0** (the faint flyby the detector missed; it
turned slightly mid-pass, and the 20 s ADS-B points capture the turn), the other props 1.5–2.8.
It takes 0.6 s for all flights. Each extra flyby with z > 4 adds +5. Only the truth and its neighbours
get one.

**Effective sample size.** The Doppler log-likelihood counts every second as independent. Residuals of
the two real flybys at the truth stay correlated for 2–4 s (effective samples: 29 of 101 and 15 of 67),
so the Doppler term is overweighted about 4x. With the measured factor of 4, and the loudness, silence
and extra-flyby terms at full weight, the union of all candidates gives truth first with **p ≈ 0.07
(ambiguous, close to located)**. Factors 3, 5 and 10 give p = 0.097, 0.055 and 0.032. The factor was
measured, not tuned for the verdict. It is now the default in the blind search (`--doppler-weight 4`).

**Full-day blind search with all evidence (v5).** Start time anywhere from 10:00 to 23:00 UTC, date known,
150 km box; Doppler weight 1/4, jet loudness, silence, extra flybys; 17.6 min:

| Rank | Candidate | Total | Doppler / 4 | Loudness (jets on peak) | Silence | Extra flybys |
|---|---|---|---|---|---|---|
| 1 | **177 m, start +0.1 s** | **54.7** | 39.0 | +10.7 (9/12) | 0 | +5 (PA30, z 4.7) |
| 2 | 82 km, −8.3 h | 39.5 | 39.5 | 0 (no jets near) | 0 | 0 |
| 3 | 53 km, −9.3 h | 39.1 | 39.1 | 0 | 0 | 0 |

**Verdict: located, p = 0.037** (lead 15.2; wrong-candidate tail scale 4.6).

Caveat: the jet hit rate (80 % against 15 %), the silence penalty (−20), the extra-flyby reward (+5) and
the Doppler weight (measured from residual correlation at the winner, which is the truth here) were
all derived on this recording. This shows the evidence can reach a decisive verdict. Whether the
settings generalise needs a second known-answer recording: a field recording, or a public webcam
archive with audio.

**Calibrated extra-flyby term and half-recording tests (v6).** At 68 wrong candidates, 6.1 % of 1,090
nearby prop flights reach z > 4 by chance (z > 6: 4.2 %). At the truth about 1 in 4 non-event props within
9 km do. The extra-flyby term is therefore a likelihood ratio: found log(0.3/0.06) = +1.6; tested but not
found log(0.7/0.94) = −0.3. This replaces the hand-set +5 (`earshot/trackscore.extra_flyby_llr`).

| Run | Truth rank | Verdict (p) | Note |
|---|---|---|---|
| full day, v5 (hand-set +5) | 1 | located (0.037) | reward chosen by hand |
| **full day, v6 (calibrated)** | **1** (177 m, start +0 s) | **ambiguous (0.064)** | lead 12.5 |
| second half only, v5 | 2 | ambiguous (0.40) | an impostor won on two chance z > 4 flights |
| second half only, v6 | 1 (177 m, start +0 s) | no match (0.56) | lead 3.5; two events and two nearby jets |
| first half only (faint evidence), v5 | not refined | no match (0.67) | correct refusal |

The verdict never claimed a wrong answer. With calibrated terms, the full-hour recording sits just
past the "located" line (p = 0.064).

Exposure by day type (10 US areas, 15 min recordings, 120 per run):

| Day | 3 km: >= 1 usable | >= 2 | located < 1 km | 6 km: >= 1 usable | >= 2 | located < 1 km |
|---|---|---|---|---|---|---|
| Tue 2025-07-15 | 27 % | 8 % | 18 % | 50 % | 30 % | 36 % |
| Sat 2025-07-12 | 31 % | 14 % | 25 % | 54 % | 32 % | 38 % |
| Wed 2025-01-15 | 24 % | 9 % | 14 % | 57 % | 28 % | 39 % |

Day type and season change the 3 km numbers by a few points and barely move the 6 km numbers.
Hearing range (site quietness) dominates.

**Blind tests on synthetic recordings (E5)** (`scripts/synth_recording.py`, `scripts/e5_blind_synthetic.py`).
For each of the 10 US areas, one random point and daytime start on 2025-07-15. A 30 min recording is
rendered from that day's real tracks:
- props and helicopters as tones with harmonics, exact Doppler, rpm drift and 1/r amplitude;
- jets as broadband bursts;
- a continuous background (pink noise plus crossfaded real outdoor clips);
- about 6 close road-vehicle passes.

The full pipeline then runs blind: date known, start within ±1 h, 60 km box centred on the area,
top 6 events, all 15 pairs.

| Area | tonal flybys (< 2 km) | jets | verdict | best guess |
|---|---|---|---|---|
| Centre Island NY | 2 (0) | 23 | no match | 32 km off |
| Los Angeles | 16 (5) | 2 | no match | 32 km |
| Dallas | 1 (1) | 15 | no match | 14 km |
| Atlanta | 5 (0) | 0 | no match | 25 km |
| Chicago | 6 (1) | 17 | ambiguous (0.40) | 19 km |
| Denver | 2 (1) | 1 | no match | 6 km |
| Phoenix | 3 (0) | 11 | no match | 13 km |
| Seattle | 13 (5) | 2 | no match | 19 km |
| Wichita | 8 (5) | 2 | ambiguous (0.26) | 13 km |
| Ames | 3 (1) | 0 | ambiguous (0.30) | 27 km |

None of the 10 was located, and none was wrongly called located. The three cases with five close
flybys should have been solvable. In each, the failure is event selection. Close road vehicles fit a
straight-pass model as "aircraft ~300 m away at ~80 m/s" and outrank real flybys. A close helicopter
(265 m) was first rejected by a 300 m distance gate, now lowered to 100 m. Overlapping passes push real
flybys out of the top 6.

So far the pipeline has worked only on the recording it was developed on. Choosing which sweeps to
trust is the weak link. The next step that removes it is to search without detecting events (plan,
idea 11). Candidates (place, start) would come from the traffic itself, and each would be scored by
the brightness along every predicted curve, as `earshot/trackscore.py` already does for single flights.

Detector changes made on the way (re-checked on the real recording, which is now located with
p = 0.004 on the ±30 min window with 6 events, 459 m, start −4 s):
- minimum fitted distance 300 m → 100 m;
- Viterbi jump 3 → 4 bins per frame;
- the blind search joins every pair among the top K events in one run, using all events as curves;
- the join tolerance follows each event's fitted timing uncertainty.

**Search without event detection (track-before-detect)** (`scripts/tbd_search.py`). Candidates
(place, start) come from the traffic, not from detected sweeps:
1. a shortlist is built by table lookup over every 1 km cell and every 10 s start;
2. each shortlisted candidate gets a full score: every prop/rotor flight within 9 km adds a calibrated
   likelihood ratio. Is its predicted curve brighter from here than from 8 positions 1.5 km away (z > 4)?
   P(z > 4 | wrong place) = 1.9 %, measured over 733 tests at 50 wrong candidates. Jets add loudness timing.

Fixes found while building it:
- score only the audible part of each curve (slant range < max(1.5 km, 2 × CPA)); scoring the whole
  track dilutes close passes;
- the baseline is the same flight seen from nearby positions, not time-shifted copies, which land on
  other aircraft in dense traffic;
- a floor on the baseline spread (very close passes otherwise give z of 15–27 anywhere);
- found / not-found likelihood ratios instead of summed z, so busy airfields gain nothing from having
  more flights.

**The synthetic generator was 20–30 dB too quiet.** Ridge levels converted to 1 km equivalent:

| Source | dB at 1 km |
|---|---|
| real PC-12 | 44 |
| real King Air | 29 |
| synthetic, as first rendered | 0–12 |

The default is now recalibrated to about 25 dB, still conservative. The E5 batch above used the quiet
generator, so its 0/10 understates the method.

Results so far:

| Case | Full score at truth | Winner | Truth in shortlist? | Outcome |
|---|---|---|---|---|
| Oyster Bay (real), ±30 min | — | 1.6 km, start +10 s | yes (rank 4) | ambiguous (p 0.20), right area |
| LA synthetic (recalibrated), ±1 h | **29.7** (9 of 12 nearby flights found) | 4.7 (29 km away) | no (rank ~300k) | ambiguous (p 0.23), wrong area |

Once the truth is a candidate, the full score separates it clearly. The remaining weak link is the
shortlist. Its sweep-activity signal is too crude in dense traffic (16 tonal flybys in 30 min). Next:
build the shortlist from cheap per-flight curve checks, one brightness-versus-time profile per flight
and a few representative pass distances.

**Diagnostic benchmark: where the truth gets lost** (`scripts/history/benchmark.py`, event-free search, 10
recalibrated synthetic US cases plus the real Oyster Bay recording; parallel, one process per case):

| Case | truth score | beats 40 random wrong (place, start)? | shortlist cells above truth | truth − best of top 15 shortlisted | verdict (15 competitors) |
|---|---|---|---|---|---|
| Centre Island NY (synthetic) | 1.6 | 97 % | 29 | −13.7 | truth loses |
| Los Angeles | 29.7 | yes | 7,138 | +31.8 | located |
| Dallas | 10.8 | yes | 101 | −2.4 | truth loses |
| Atlanta | 2.9 | yes | 8,875 | −10.3 | truth loses |
| Chicago | 34.8 | yes | 4 | +11.3 | located |
| Denver | 7.1 | yes | 8,996 | +10.2 | located |
| Phoenix | 11.1 | yes | 21 | +2.4 | no match |
| Seattle | 16.9 | yes | 11,819 | +17.8 | located |
| Wichita | 9.2 | yes | 1 | +4.1 | ambiguous |
| Ames | 7.1 | yes | 4,306 | +1.1 | no match |
| **Oyster Bay (real)** | 18.9 | yes | **0 of 25,921** | +13.6 | located |

Reading:
- **Scoring works:** the truth beats random wrong candidates in every case.
- **Verification mostly works:** given the truth, it wins in 8 of 11.
- **The shortlist is where half the cases are lost** (5 of 11 cases have the truth within the top ~100
  cells; the other 5 have thousands above it). A perfect shortlist would roughly double the located cases.
- Verdicts here use only 15 competitors and are not calibrated; the full-pipeline negative runs come next.

**Curve-template shortlist.** The shortlist now matches 15 straight-flyby curve templates (speeds 45, 65
and 95 m/s × CPA distances 250 m to 7 km, including approach and recede) instead of 5 steepness bands.
Cells ranked above the truth: Los Angeles 7,138 → 137; Seattle 11,819 → 612; Ames 4,306 → 883;
Denver 8,996 → 5,796; the others within a few dozen either way. The truth is within the top ~150 cells
in 7 of 11 cases, against 5 of 11 before. Denver and Atlanta stay hard: few or no close prop passes.

**Negative calibration (12 full-pipeline runs, `scripts/negatives.py`):**

| Negative | Runs | Verdicts | Best wrong score |
|---|---|---|---|
| real recording, start window 3–6 h away | 6 | 4 no match, 2 ambiguous | 0–14.8 |
| real recording, box excluding the truth | 3 | 3 no match | 10.5–10.9 |
| synthetic, no aircraft (background and road traffic) | 3 | 3 no match | 0 |

No false "located" in 12. But the earlier synthetic Atlanta false positive had a winning score of 18.9,
the same as the real truth. Wrong and true scores overlap (true answers in the benchmark: 1.6–34.8), so
neither a score floor nor the 15-competitor p-value is yet a reliable acceptance rule. More negatives
are needed, and so is stopping several predicted aircraft from claiming the same sound.

**End to end with the curve-template shortlist:** still 0 of 10 synthetic cases located. Closest:
Chicago 2.0 km with the start exact. No false "located" (the earlier Atlanta one became "ambiguous").
The truth now survives the shortlist in 7 of 10 synthetic cases, but is lost before the final answer.
Two budget settings are the likely cause:
- only the 30 best distinct regions are fully scored;
- each is first scored at its 500 m cell centre, and an offset of 500 m alone drops the truth's score
  sharply (LA 10.2 → 7.1, Oyster Bay 26.6 → 7.1); only the top 5 are then refined.

Next: measure the region-level rank and the centre-versus-refined score in the benchmark, then
raise the scoring budget where it pays.

**Where the truth was lost, measured** (benchmark stage 4, `results/benchmark_v2.json`): the true region
was among the 30 distinct candidates in 6 of 10 synthetic cases (Chicago ranked 1st, Wichita 1st). It
still lost because the shortlist pick sits up to ~2–3 km from the truth (the 3 km suppression radius),
the score peak is only a few hundred metres wide, and greedy refinement (3x3 steps of 500 then 150 m)
never reached it: Chicago refined to 21.9 at 2.0 km while the truth scores 34.8 (best wrong 23.5).
Wider greedy steps (1000/500/250/100 m) did not help either (`results/benchmark_v3.json`, partial).

Changes:
- **dense local search**: a 250 m grid over ±2.25 km and start ±20 s with the pick's baselines, then
  fine steps (250, 100 m) from the best 3 points with fresh baselines. From 1.9 km off with a wrong
  start it recovered the Chicago truth in 3 of 3 trials (60–285 m, start exact), ~1 min per region;
- budget: 100 distinct regions fully scored (was 30), 10 searched locally (was 5);
- scoring 3–4x faster (curve brightness vectorised over f0, identical results, regression test);
- checkpoints and per-stage timings from PR #1 (`earshot/runtime.py`): an interrupted or repeated
  search resumes instead of recomputing.

Time per synthetic case (2 h window, 60 x 60 km): load and shortlist ~1.3 min, scoring 100 regions
~13 s, local search ~13 min (10 regions). Two cases run in parallel (3 GB of traffic each).

**End to end with dense local search** (`results/e5c/cases.jsonl`): **3 of 10 located correctly**, up
from 0, all with the start exact: Chicago 93 m, Phoenix 73 m, Wichita 146 m. Dallas 2.3 km. But the
verdict is now unreliable: 3 confident wrong answers (NY 38 km, Atlanta 40 km, Seattle 28 km, p 0.005–0.05).

Why: the dense search tries ~1,450 points per region and so selects spots where coincidences pile up.
At its wrong winners, 19.6 % of tested flights pass the "found" threshold by chance (101 of 515),
against 1.9 % at unrefined candidates (119 of 6,405, matching the earlier calibration). Comparing the
winner only with other locally searched candidates (`final_verdict`) was not enough (NY p 0.045,
Atlanta 0.005). Re-scoring with a 19.6 % chance rate removed all 3 false positives but also all 3 true
ones (Phoenix then lost its answer), so it is too blunt. Next: full-pipeline negatives at equal search
effort (each synthetic case searched in a window 4 h away, `scripts/negatives.py --kinds synth`) to get
the null distribution of winning scores directly.

**Cause of the false positives: one aircraft counted many times.** Each false winner was "explained" by
one circling trainer split into several track pieces, each credited as independent evidence: Atlanta one
P28A 6 times, NY one C152 5 times, Seattle one GX 4 times; the correct Chicago winner had 3 distinct
aircraft. Fix (`full_score`): one piece of evidence per aircraft, its best-matching piece.

**End to end after the fix** (`results/e5c_runs/cases_dense_v2_one_per_aircraft.jsonl`): the top answer is
right in 3 of 10 (Chicago 93 m, Phoenix 73 m, Wichita 146 m, all with the start exact); **0 false "located"**
(was 3); Chicago is "located" (p 0.011), Wichita "ambiguous" (p 0.084), Phoenix "no match".
Caveat: the fix was found by looking at these same failures (the rule is principled, but this is not a
fresh test).

**Full-pipeline negatives at equal search effort** (`results/e5c_runs/negatives_dense_v2.json`: each case
searched with the window 4 h before the truth, every answer wrong): 0 of 10 "located".

| winner's lead over the next distinct candidate | values |
|---|---|
| correct answers (3) | 7.8 (Chicago), 6.1 (Wichita), 2.8 (Phoenix) |
| wrong winners, true windows (7) | 0.2–2.1 |
| wrong winners, wrong-time negatives (10) | 0.0–6.0 (Phoenix window 6.0, Wichita 4.5) |

A lead above ~6 separates them here, but 6.1 against 6.0 on 17 nulls is not a rule. Next: more nulls
(the same recordings against the traffic of 2025-07-12 and 2025-01-15 at the same clock time,
`negatives.py --kinds synth_day`) and an empirical p-value from the null leads.

Speed: an exact per-region flight pre-filter in `local_search` (identical results, test
`tests/test_prefilter.py`) made it 1.7–2.4x faster on Oyster Bay; gains vary with local traffic (the
busiest wrong-time windows still took 12–25 min).

Checked and reverted: a per-recording chance rate measured at random places. Chance matches there
are under 0.5 % (both the real and a synthetic recording). The relevant rate is at the search's own
wrong winners (1.9 %), because the search selects the rare spots where coincidences pile up. So only
full-pipeline negatives can calibrate the verdict. One-sound-per-aircraft exclusivity was added; it
had no effect on the cases checked (their matches are separated in time).

**Day type** (same 10 US areas, 15 min, 3 km hearing range): Saturday 2025-07-12 against Tuesday
2025-07-15. >= 1 usable flyby 31 % against 27 %; >= 2 usable 14 % against 8 %; located < 1 km 25 %
against 18 %. Saturday has fewer aircraft below 15,000 ft overall (39.5k against 45.5k) but more usable
flybys.

Which aircraft are audible (`scripts/history/audit_flights.py`, true point and start supplied): 62 aircraft
passed within 12 km during the hour, 54 of them jets. Ridges near each aircraft's predicted heard
closest approach were matched against its predicted curve in 40–450 Hz and 200–3500 Hz bands. A
control repeated the matching against the same curve shifted by ±45 s.

| Aircraft | ADS-B CPA / speed | Audio-only fit: distance / speed / CPA time | Matched points (control) |
|---|---|---|---|
| PC-12 N22NY | 6,080 m / 136 m/s | 6,125 m / 143 m/s / −3.7 s | 193 (33) |
| King Air 350 N93CQ | 3,630 m / 104 m/s | 3,871 m / 119 m/s / −5.5 s | 95 (17) |
| Challenger 600 | 9,727 m | 870 m: implausible, overlaps the King Air ridge | 29 (12) |

No jet was credibly heard, including airliners passing 1.2–3 km away at 600–800 m (B763, A333, B38M).
The faint Twin Comanche (PA30, 8 km) that dopplertrack found with a hand-chosen band is missed by the
automatic detector.

Bugs found and fixed on the way: extraction cut at 15,000 ft dropped the PC-12 (heard at 6 km slant);
the jet classifier caught the King Air (B350) and the C172; a hard-coded 7.5 km validity cut in the
search rejected the PC-12 curve.

## 6. Code map

| Stage | Module | Notes |
|---|---|---|
| parameters | `earshot/config.py` | one dataclass per stage; margins borrowed from dopplertrack marked |
| audio | `earshot/audio.py` | ffmpeg decode, 2 s STFT, per-bin whitening, 40–450 Hz |
| ADS-B | `scripts/extract_adsblol.py`, `earshot/adsb.py`, `earshot/traffic.py` | any adsb.lol day, bbox and ceiling configurable, engine-class filter |
| physics | `earshot/physics.py` | exact retarded time, uniform wind, any trajectory |
| events | `earshot/events.py`, `earshot/ridges.py` | stationary-tone removal, Viterbi ridges, robust straight-pass fit, de-duplication |
| scoring | `earshot/score.py` (brightness), `earshot/search.py` (likelihood ratio) | |
| search | `earshot/search.py`, `scripts/history/locate_recording.py` | coarse-to-fine, soft association, decoys |
| simulation | `earshot/sim.py` | generator for E2 |
| tests | `tests/` | `python -m pytest -q` |

Reference implementations read for parameters (not copied): mjshiggins/dopplertrack (MIT) and
1337isnot1337/DOPPLERGEIST (PolyForm Noncommercial, read only).
