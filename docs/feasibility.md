# Feasibility study: aircraft-Doppler audio geolocation

Status as of 2026-11-06. Code in `earshot/` (one module per stage), experiment scripts in `scripts/`,
outputs in `results/`. Plan and ideas: `docs/plan.md`.

## Bottom line

__BOTTOM_LINE__

## 1. Local identifiability (E1, `scripts/e1_identifiability.py`)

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

## 2. Real aircraft audio (E3, `scripts/e3_real_audio.py`)

AeroSonicDB (Adelaide; 642 ADS-B-labelled 20 s aircraft clips, 1,248 no-aircraft clips).

| | Piston | Turboprop | Turbofan | Turboshaft |
|---|---|---|---|---|
| recall at 5 % false alarms on no-aircraft clips | 100 % | 98 % | 10 % | 100 % |
| straight-pass fit residual, median σ(log f) | 0.0042 | 0.0044 | 0.012 | 0.0037 |

Detection AUC 0.89 overall. Propeller and rotor tones are measurable to ~0.4 % per frame with a naive
tracker; jets mostly are not (broadband). The straight-pass slant distance is biased (median d/alt =
0.78 at the 3 km-trigger site): the speed–range confound in the plan is real, so localization should
use ridge points against real trajectories, never the fitted (v, d).

## 3. Codecs (E4, `scripts/e4_codecs.py`)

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

__E2_TABLE__

## 5. The Centre Island / Oyster Bay recording (real audio)

The user's file is the reference clip from colsto's video (2026-09-08), whose answer is public
(40.876466, −73.524951; first sample 20:17:30 UTC, per dopplertrack). It is therefore a known-answer
check, not a blind test.

__REAL__

## 6. Code map

| Stage | Module | Notes |
|---|---|---|
| parameters | `earshot/config.py` | one dataclass per stage; margins borrowed from dopplertrack marked |
| audio | `earshot/audio.py` | ffmpeg decode, 2 s STFT, per-bin whitening, 40–450 Hz |
| ADS-B | `scripts/extract_adsblol.py`, `earshot/adsb.py`, `earshot/traffic.py` | any adsb.lol day, bbox and ceiling configurable, engine-class filter |
| physics | `earshot/physics.py` | exact retarded time, uniform wind, any trajectory |
| events | `earshot/events.py`, `earshot/ridges.py` | stationary-tone removal, Viterbi ridges, robust straight-pass fit, de-duplication |
| scoring | `earshot/score.py` (brightness), `earshot/search.py` (likelihood ratio) | |
| search | `earshot/search.py`, `scripts/locate_recording.py` | coarse-to-fine, soft association, decoys |
| simulation | `earshot/sim.py` | generator for E2 |
| tests | `tests/` | `python -m pytest -q` |

Reference implementations read for parameters (not copied): mjshiggins/dopplertrack (MIT) and
1337isnot1337/DOPPLERGEIST (PolyForm Noncommercial, read only).
