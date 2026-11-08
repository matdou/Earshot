# Case Report: `case005_denver`

## 1. Executive Summary and Verdict
- **Case Name**: `case005_denver`
- **Solver / Run Version**: `v4 (baseline)`
- **Run Type**: Ground-Truth Search Evaluation
- **Verdict**: `ambiguous`
- **P-Value**: `0.2920` (Margin: `3.74`, Tail Rate: `0.3291`)
- **Winning Score**: `5.22` (Shortlist Proxy: `3.42`)
- **Position Error**: **18256.6 m** (18.26 km)
- **Start Time Error**: **-1437.0 s**
- **True Location**: `(39.77512, -105.01129)` at `1752606039.6` UNIX
- **Winning Position**: `(39.63793, -105.12859)` at `1752604602.6` UNIX
- **First-Pass Shortlist Rank**: Rank 2011 in first-pass shortlist (Truth missed from top 100 scored; closest at 9.7 km)

## 2. Top Scored Candidates

| Rank | Score | Proxy | Lat | Lon | Start Time | Error (m) | Start Error (s) | Found Flights | Missed | Jets |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 5.22 | 3.42 | 39.63793 | -105.12859 | 1752604602.6 | 18257 | -1437.0 | 2 | 3 | 0/0 |
| 1 | 1.47 | 3.48 | 39.90637 | -105.25022 | 1752602444.6 | 25107 | -3595.0 | 1 | 3 | 0/0 |
| 2 | 1.14 | 2.87 | 39.85916 | -105.22683 | 1752604154.6 | 20663 | -1885.0 | 1 | 4 | 0/0 |
| 3 | -0.45 | 3.54 | 39.65007 | -105.15374 | 1752604549.6 | 18485 | -1490.0 | 1 | 5 | 0/0 |
| 4 | -1.80 | 3.56 | 40.00305 | -105.03971 | 1752604704.6 | 25461 | -1335.0 | 1 | 9 | 0/0 |
| 5 | -2.36 | 3.48 | 39.69638 | -105.20753 | 1752604792.6 | 18926 | -1247.0 | 0 | 7 | 0/0 |
| 6 | -3.04 | 3.51 | 39.95809 | -105.03093 | 1752605124.6 | 20414 | -915.0 | 0 | 9 | 0/0 |
| 7 | -3.28 | 2.84 | 39.76473 | -105.14789 | 1752604364.6 | 11736 | -1675.0 | 0 | 6 | 0/0 |
| 8 | -3.62 | 2.84 | 39.63433 | -105.08356 | 1752604714.6 | 16830 | -1325.0 | 0 | 7 | 0/0 |
| 9 | -4.53 | 3.56 | 39.64332 | -105.16835 | 1752604614.6 | 19877 | -1425.0 | 0 | 6 | 0/0 |

## 3. Doppler Pitch and Per-Flight Evidence (`scripts/explain.py`)

![Explain Figure](case005_denver_explain.png)

### Flight Breakdown for `truth` (Score: 7.14)

| Kind | Type | Hex | Range (m) | Heard at (s) | z | Heard? | Score Points | Note |
|---|---|---|---|---|---|---|---|---|
| prop | `M20P` | `a34e53` | 2156 | 1279 | 11.8 | yes | +3.74 |  |
| prop | `C182` | `a3e1b2` | 6162 | 1729 | -0.1 | no | -0.34 |  |
| prop | `DA40` | `a99af8` | 1509 | 1545 | 7.2 | yes | +3.74 |  |

- **Unexplained Strong Sweeps**: 6 of 8 total sweeps

### Flight Breakdown for `winner` (Score: -1.71)

| Kind | Type | Hex | Range (m) | Heard at (s) | z | Heard? | Score Points | Note |
|---|---|---|---|---|---|---|---|---|
| prop | `C172` | `a236b7` | 2707 | 1624 | 0.3 | no | -0.34 |  |
| prop | `S22T` | `a32cce` | 1015 | 1032 | -0.9 | no | -1.59 |  |
| prop | `PC12` | `a38d9e` | 3033 | 268 | 0.2 | no | -0.34 |  |
| prop | `C172` | `a6918c` | 1719 | 286 | 0.2 | no | -1.59 |  |
| prop | `C172` | `aab62f` | 708 | 1556 | 2.5 | no | -1.59 |  |
| prop | `C172` | `ab0a47` | 1480 | 1277 | 5.1 | yes | +3.74 |  |

- **Unexplained Strong Sweeps**: 7 of 8 total sweeps

## 4. Acoustic Spectrogram Simulation & Compare (`scripts/simulate_compare.py`)

![Simulate Compare Figure](case005_denver_simulate.png)

| Point | Similarity | Recall | Precision | Tonal Aircraft | Jets | Props < 2.5 km |
|---|---|---|---|---|---|---|
| `truth` | **0.978** | 0.93 | 0.92 | 2 | 1 | 2 |
| `answer_v4 (baseline)` | **0.458** | 0.38 | 0.38 | 6 | 0 | 4 |

## 5. Execution Timings and Search Diagnostics

| Stage | Runtime (s) | Status |
|---|---|---|
| fingerprint inputs and code | 41.47 s | `done` |
| ground elevation | 0.05 s | `done` |
| acoustic map | 3.29 s | `done` |
| prepare flight tracks | 5.84 s | `done` |
| prop closest approach table | 2.06 s | `done` |
| jet closest approach table | 1.21 s | `done` |
| shortlist proxy | 42.11 s | `done` |
| probe candidate 1/100 | 5.07 s | `done` |
| probe candidate 2/100 | 4.22 s | `done` |
| probe candidate 3/100 | 4.09 s | `done` |
| probe candidate 4/100 | 4.38 s | `done` |
| probe candidate 5/100 | 2.71 s | `done` |
| probe candidate 6/100 | 3.25 s | `done` |
| probe candidate 7/100 | 3.10 s | `done` |
| probe candidate 8/100 | 3.57 s | `done` |
| probe candidate 9/100 | 1.59 s | `done` |
| probe candidate 10/100 | 4.12 s | `done` |
| probe candidate 11/100 | 3.88 s | `done` |
| probe candidate 12/100 | 4.55 s | `done` |
| probe candidate 13/100 | 5.20 s | `done` |
| probe candidate 14/100 | 1.65 s | `done` |
| probe candidate 15/100 | 4.00 s | `done` |
| probe candidate 16/100 | 2.43 s | `done` |
| probe candidate 17/100 | 4.53 s | `done` |
| probe candidate 18/100 | 5.38 s | `done` |
| probe candidate 19/100 | 1.58 s | `done` |
| probe candidate 20/100 | 1.28 s | `done` |
| probe candidate 21/100 | 2.99 s | `done` |
| probe candidate 22/100 | 3.83 s | `done` |
| probe candidate 23/100 | 1.97 s | `done` |
| probe candidate 24/100 | 3.54 s | `done` |
| probe candidate 25/100 | 2.44 s | `done` |
| probe candidate 26/100 | 4.47 s | `done` |
| probe candidate 27/100 | 1.12 s | `done` |
| probe candidate 28/100 | 2.02 s | `done` |
| probe candidate 29/100 | 1.95 s | `done` |
| probe candidate 30/100 | 1.49 s | `done` |
| probe candidate 31/100 | 3.52 s | `done` |
| probe candidate 32/100 | 5.43 s | `done` |
| probe candidate 33/100 | 3.62 s | `done` |
| probe candidate 34/100 | 1.49 s | `done` |
| probe candidate 35/100 | 2.75 s | `done` |
| probe candidate 36/100 | 1.98 s | `done` |
| probe candidate 37/100 | 1.85 s | `done` |
| probe candidate 38/100 | 3.85 s | `done` |
| probe candidate 39/100 | 1.18 s | `done` |
| probe candidate 40/100 | 1.68 s | `done` |
| probe candidate 41/100 | 4.36 s | `done` |
| probe candidate 42/100 | 3.28 s | `done` |
| probe candidate 43/100 | 1.44 s | `done` |
| probe candidate 44/100 | 1.62 s | `done` |
| probe candidate 45/100 | 1.44 s | `done` |
| probe candidate 46/100 | 4.17 s | `done` |
| probe candidate 47/100 | 4.69 s | `done` |
| probe candidate 48/100 | 1.52 s | `done` |
| probe candidate 49/100 | 1.10 s | `done` |
| probe candidate 50/100 | 1.21 s | `done` |
| probe candidate 51/100 | 1.51 s | `done` |
| probe candidate 52/100 | 1.27 s | `done` |
| probe candidate 53/100 | 1.49 s | `done` |
| probe candidate 54/100 | 2.29 s | `done` |
| probe candidate 55/100 | 1.41 s | `done` |
| probe candidate 56/100 | 2.04 s | `done` |
| probe candidate 57/100 | 4.17 s | `done` |
| probe candidate 58/100 | 2.84 s | `done` |
| probe candidate 59/100 | 5.63 s | `done` |
| probe candidate 60/100 | 1.30 s | `done` |
| probe candidate 61/100 | 2.99 s | `done` |
| probe candidate 62/100 | 3.10 s | `done` |
| probe candidate 63/100 | 2.81 s | `done` |
| probe candidate 64/100 | 1.50 s | `done` |
| probe candidate 65/100 | 2.87 s | `done` |
| probe candidate 66/100 | 1.32 s | `done` |
| probe candidate 67/100 | 1.56 s | `done` |
| probe candidate 68/100 | 1.55 s | `done` |
| probe candidate 69/100 | 1.54 s | `done` |
| probe candidate 70/100 | 3.65 s | `done` |
| probe candidate 71/100 | 2.18 s | `done` |
| probe candidate 72/100 | 1.86 s | `done` |
| probe candidate 73/100 | 2.52 s | `done` |
| probe candidate 74/100 | 2.03 s | `done` |
| probe candidate 75/100 | 2.48 s | `done` |
| probe candidate 76/100 | 0.72 s | `done` |
| probe candidate 77/100 | 2.53 s | `done` |
| probe candidate 78/100 | 0.99 s | `done` |
| probe candidate 79/100 | 4.60 s | `done` |
| probe candidate 80/100 | 4.20 s | `done` |
| probe candidate 81/100 | 3.98 s | `done` |
| probe candidate 82/100 | 1.32 s | `done` |
| probe candidate 83/100 | 3.49 s | `done` |
| probe candidate 84/100 | 4.19 s | `done` |
| probe candidate 85/100 | 3.28 s | `done` |
| probe candidate 86/100 | 3.61 s | `done` |
| probe candidate 87/100 | 1.29 s | `done` |
| probe candidate 88/100 | 2.98 s | `done` |
| probe candidate 89/100 | 2.51 s | `done` |
| probe candidate 90/100 | 3.82 s | `done` |
| probe candidate 91/100 | 2.67 s | `done` |
| probe candidate 92/100 | 1.34 s | `done` |
| probe candidate 93/100 | 3.87 s | `done` |
| probe candidate 94/100 | 4.60 s | `done` |
| probe candidate 95/100 | 2.13 s | `done` |
| probe candidate 96/100 | 3.96 s | `done` |
| probe candidate 97/100 | 1.79 s | `done` |
| probe candidate 98/100 | 1.77 s | `done` |
| probe candidate 99/100 | 4.23 s | `done` |
| probe candidate 100/100 | 3.90 s | `done` |
| candidate evaluation / scoring (200 total) | 212.10 s | `done` |

- **Total Elapsed Runtime**: **590.1 s**

---
*Report generated by `scripts/case_report.py` for `case005_denver`.*
