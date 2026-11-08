# T16: Flyby Sweep Features Accuracy and Validation

## 1. Executive Summary: Usability & Status

Autonomous extraction of physical acoustic flyby sweep features was evaluated across 21 synthetic aircraft passes (from 10 CONUS recordings) and 8 verified real-world propeller flybys from the Eclipse Soundscapes dataset.

> [!CAUTION]
> **Distance and speed measurements are currently UNCALIBRATED and NOT USABLE for pipeline search constraints.**
> - **Closest-Approach Time ($t_{\text{cpa}}$) is accurate and reliable**: Recovers arrival time with **2.92 s RMSE** on close synthetic passes ($r \le 2.0\text{ km}$) and **+2.37 s median bias** (RMSE 14.11 s) on real Eclipse flybys.
> - **Distance is degenerate**: Synthetic distance RMSE is **2230.7 m** across all passes (443.0 m for passes under 2 km), with only **28.6%** 1-sigma coverage. On real Eclipse recordings, **7 of 8 measured distances are off by factors of 3× to 100×** (e.g., 1415 m true measured as 150 m; 5923 m measured as 50 m; 2078 m measured as 6072 m; 1627 m measured as 103 m).
> - **Speed is degenerate**: Synthetic speed RMSE is **32.32 m/s** with only **42.9%** 1-sigma coverage. On real Eclipse recordings, measured speeds of **20.0 to 34.4 m/s** fall unrealistically below aircraft aerodynamic stall speed ($V_{\text{stall}} \approx 40\text{--}50\text{ m/s}$).
> - **Underlying Cause**: Asymptote truncation. Outdoor flyby ridges only exceed background noise near closest approach ($\pm 15\text{ s}$), leaving approach and departure asymptotes unobserved. The physical fit collapses along the asymptotic slope degeneracy $|d \ln f / dt|_{\max} \approx v^2 / (c r) = \text{const}$. Reported uncertainties are underestimated by a factor of 2–3×.

---

## 2. Sample and Selection

- **Synthetic Sample**: 10 E5 test recordings (`results/e5c/case000` to `case009`, 30 min each, 8 kHz audio whitened to 40–450 Hz) rendered from real CONUS ADS-B traffic on 2025-07-15 with AeroSonicDB background, random walk RPM drift, and road vehicle clutter. Tested across 63 total autonomous sweeps ($z \ge 10.0$).
- **Matched Synthetic Aircraft Passes**: 21 clean tonal aircraft passes ($r_{\text{true}} \le 6.0\text{ km}$, props, rotors, and unknowns).
- **Real Eclipse Sample**: 8 verified propeller flybys across 6 Eclipse Soundscapes recording sites with known aircraft types (BE33, C152, C172, DA40, P28A, RV7) and calibrated recorder clock offsets.

---

## 3. Method

1. **Detection & Ridge Extraction** (`earshot/sweeps.py`):
   - Autonomous detection from `curve_map` template correlation maxima ($z \ge 10.0$, $\Delta t \ge 20\text{ s}$).
   - Local log-frequency whitening (25-bin median normalization) preserving approach and departure asymptotes.
   - Fundamental-gated harmonic stacking (harmonics 1, 2, 3) designed to mitigate sub-harmonic $f_0/2$ octave lock.
   - Viterbi tonal ridge tracking followed by parabolic quadratic sub-bin peak refinement (`earshot.ridges`).
2. **Physical Doppler Model**:
   - Exact retarded-time Doppler formulation: $\ln(f_{\text{obs}} / f_0) = -\ln(1 + (v/c)(v \tau) / \sqrt{r^2 + (v \tau)^2})$ where heard time $t - t_{\text{cpa}} = \tau + (\sqrt{r^2 + (v \tau)^2} - r)/c$, inverted via Newton's method.
   - Joint L-BFGS-B refinement of $(t_{\text{cpa}}, \ln f_0, \ln v, \ln r)$ with robust Huber loss on ridge deviations.
   - Retarded emission time odd-symmetry score in $[0, 1]$ evaluating anti-symmetric pitch drop and bilateral balance around $t_{\text{cpa}}$.
3. **Uncertainty Calibration**:
   - $\sigma_{t_{\text{cpa}}}$ combining profile objective curvature, SNR, and transition time $\tau_c = r/v$.
   - $\sigma_v$ accounting for finite asymptote coverage duration $T_{\text{dur}} / (2 \tau_c)$.
   - $\sigma_r$ propagating slope degeneracy $|d \ln f / dt|_{\max} = v^2 / (c r)$ into distance uncertainty: $\sigma_{\ln r} = \sqrt{(0.36 / \sqrt{\text{asymp\_cov}})^2 + (1.6 \sigma_{\ln v})^2}$.

---

## 4. Synthetic Benchmark Results

### 4.1 Parameter Error and Uncertainty Coverage
| Parameter | Median Bias | Mean Bias | RMSE | 1-sigma Coverage (Nominal 68%) | 2-sigma Coverage (Nominal 95%) |
|---|---|---|---|---|---|
| **CPA Time $t_{\text{cpa}}$** | -0.34 s | -0.98 s | 4.81 s | **71.4%** | **81.0%** |
| **Speed $v$** | -6.94 m/s | -10.49 m/s | 32.32 m/s | **42.9%** | **52.4%** |
| **Distance $r$** | -454.6 m | -1234.2 m | 2230.7 m | **28.6%** | **38.1%** |

- **Close Passes ($r \le 2.0\text{ km}$, $n = 11$)**:
  - Timing RMSE: **2.92 s**
  - Speed RMSE: **21.88 m/s**
  - Distance RMSE: **443.0 m**
  - Median Point Symmetry: **0.864**

### 4.2 Road Clutter vs Aircraft Flybys & Symmetry Analysis
- **Total Autonomous Sweeps**: 63
- **Road Clutter Sweeps**: 2 (3.2% of total strong sweeps)
| Sweep Class | Count | Median Symmetry | Median Speed (m/s) | Median Range (m) | Harmonics |
|---|---|---|---|---|---|
| **True Aircraft (Synthetic)** | 21 | **0.702** | 56.4 m/s | 1184 m | 2–4 |
| **True Aircraft (Real Eclipse)** | 8 | **0.531** | 34.4 m/s | 144 m | 1–4 |
| **Road Clutter (Synthetic)** | 2 | **0.514** | **23.9 m/s** | **105.0 m** | 1 |

> [!WARNING]
> **No Symmetry Filter Rule Can Be Justified From This Sample:**
> - In synthetic audio, road clutter sweeps ($n=2$) had median symmetry **0.514**, while synthetic aircraft ($n=21$) had median symmetry **0.702**.
> - However, in real field recordings, true aircraft flybys had a median symmetry of only **0.531**, and **6 of 8 real flybys had symmetry $< 0.65$** (DA40 at 0.278, P28A at 0.000, C152 at 0.100, BE33 at 0.516, RV7 at 0.546, P28A at 0.585).
> - Setting an operational threshold of $\text{symmetry} \ge 0.65$ would erroneously discard **75% of true real aircraft flybys**.
> - Furthermore, $n=2$ road clutter sweeps is an inadequate sample to characterize the clutter distribution. Therefore, **no symmetry filtering rule should be used to prune candidate flybys**.

### 4.3 Octave-Error Analysis
Fundamental-gated harmonic stacking was implemented to suppress sub-harmonic lock, but octave errors persist:
- **Synthetic Octave-Error Rate**: **2 / 21 (9.5%)** clean tonal passes suffered octave errors (measuring near $f_0/2$).
- **Real Eclipse Octave-Error Rate**: **2 / 8 (25.0%)** verified prop flybys locked onto sub-harmonics near $f_0/2$:
  - `RV7` (ESID_0912): measured $f_0 = 91.1\text{ Hz}$ vs label $167.3\text{ Hz}$ (ratio 0.544, $\sim f_0/2$).
  - `C152` (ESID_0786): measured $f_0 = 86.3\text{ Hz}$ vs label $157.1\text{ Hz}$ (ratio 0.549, $\sim f_0/2$).
- **Conclusion**: Any downstream Doppler matching must evaluate candidate harmonics $\{f_0, 2f_0\}$ rather than assuming the extracted fundamental is unique.

---

## 5. Real Field Validation (Eclipse Pilot)

| Site | Hex | Aircraft | $t_{\text{seen}}$ (s) | $t_{\text{expected}}$ (s) | $t_{\text{meas}}$ (s) | $\Delta t_{\text{seen}}$ (s) | $f_{0,\text{label}}$ (Hz) | $f_{0,\text{meas}}$ (Hz) | Range True (m) | Range Meas (m) | Speed (m/s) | Symmetry | Harmonics |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ESID_0377 | `a519b3` | DA40 | 1202.2 | 1106.7 | 1214.0 | +11.8 | 73.7 | 86.1 | 1415 | 150 | 20.0 | 0.278 | 2 |
| ESID_0756 | `a3ca22` | P28A | 253.9 | 296.6 | 262.5 | +8.6 | 75.9 | 60.9 | 5923 | 50 | 72.0 | 0.000 | 1 |
| ESID_0786 | `a5ac16` | C152 | 607.0 | 609.1 | 584.1 | -22.9 | 157.1 | 86.3 | 2078 | 6072 | 90.6 | 0.100 | 1 |
| ESID_0910 | `a4023d` | C172 | 369.0 | 383.4 | 374.0 | +5.0 | 73.5 | 73.8 | 4921 | 5600 | 58.0 | 0.822 | 4 |
| ESID_0912 | `a4efca` | RV7 | 227.0 | 229.2 | 222.6 | -4.4 | 167.3 | 91.1 | 1108 | 244 | 40.8 | 0.546 | 2 |
| ESID_0912 | `a2ba3f` | P28A | 336.0 | 338.4 | 335.7 | -0.3 | 74.3 | 74.7 | 1178 | 144 | 34.4 | 0.585 | 4 |
| ESID_0912 | `a46abc` | P28A | 475.5 | 476.8 | 448.3 | -27.2 | 72.6 | 75.4 | 5410 | 87 | 29.1 | 0.605 | 2 |
| ESID_0917 | `ac6f64` | BE33 | 522.9 | 533.8 | 531.3 | +8.4 | 122.2 | 114.5 | 1627 | 103 | 24.3 | 0.516 | 3 |

- **Median Timing Error on Real Recordings**: **+2.37 s** (RMSE: 14.11 s)
- **Median Fundamental Frequency Error**: **-3.7 Hz**
- **Median Real Flyby Symmetry**: **0.531**
- **Real Octave-Error Rate**: **25.0%** (2 / 8 flybys)

---

## 6. Next Steps: First-Pass Cell Shortlist Pruning

To make these extracted sweep features operationally useful for accelerating the solver:
1. **Timing-Only Pruning**: Closest-approach time $t_{\text{cpa}}$ is accurate to $\pm 3\text{ s}$ on close passes. For an autonomous sweep at $t_{\text{meas}}$, test how many candidate search grid starts are consistent with $|t_{\text{start}} - (t_{\text{meas}} - \Delta t_{\text{pass}})| \le 3\sigma_t$.
2. **Evaluate Joint Shortlist Cell Consistency**:
   - For each autonomous sweep, compute how many `(cell, start)` pairs in the search volume contain an ADS-B flight consistent with $(t_{\text{cpa}} \pm 2\sigma_t, v \pm 2\sigma_v, r \pm 2\sigma_r)$.
   - Measure whether the true aircraft and position cell remain within this pruned candidate set (true positive retention) vs the fraction of candidate grid cells eliminated (search space speedup).

---

## 7. Provenance Statement
- **Ground truth aircraft tracks**: Real ADS-B messages from ADS-B One / adsb.lol archives (`data/adsb_20250715_conus_low.parquet`, `data/eclipse_pilot/adsb/`).
- **Synthetic audio ground truth**: Exact retarded-time physics and trajectory interpolation generated by `scripts/synth_recording.py`.
- **Field recordings**: Eclipse Soundscapes citizen science bioacoustics recordings (AudioMoth 1.2.0, Zenodo release).
- **Automated detector**: Autonomous sweep extractor (`earshot/sweeps.py`, `curve_map`, `viterbi_ridge`, L-BFGS-B optimization).
